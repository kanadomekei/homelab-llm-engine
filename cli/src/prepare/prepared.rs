//! What has been made from our own files and is still up to date: the compiled engine, and prepared models.
//!
//! Both remember a number for the files they were made from. Times of files would not do: git gives a file a new one without changing it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread::sleep;
use std::time::Duration;

use serde_json::Value;

use super::{gguf, gpu};
use crate::{AGREED, Problem};

/// Of prepared models, as they are made now.
fn version() -> u64 {
    AGREED["prepared"].as_u64().expect("format/shared.json has it")
}

/// `ready.json`, which models/ writes last: without it a folder is not complete.
pub struct Ready {
    version: u64,
    ram: u64,                                            // GB of experts
    pub fp8_kv: bool,                                    // whether conversations are kept in 8 bits
    pub measured: bool,                                  // whether the engine knows how much of the GPU's memory a step needs
    header: Option<String>,                              // the number of the model's file (gguf::number); older ones have none
    sources: BTreeMap<String, BTreeMap<String, String>>, // the files of ours that its parts were made with
    tools: String,                                       // and Mojo and MAX
}

/// Whether a model can be used, and if not, why.
pub enum State {
    Ready(Ready),
    OfBefore,      // prepared for other versions of this engine, Mojo or MAX, or for another GPU
    OfAnotherFile, // the model's file is not the one that was prepared (`models::state`)
    InPart,        // that was interrupted, or is going on right now
    NotMeasured,   // all but the last step is done
    Never,
}

impl State {
    /// What is missing, in words for whoever wants to use the model.
    pub fn problem(&self) -> &'static str {
        match self {
            State::Ready(_) => "",
            State::OfBefore => "it was prepared for another version of this engine, Mojo or MAX, or for another GPU",
            State::OfAnotherFile => "its file is another one than the one that was prepared",
            State::InPart => "it was prepared only in part, or is being prepared right now",
            State::NotMeasured => "how much of the GPU's memory it needs was not measured yet",
            State::Never => "it was never prepared",
        }
    }
}

/// What is in a prepared model's folder, in the order in which new ones are put there: models/ writes them all but measured.json, which comes
/// from the engine.
const FILES: [&str; 8] = ["graph.mef", "weights.bin", "model.json", "tokens.bin", "tokens.json", "chat.json", "measured.json", "ready.json"];
const FP8: &str = "-fp8";
const MOMENT: Duration = Duration::from_millis(50); // in which `put_in_place` renames a few files

/// A model can be prepared for several kinds of GPUs, and with conversations in 16 or in 8 bits. Each has a folder in this one, such as
/// sm_89 or sm_89-fp8, and `chosen` is the name of the one in use.
fn all_of(root: &Path, model: &str) -> PathBuf {
    root.join("data/prepared").join(model)
}

fn chosen(root: &Path, model: &str) -> String {
    fs::read_to_string(all_of(root, model).join("chosen")).map(|name| name.trim().to_string()).unwrap_or_default()
}

/// Whether the model's conversations are kept in 8 bits, as was chosen when it was prepared the last time.
pub fn fp8_kv(root: &Path, model: &str) -> bool {
    chosen(root, model).ends_with(FP8)
}

/// The folder for this PC's GPU, whether there is something in it or not.
pub fn folder_with(root: &Path, model: &str, fp8_kv: bool) -> PathBuf {
    let chosen = chosen(root, model);
    let before = chosen.trim_end_matches(FP8);
    let gpu = gpu::kind().unwrap_or(if before.is_empty() { "unknown" } else { before });
    all_of(root, model).join(format!("{gpu}{}", if fp8_kv { FP8 } else { "" }))
}

/// The one in use.
pub fn folder(root: &Path, model: &str) -> PathBuf {
    folder_with(root, model, fp8_kv(root, model))
}

/// From now on this one is in use.
pub fn choose(root: &Path, model: &str, folder: &Path) -> Result<(), Problem> {
    fs::write(all_of(root, model).join("chosen"), folder.file_name().ok_or("a folder without a name")?.as_encoded_bytes())?;
    Ok(())
}

/// Where models/ makes the files anew (models/__main__.py), while the old ones stay in use.
pub fn beside(folder: &Path) -> PathBuf {
    folder.with_added_extension("new")
}

/// Whether all of a model lies there, made from this file and from our files as they are now, so that only the measurement is left.
pub fn waits(root: &Path, folder: &Path, file: &Path) -> bool {
    let new = beside(folder);
    // the graph is the first that is moved away: if it is there, all are
    new.join(FILES[0]).exists() && ready_in(root, &new).is_some_and(|r| r.header.is_some() && r.is_from(file) && r.old(root).is_empty())
}

/// Moves what was made beside the folder into it. Meanwhile ready.json is missing, so the folder counts as not complete.
pub fn put_in_place(folder: &Path) -> Result<(), Problem> {
    let new = beside(folder);
    fs::create_dir_all(folder)?;
    let _ = fs::remove_file(folder.join("ready.json"));
    for name in FILES.iter().filter(|name| new.join(name).exists()) {
        fs::rename(new.join(name), folder.join(name))?;
    }
    fs::remove_dir(new)?;
    Ok(())
}

/// With other versions of Mojo and MAX a model must be prepared again.
pub fn state(root: &Path, model: &str) -> State {
    let folder = folder(root, model);
    let begun = folder.join("graph.mef").exists();
    let mut found = read(&folder);
    if found.is_none() && begun {
        sleep(MOMENT); // new files may be taking the place of the old ones right now, and ready.json comes last
        found = read(&folder);
    }
    match found {
        Some(ready) if !ready.fits(root) => State::OfBefore,
        Some(ready) if !ready.measured => State::NotMeasured,
        Some(ready) => State::Ready(ready),
        None if begun => State::InPart,
        None if beside(&folder).join(FILES[0]).exists() && ready_in(root, &beside(&folder)).is_some() => State::NotMeasured,
        None if beside(&folder).exists() => State::InPart,
        None if prepared_once(&all_of(root, model)) => State::OfBefore,
        None => State::Never,
    }
}

/// A prepared model that this engine can run.
pub fn ready(root: &Path, model: &str) -> Option<Ready> {
    if let State::Ready(ready) = state(root, model) { Some(ready) } else { None }
}

/// Until this is dropped, no other skiff prepares the model: both would write into the same folder.
pub fn alone(root: &Path, model: &str) -> Result<fs::File, Problem> {
    lock(&all_of(root, model), &format!("preparing {model}"))
}

/// Until this is dropped, no other skiff has this folder.
pub fn lock(folder: &Path, to: &str) -> Result<fs::File, Problem> {
    fs::create_dir_all(folder)?;
    let folder = fs::File::open(folder)?;
    if folder.try_lock().is_err() {
        eprintln!("waiting for another skiff, which is {to}");
        folder.lock()?;
    }
    Ok(folder)
}

/// The same for one of its folders, even if what it needs of the GPU's memory was not measured yet.
pub fn ready_in(root: &Path, folder: &Path) -> Option<Ready> {
    read(folder).filter(|r| r.fits(root))
}

/// The names of all, also of those that this engine cannot run.
pub fn names(root: &Path) -> Vec<String> {
    let all = fs::read_dir(root.join("data/prepared")).into_iter().flatten().flatten();
    let mut out: Vec<_> = all.filter(|f| prepared_once(&f.path())).filter_map(|f| f.file_name().into_string().ok()).collect();
    out.sort();
    out
}

/// Whether there is something in a model's folder, also from another version or for another GPU.
fn prepared_once(all: &Path) -> bool {
    fs::read_dir(all).into_iter().flatten().flatten().any(|folder| folder.path().join("ready.json").exists())
}

fn read(folder: &Path) -> Option<Ready> {
    let about: Value = serde_json::from_slice(&fs::read(folder.join("ready.json")).ok()?).ok()?;
    Some(Ready {
        version: about["version"].as_u64()?,
        ram: about["ram"].as_u64()?,
        fp8_kv: about["fp8_kv"].as_bool()?,
        measured: folder.join("measured.json").exists(),
        header: about["header"].as_str().map(String::from),
        tools: about["tools"].as_str().unwrap_or("").into(),
        sources: serde_json::from_value(about["sources"].clone()).ok()?,
    })
}

impl Ready {
    /// Whether it was made for these versions of the engine, Mojo and MAX.
    fn fits(&self, root: &Path) -> bool {
        self.version == version() && self.tools == tools(root)
    }

    /// GB of RAM that it takes when it starts.
    pub fn weights_ram(&self) -> u64 {
        self.ram
    }

    /// GB of RAM that the engine may take with this model: its experts, conversations, and what MAX needs.
    pub fn engine_ram(&self) -> u64 {
        self.ram + 7
    }

    /// Whether it was made from this file, as far as the file's header tells: another one can have the same name and size.
    pub fn is_from(&self, file: &Path) -> bool {
        self.header.as_ref().is_none_or(|header| gguf::number(file).is_ok_and(|now| now == *header))
    }

    /// Which of its parts were made with files of ours that have changed since: "model", and "text" for what turns text into tokens.
    pub fn old(&self, root: &Path) -> Vec<&str> {
        let now = |path: &String| fs::read(root.join(path)).map(|bytes| number_of(&what_matters(&bytes))).ok();
        self.sources
            .iter()
            .filter(|(_, files)| files.iter().any(|(path, number)| now(path).as_ref() != Some(number)))
            .map(|(part, _)| part.as_str())
            .collect()
    }
}

/// A program without empty lines and those that only say something to people. As in models/saving/sources.py.
fn what_matters(code: &[u8]) -> Vec<u8> {
    let lines = code.split(|b| *b == b'\n').filter(|line| !line.trim_ascii().is_empty() && !line.trim_ascii().starts_with(b"#"));
    lines.flat_map(|line| [line, b"\n"].concat()).collect()
}

/// The same for the same bytes only (FNV-1a).
pub fn number_of(bytes: &[u8]) -> String {
    let number = bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100000001b3));
    format!("{number:016x}")
}

/// Stands for these files, and for the versions of what compiles them.
pub fn number_of_files(root: &Path, files: &[PathBuf]) -> Result<String, Problem> {
    let mut all = tools(root).into_bytes();
    for file in files {
        all.extend(file.strip_prefix(root)?.as_os_str().as_encoded_bytes());
        all.extend(fs::read(file)?);
    }
    Ok(number_of(&all))
}

/// The lines of pixi.toml that say which Mojo and which MAX there are: what one version has compiled, another may not be able to run.
fn tools(root: &Path) -> String {
    let all = fs::read_to_string(root.join("pixi.toml")).unwrap_or_default();
    all.lines().filter(|line| line.starts_with("mojo = ") || line.starts_with("max = ")).collect::<Vec<_>>().join("\n")
}

/// All Mojo files in a folder and the folders in it, in a fixed order.
pub fn mojo_files(folder: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for path in fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()) {
        if path.is_dir() {
            out.extend(mojo_files(&path));
        } else if path.extension().is_some_and(|e| e == "mojo") {
            out.push(path);
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_versions_of_mojo_and_max_are_found() {
        let tools = tools(&Path::new(env!("CARGO_MANIFEST_DIR")).join(".."));
        assert!(tools.starts_with("mojo = \"==") && tools.contains("\nmax = ") && tools.lines().count() == 2, "{tools}");
    }

    #[test]
    fn a_change_makes_what_was_made_with_it_old() {
        let root = std::env::temp_dir().join(format!("llm-prepared-{}", std::process::id()));
        let place = folder_with(&root, "m", false);
        for folder in [root.join("kernels"), root.join("models"), place.clone()] {
            fs::create_dir_all(folder).unwrap();
        }
        fs::write(root.join("kernels/a.mojo"), "a").unwrap();
        fs::write(root.join("models/b.py"), "b").unwrap();
        let sources = serde_json::json!({"model": {"kernels/a.mojo": number_of(b"a\n")}, "text": {"models/b.py": number_of(b"b\n")}});
        let about = serde_json::json!({"version": version(), "ram": 1, "fp8_kv": false, "sources": sources, "tools": ""});
        fs::write(place.join("ready.json"), about.to_string()).unwrap();
        assert!(ready(&root, "m").is_none()); // nothing was measured yet
        fs::write(place.join("measured.json"), "{}").unwrap();
        let old = || ready(&root, "m").unwrap().old(&root).join(" ");
        assert_eq!((names(&root), old()), (vec!["m".to_string()], String::new()));
        fs::write(root.join("kernels/a.mojo"), "# only a note\n\na").unwrap();
        let noted = old();
        fs::write(root.join("kernels/a.mojo"), "changed").unwrap();
        let changed = old();
        fs::remove_dir_all(&root).unwrap();
        assert_eq!((noted.as_str(), changed.as_str()), ("", "model"));
    }

    #[test]
    fn why_a_model_cannot_be_used() {
        let root = std::env::temp_dir().join(format!("llm-state-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("pixi.toml"), "mojo = \"==1\"\nmax = \"==1\"\n").unwrap();
        let place = folder_with(&root, "m", false);
        let now = || {
            let state = state(&root, "m");
            assert_eq!(matches!(state, State::Ready(_)), ready(&root, "m").is_some());
            state.problem().split(' ').take(4).collect::<Vec<_>>().join(" ")
        };
        let write = |folder: &Path, version: u64| {
            let about = serde_json::json!({"version": version, "ram": 1, "fp8_kv": false, "sources": {}, "tools": tools(&root)});
            fs::write(folder.join("ready.json"), about.to_string()).unwrap();
        };
        let mut seen = vec![now()];
        let new = beside(&place);
        fs::create_dir_all(&new).unwrap(); // while models/ works
        seen.push(now());
        fs::write(new.join("graph.mef"), "").unwrap();
        write(&new, version());
        seen.push(now());
        fs::write(new.join("measured.json"), "").unwrap();
        fs::create_dir_all(&place).unwrap();
        fs::rename(new.join("graph.mef"), place.join("graph.mef")).unwrap(); // while they are put in place
        seen.push(now());
        put_in_place(&place).unwrap();
        assert!(!new.exists());
        seen.push(now());
        write(&place, version() - 1);
        seen.push(now());
        write(&place, version());
        fs::write(root.join("pixi.toml"), "mojo = \"==2\"\nmax = \"==1\"\n").unwrap();
        seen.push(now());
        fs::rename(&place, place.with_file_name("another-gpu")).unwrap();
        seen.push(now());
        // ready.json is away for a moment while new files are put in place
        fs::rename(place.with_file_name("another-gpu"), &place).unwrap();
        fs::remove_file(place.join("ready.json")).unwrap();
        let moment = std::thread::scope(|all| {
            all.spawn(|| {
                sleep(MOMENT / 5);
                write(&place, version());
            });
            now()
        });
        fs::remove_dir_all(&root).unwrap();
        let (part, before) = ("it was prepared only", "it was prepared for");
        assert_eq!(seen, ["it was never prepared", part, "how much of the", part, "", before, before, before]);
        assert_eq!(moment, "");
    }

    #[test]
    fn a_model_can_be_prepared_in_two_ways() {
        let root = std::env::temp_dir().join(format!("llm-chosen-{}", std::process::id()));
        let all = root.join("data/prepared/m");
        fs::create_dir_all(&all).unwrap();
        let before = fp8_kv(&root, "m");
        choose(&root, "m", &folder_with(&root, "m", false)).unwrap();
        let first = (fp8_kv(&root, "m"), folder(&root, "m") == folder_with(&root, "m", false));
        choose(&root, "m", &folder_with(&root, "m", true)).unwrap();
        let second = (fp8_kv(&root, "m"), folder(&root, "m") == folder_with(&root, "m", true));
        fs::remove_dir_all(&root).unwrap();
        assert_eq!((before, first, second), (false, (false, true), (true, true)));
    }

    #[test]
    fn all_languages_mean_the_same() {
        let agreed = &AGREED;
        assert_eq!(crate::ENGINE_SETTINGS.join(" "), "--length --vram --keep --disk --spec --chunk");
        for (text, number) in agreed["numbers_of"].as_object().unwrap() {
            assert_eq!(*number, number_of(text.as_bytes()));
        }
        let text = |name: &str| agreed["code"][name].as_str().unwrap().as_bytes().to_vec();
        assert_eq!(what_matters(&text("text")), text("matters"));
    }
}
