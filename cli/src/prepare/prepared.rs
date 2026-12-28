//! What has been made from our own files and is still up to date: the compiled engine, and prepared models.
//!
//! Both remember a number for the files they were made from. Times of files would not do: git gives a file a new one without changing it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::gpu;
use crate::Problem;

pub const VERSION: u64 = 8; // of prepared models: format/shared.json

/// `ready.json`, which models/ writes last: without it a folder is not complete.
pub struct Ready {
    version: u64,
    ram: u64,                                            // GB of experts
    pub fp8_kv: bool,                                    // whether conversations are kept in 8 bits
    pub measured: bool,                                  // whether the engine knows how much of the GPU's memory a step needs
    sources: BTreeMap<String, BTreeMap<String, String>>, // the files of ours that its parts were made with
    tools: String,                                       // and Mojo and MAX
}

/// What models/ writes, and before version 8 not in a folder for each GPU but in the model's own.
const FILES: [&str; 7] = ["graph.mef", "weights.bin", "model.json", "tokens.bin", "tokens.json", "chat.json", "ready.json"];
const FP8: &str = "-fp8";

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
    let chosen = chosen(root, model);
    let before = || read(&all_of(root, model)).is_some_and(|r| r.fp8_kv);
    chosen.ends_with(FP8) || (chosen.is_empty() && before())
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

/// From now on this one is in use. What an older version left in the model's own folder is not needed any more.
pub fn choose(root: &Path, model: &str, folder: &Path) -> Result<(), Problem> {
    let all = all_of(root, model);
    fs::write(all.join("chosen"), folder.file_name().ok_or("a folder without a name")?.as_encoded_bytes())?;
    for name in FILES {
        let _ = fs::remove_file(all.join(name));
    }
    Ok(())
}

/// A prepared model that this engine can run: with other versions of Mojo and MAX it must be prepared again.
pub fn ready(root: &Path, model: &str) -> Option<Ready> {
    ready_in(root, &folder(root, model)).filter(|r| r.measured)
}

/// The same for one of its folders, even if what it needs of the GPU's memory was not measured yet.
pub fn ready_in(root: &Path, folder: &Path) -> Option<Ready> {
    read(folder).filter(|r| r.version == VERSION && r.tools == tools(root))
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
    let inner = fs::read_dir(all).into_iter().flatten().flatten().map(|f| f.path());
    inner.chain([all.to_path_buf()]).any(|folder| folder.join("ready.json").exists())
}

fn read(folder: &Path) -> Option<Ready> {
    let about: Value = serde_json::from_slice(&fs::read(folder.join("ready.json")).ok()?).ok()?;
    Some(Ready {
        version: about["version"].as_u64()?,
        ram: about["ram"].as_u64()?,
        fp8_kv: about["fp8_kv"].as_bool()?,
        measured: folder.join("measured.json").exists(),
        tools: about["tools"].as_str().unwrap_or("").into(),
        sources: serde_json::from_value(about["sources"].clone()).ok()?,
    })
}

impl Ready {
    /// GB of RAM that the engine may take with this model: its experts, conversations, and what MAX needs.
    pub fn engine_ram(&self) -> u64 {
        self.ram + 7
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
        let about = serde_json::json!({"version": VERSION, "ram": 1, "fp8_kv": false, "sources": sources, "tools": ""});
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
    fn a_model_can_be_prepared_in_two_ways() {
        let root = std::env::temp_dir().join(format!("llm-chosen-{}", std::process::id()));
        let all = root.join("data/prepared/m");
        fs::create_dir_all(all.join("kv")).unwrap();
        let old = serde_json::json!({"version": 7, "ram": 1, "fp8_kv": true, "sources": {}, "tools": ""});
        fs::write(all.join("ready.json"), old.to_string()).unwrap(); // as version 7 left it
        let before = (names(&root), fp8_kv(&root, "m"), ready(&root, "m").is_some());
        choose(&root, "m", &folder_with(&root, "m", false)).unwrap();
        let first = (fp8_kv(&root, "m"), all.join("ready.json").exists(), all.join("kv").exists());
        choose(&root, "m", &folder_with(&root, "m", true)).unwrap();
        let second = (fp8_kv(&root, "m"), folder(&root, "m") == folder_with(&root, "m", true));
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(before, (vec!["m".to_string()], true, false));
        assert_eq!((first, second), ((false, false, true), (true, true)));
    }

    #[test]
    fn all_languages_mean_the_same() {
        let agreed: Value = serde_json::from_str(include_str!("../../../format/shared.json")).unwrap();
        assert_eq!(agreed["prepared"], VERSION);
        let ours: Vec<_> = crate::ENGINE_SETTINGS.iter().map(|name| name.trim_start_matches("--")).collect();
        let all = agreed["engine_settings"].as_array().unwrap();
        assert!(all[3..].iter().eq(ours.iter()), "{all:?}"); // "data", "prepared" and "measure" are not for people
        for (text, number) in agreed["numbers_of"].as_object().unwrap() {
            assert_eq!(*number, number_of(text.as_bytes()));
        }
        let text = |name: &str| agreed["code"][name].as_str().unwrap().as_bytes().to_vec();
        assert_eq!(what_matters(&text("text")), text("matters"));
    }
}
