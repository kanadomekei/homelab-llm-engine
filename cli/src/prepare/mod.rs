//! Compiles the engine when needed, prepares models, and starts the engine with one.

pub mod gguf;
pub mod gpu;
pub mod models;
pub mod prepared;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use crate::Problem;
use crate::limited::{self, INTERRUPTED, Limits};
use models::Model;

/// The repository: `PIXI_PROJECT_ROOT`, or the nearest folder above with a pixi.toml.
pub fn find_root() -> PathBuf {
    if let Some(root) = std::env::var_os("PIXI_PROJECT_ROOT").filter(|p| !p.is_empty()) {
        return root.into();
    }
    [std::env::current_dir(), std::env::current_exe()]
        .into_iter()
        .flatten()
        .find_map(|from| from.ancestors().find(|dir| dir.join("pixi.toml").exists()).map(Path::to_path_buf))
        .unwrap_or_else(|| ".".into())
}

fn words<const N: usize>(words: [&dyn AsRef<std::ffi::OsStr>; N]) -> Vec<OsString> {
    words.iter().map(|w| w.as_ref().to_os_string()).collect()
}

/// `data/bin/llm`, compiled again if its files or Mojo itself have changed.
fn engine(root: &Path) -> Result<PathBuf, Problem> {
    compiled(root, |new| {
        let command = words([&"mojo", &"build", &"-I", &root.join("engine"), &"-I", &root, &root.join("engine/main.mojo"), &"-o", &new]);
        limited::run(&command, &Limits { stdin: false, ..Limits::from_env()? })
    })
}

/// `compile` writes the engine to where it is told.
fn compiled(root: &Path, compile: impl FnOnce(&Path) -> Result<i32, Problem>) -> Result<PathBuf, Problem> {
    let bin = root.join("data/bin/llm");
    let stamp = root.join("data/bin/llm.sources");
    let mut files = prepared::mojo_files(&root.join("engine"));
    files.extend(prepared::mojo_files(&root.join("shared"))); // what it has in common with the kernels
    let number = prepared::number_of_files(root, &files)?;
    let is_there = || bin.exists() && fs::read_to_string(&stamp).is_ok_and(|s| s == number);
    if is_there() {
        return Ok(bin);
    }
    let _alone = prepared::lock(&root.join("data/bin"), "compiling the engine")?;
    if is_there() {
        return Ok(bin); // it has done so meanwhile
    }
    eprintln!("compiling the engine");
    let new = root.join("data/bin/llm.new");
    let code = compile(&new)?;
    if code != 0 {
        return Err(format!("mojo build failed with status {code}").into());
    }
    fs::rename(&new, &bin)?;
    fs::write(&stamp, number)?;
    Ok(bin)
}

/// `prepare MODEL [--fp8-kv on|off]`. Without the setting it stays as it was.
pub fn prepare(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let (name, fp8_kv) = match args {
        [name] => (name, None),
        [name, setting] if setting == "--fp8-kv" => (name, Some(true)),
        [name, setting, value] if setting == "--fp8-kv" && ["on", "off"].contains(&value.as_str()) => (name, Some(value == "on")),
        _ => return Err("usage: pixi run prepare MODEL [--fp8-kv on|off]".into()),
    };
    let model = models::find_file(root, name)?;
    let _alone = prepared::alone(root, &model.name)?;
    let before = prepared::fp8_kv(root, &model.name);
    let fp8_kv = fp8_kv.unwrap_or(before);
    let folder = prepared::folder_with(root, &model.name, fp8_kv);
    if let Some(ready) = prepared::ready_in(root, &folder).filter(|r| r.measured && r.is_from(&model.file)) {
        let old = ready.old(root);
        if old == ["text"] {
            // this takes seconds, all of it a minute or two
            let code = make_text(root, &model, &folder)?;
            if code != 0 {
                return Ok(code);
            }
        }
        if old == ["text"] || (old.is_empty() && fp8_kv != before) {
            prepared::choose(root, &model.name, &folder)?;
            return Ok(0);
        }
    }
    make_ready(root, &model, fp8_kv)
}

/// All steps: the check of the file, what models/ does, the measurement of what a step needs of the GPU's memory, and the change from the old
/// files to the new ones.
fn make_ready(root: &Path, model: &Model, fp8_kv: bool) -> Result<i32, Problem> {
    if let Some(problem) = gguf::problem(&model.file) {
        return Err(format!("{} cannot be prepared: {problem}", model.name).into());
    }
    let folder = prepared::folder_with(root, &model.name, fp8_kv);
    eprintln!("preparing {}, once{}", model.name, if fp8_kv { " (conversations in 8 bits)" } else { "" });
    let measure = |new: &Path, ram| {
        eprintln!("measuring how much of the GPU's memory it needs");
        let command = words([&engine(root)?, &model.file, &"--prepared", &new, &"--measure", &"on"]);
        let from_env = Limits::from_env()?;
        limited::run(&command, &Limits { memory: from_env.memory.or(Some(ram)), stdin: false, ..from_env })
    };
    let code = renew(root, &folder, &model.file, || make(root, model, &folder, fp8_kv.then_some("--fp8-kv")), measure)?;
    if code == 0 {
        prepared::choose(root, &model.name, &folder)?;
    }
    Ok(code)
}

/// `make` writes the new files beside the folder, and `measure` measures there. Only what has come through both takes the old files' place:
/// whatever goes wrong before, they can still be used.
fn renew(
    root: &Path,
    folder: &Path,
    file: &Path,
    make: impl FnOnce() -> Result<i32, Problem>,
    measure: impl FnOnce(&Path, u64) -> Result<i32, Problem>,
) -> Result<i32, Problem> {
    if !prepared::waits(root, folder, file) {
        let code = make()?;
        if code != 0 {
            return Ok(code);
        }
    } // else only the measurement is left, which was interrupted or failed the last time
    let new = prepared::beside(folder);
    let ready = prepared::ready_in(root, &new).ok_or("the model is not ready, although it was prepared")?;
    let code = measure(&new, ready.engine_ram())?;
    if code == 0 {
        prepared::put_in_place(folder)?;
    }
    Ok(code)
}

/// Only what turns text into tokens, for a model that can be used.
fn make_text(root: &Path, model: &Model, folder: &Path) -> Result<i32, Problem> {
    let code = make(root, model, folder, Some("--only-text"))?;
    if code == 0 {
        prepared::put_in_place(folder)?;
    }
    Ok(code)
}

/// What models/ does. Its files come beside the folder.
fn make(root: &Path, model: &Model, folder: &Path, setting: Option<&str>) -> Result<i32, Problem> {
    let _ = fs::create_dir_all(root.join("data/prepared").join(&model.name));
    let mut command = words([&"python", &"-u", &"-m", &"models", &model.file, &folder]);
    command.extend(setting.map(OsString::from));
    let from_env = Limits::from_env()?;
    limited::run(&command, &Limits { memory: from_env.memory.or(Some(14)), stdin: false, ..from_env })
}

/// For the checks that need no GPU: only what turns text into tokens, if that is old.
pub fn renew_text(root: &Path, model: &Model) -> Result<(), Problem> {
    renew_text_with(root, model, || make_text(root, model, &prepared::folder(root, &model.name)))
}

/// Not if all new files wait for their measurement: to make the text again would remove them.
fn renew_text_with(root: &Path, model: &Model, make_text: impl FnOnce() -> Result<i32, Problem>) -> Result<(), Problem> {
    let old = || prepared::ready(root, &model.name).is_some_and(|r| r.is_from(&model.file) && r.old(root).contains(&"text"));
    let waits = || prepared::waits(root, &prepared::folder(root, &model.name), &model.file);
    if old() && !waits() {
        let _alone = prepared::alone(root, &model.name)?;
        if old() && !waits() {
            make_text()?;
        }
    }
    Ok(())
}

/// Sees to it that the model can be used: prepares it if that is still to do. If what turns text into tokens is old, that alone is made
/// again, which takes seconds; if it fails, the old files are still there, and better than no answer. But not if they are from another file.
fn bring_up_to_date(
    root: &Path,
    Model { name: model, file }: &Model,
    make_text: impl FnOnce() -> Result<i32, Problem>,
    make_all: impl FnOnce() -> Result<i32, Problem>,
) -> Result<(), Problem> {
    let old = || prepared::ready(root, model).filter(|r| r.is_from(file)).map(|r| r.old(root).join(" ")); // None: it cannot be used
    let old_text = || old().is_some_and(|parts| parts.contains("text"));
    // New files that lie beside them may be measured right now. With another engine on the GPU, the measurement would be wrong
    let waits = || prepared::waits(root, &prepared::folder(root, model), file);
    if old().is_none() || old_text() || waits() {
        let _alone = prepared::alone(root, model)?; // and then look again, as another skiff may have done it meanwhile
        if old_text() && !waits() {
            eprintln!("preparing {model} again, only what turns text into tokens");
            let problem = match make_text() {
                Ok(0) => None,
                Ok(INTERRUPTED) => return Err("stopped".into()),
                Ok(code) => Some(format!("status {code}")),
                Err(problem) => Some(problem.to_string()),
            };
            if let Some(problem) = problem {
                eprintln!("(that failed: {problem}. It starts with the old files; to try again: pixi run prepare {model})");
            }
        }
        if old().is_none() {
            let code = make_all()?;
            if code != 0 {
                return Err(format!("preparing {model} failed with status {code}").into());
            }
        }
    }
    if old().is_some_and(|parts| parts.contains("model")) {
        eprintln!("(the model's definition has changed since it was prepared: pixi run prepare {model})");
    }
    Ok(())
}

/// What an engine can start with.
pub struct Start {
    bin: PathBuf,
    model: Model,
    ram: u64, // GB that it may take
}

/// Compiles the engine and prepares the model, where that is still to do.
pub fn get_ready(root: &Path, name: &str) -> Result<Start, Problem> {
    let bin = engine(root)?;
    let model = models::find_file(root, name)?;
    bring_up_to_date(
        root,
        &model,
        || make_text(root, &model, &prepared::folder(root, &model.name)),
        || make_ready(root, &model, prepared::fp8_kv(root, &model.name)),
    )?;
    let ram = prepared::ready(root, &model.name).ok_or("the model is not ready, although it was prepared")?.engine_ram();
    Ok(Start { bin, model, ram })
}

/// Runs the engine with a model until its input ends. Questions come in and answers go out there (engine/front/service.mojo).
pub fn run(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let [name, rest @ ..] = args else { return Err("usage: skiff engine MODEL [settings]".into()) };
    let start = get_ready(root, name)?;
    let mut command =
        words([&start.bin, &start.model.file, &"--prepared", &prepared::folder(root, &start.model.name), &"--data", &root.join("data")]);
    command.extend(rest.iter().map(OsString::from));
    let from_env = Limits::from_env()?;
    limited::run(&command, &Limits { memory: from_env.memory.or(Some(start.ram)), until_input_ends: true, ..from_env })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    /// A root with the model "m", prepared with an older file for its text.
    fn root_with_old_text(name: &str) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("llm-{name}-{}", std::process::id()));
        let place = prepared::folder_with(&root, "m", false);
        fs::create_dir_all(&place).unwrap();
        fs::write(root.join("tokens.py"), "new").unwrap();
        fs::write(place.join("measured.json"), "").unwrap();
        fs::write(place.join("graph.mef"), "").unwrap();
        fs::write(place.join("ready.json"), about("old")).unwrap();
        (root, place)
    }

    fn about(text: &str) -> String {
        let sources = serde_json::json!({"model": {}, "text": {"tokens.py": prepared::number_of(format!("{text}\n").as_bytes())}});
        serde_json::json!({"version": crate::AGREED["prepared"], "ram": 1, "fp8_kv": false, "sources": sources, "tools": ""}).to_string()
    }

    fn m() -> Model {
        Model { name: "m".into(), file: "m.gguf".into() }
    }

    fn never() -> Result<i32, Problem> {
        panic!("this was not to be made")
    }

    #[test]
    fn text_files_that_are_old_are_made_again() {
        let (root, place) = root_with_old_text("text");
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            fs::write(place.join("ready.json"), about("new"))?;
            Ok(0)
        };
        let results = [bring_up_to_date(&root, &m(), make, never), bring_up_to_date(&root, &m(), never, never)];
        // if that fails, the old ones are used; but whoever stops it does not want to go on
        fs::write(place.join("ready.json"), about("old")).unwrap();
        let failed = [
            bring_up_to_date(&root, &m(), || Ok(1), never).is_ok(),
            bring_up_to_date(&root, &m(), || Err("no python".into()), never).is_ok(),
            bring_up_to_date(&root, &m(), || Ok(INTERRUPTED), never).is_ok(),
        ];
        let still = prepared::ready(&root, "m").is_some();
        fs::remove_dir_all(&root).unwrap();
        assert!(results.iter().all(Result::is_ok) && made.get() == 1);
        assert_eq!((failed, still), ([true, true, false], true));
    }

    /// The beginning of a model's file, whose tokens have this name: as long as with another one of the same length.
    fn header(name: &str) -> Vec<u8> {
        let text = |text: &str| [&(text.len() as u64).to_le_bytes(), text.as_bytes()].concat();
        [b"GGUF".as_slice(), &3u32.to_le_bytes(), &0u64.to_le_bytes(), &1u64.to_le_bytes(), &text("name"), &8u32.to_le_bytes(), &text(name)].concat()
    }

    #[test]
    fn the_old_files_stay_until_the_new_ones_are_measured() {
        let root = std::env::temp_dir().join(format!("llm-renew-{}", std::process::id()));
        let (place, file) = (prepared::folder_with(&root, "m", false), root.join("m.gguf"));
        let new = prepared::beside(&place);
        fs::create_dir_all(&place).unwrap();
        fs::write(&file, header("one")).unwrap();
        let write = |folder: &Path, graph: &str| {
            fs::create_dir_all(folder).unwrap();
            fs::write(folder.join("graph.mef"), graph).unwrap();
            let about = serde_json::json!({"version": crate::AGREED["prepared"], "ram": 1, "fp8_kv": false, "sources": {}, "tools": "",
                "header": gguf::number(&file).unwrap()});
            fs::write(folder.join("ready.json"), about.to_string()).unwrap();
        };
        write(&place, "old");
        fs::write(place.join("measured.json"), "old").unwrap();
        let made = Cell::new(0);
        let make = |graph: &'static str| {
            let (made, write, new) = (&made, &write, &new);
            move || {
                made.set(made.get() + 1);
                let _ = fs::remove_dir_all(new);
                write(new, graph);
                Ok(0)
            }
        };
        let measure = |new: &Path, ram| {
            assert_eq!(ram, 8);
            fs::write(new.join("measured.json"), "new")?;
            Ok(0)
        };
        let used = || {
            let usable = prepared::ready(&root, "m").is_some();
            (usable, ["graph.mef", "measured.json"].map(|name| fs::read_to_string(place.join(name)).unwrap_or_default()).join(" "))
        };
        let mut seen = vec![];
        let results = [
            renew(&root, &place, &file, || Ok(1), |_, _| panic!("there is nothing to measure")).unwrap(),
            renew(&root, &place, &file, make("new"), |_, _| Ok(1)).unwrap(), // such as when other programs have the GPU's memory
        ];
        seen.push(used());
        let stopped = renew(&root, &place, &file, never, |_, _| Err("no engine".into())).is_err(); // no need to make them once more
        seen.push(used());
        let last = renew(&root, &place, &file, never, measure).unwrap();
        seen.push(used());
        // those that wait for their measurement are of no use if the model's file is another one by now
        renew(&root, &place, &file, make("newer"), |_, _| Ok(1)).unwrap();
        fs::write(&file, header("two")).unwrap();
        renew(&root, &place, &file, make("newest"), measure).unwrap();
        seen.push(used());
        let left = new.exists();
        fs::remove_dir_all(&root).unwrap();
        assert_eq!((results, stopped, last, made.get(), left), ([1, 1], true, 0, 3, false));
        assert_eq!(
            seen.iter().map(|(usable, files)| (*usable, files.as_str())).collect::<Vec<_>>(),
            [(true, "old old"), (true, "old old"), (true, "new new"), (true, "newest new")]
        );
    }

    #[test]
    fn another_file_of_the_same_name_and_size_is_prepared() {
        let (root, place) = root_with_old_text("file");
        let model = Model { name: "m".into(), file: root.join("m.gguf") };
        let write = |header: Option<String>| {
            let mut ready: serde_json::Value = serde_json::from_str(&about("new")).unwrap();
            ready["header"] = header.into();
            fs::write(place.join("ready.json"), ready.to_string())
        };
        fs::write(&model.file, header("one")).unwrap();
        assert_eq!(gguf::number(&model.file).unwrap(), "9677261d61768854"); // the same in tests/preparing.py
        write(None).unwrap(); // as it was prepared before this was noted
        bring_up_to_date(&root, &model, never, never).unwrap();
        write(Some(gguf::number(&model.file).unwrap())).unwrap();
        bring_up_to_date(&root, &model, never, never).unwrap();
        fs::write(&model.file, header("two")).unwrap();
        let made = Cell::new(false);
        let make = || {
            made.set(true);
            write(Some(gguf::number(&model.file)?))?;
            Ok(0)
        };
        bring_up_to_date(&root, &model, never, make).unwrap();
        fs::remove_dir_all(&root).unwrap();
        assert!(made.get());
    }

    #[test]
    fn old_text_files_are_made_again_even_if_all_is_old() {
        let (root, place) = root_with_old_text("both");
        let write = |folder: &Path, text: &str, header: Option<String>| {
            let mut ready: serde_json::Value = serde_json::from_str(&about(text)).unwrap();
            ready["sources"]["model"] = if text == "waiting" { serde_json::json!({}) } else { serde_json::json!({"gone.mojo": ""}) };
            ready["sources"]["text"] = if text == "waiting" { serde_json::json!({}) } else { ready["sources"]["text"].clone() };
            ready["header"] = header.into();
            fs::write(folder.join("ready.json"), ready.to_string())
        };
        let model = Model { name: "m".into(), file: root.join("m.gguf") };
        fs::write(&model.file, header("one")).unwrap();
        write(&place, "old", None).unwrap();
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            write(&place, "new", None)?;
            Ok(0)
        };
        bring_up_to_date(&root, &model, make, never).unwrap();
        bring_up_to_date(&root, &model, never, never).unwrap();
        write(&place, "old", None).unwrap();
        renew_text_with(&root, &model, make).unwrap(); // as the checks do
        renew_text_with(&root, &model, never).unwrap();
        // but not while all new files only wait for their measurement: to make the text again would remove them
        write(&place, "old", None).unwrap();
        let new = prepared::beside(&place);
        fs::create_dir_all(&new).unwrap();
        fs::write(new.join("graph.mef"), "").unwrap();
        write(&new, "waiting", Some(gguf::number(&model.file).unwrap())).unwrap();
        bring_up_to_date(&root, &model, never, never).unwrap();
        renew_text_with(&root, &model, never).unwrap();
        // and while another skiff measures them, no engine starts
        write(&place, "new", None).unwrap();
        let alone = prepared::alone(&root, "m").unwrap();
        let (say, hear) = std::sync::mpsc::channel();
        let early = std::thread::scope(|all| {
            all.spawn(|| {
                bring_up_to_date(&root, &model, never, never).unwrap();
                say.send(()).unwrap();
            });
            let early = hear.recv_timeout(Duration::from_millis(200)).is_ok();
            drop(alone);
            hear.recv_timeout(Duration::from_secs(10)).unwrap();
            early
        });
        fs::remove_dir_all(&root).unwrap();
        assert!(made.get() == 2 && !early);
    }

    #[test]
    fn two_at_the_same_time_compile_the_engine_once() {
        let root = std::env::temp_dir().join(format!("llm-compile-{}", std::process::id()));
        fs::create_dir_all(root.join("engine")).unwrap();
        fs::write(root.join("engine/main.mojo"), "").unwrap();
        let times = std::sync::atomic::AtomicUsize::new(0);
        let compile = |new: &Path| {
            times.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(100));
            fs::write(new, "")?;
            Ok(0)
        };
        std::thread::scope(|all| {
            for _ in 0..3 {
                all.spawn(|| assert!(compiled(&root, compile).unwrap().exists()));
            }
        });
        let once = times.load(std::sync::atomic::Ordering::Relaxed);
        let failed = (fs::write(root.join("engine/main.mojo"), "changed").is_ok(), compiled(&root, |_| Ok(1)).is_err());
        fs::remove_dir_all(&root).unwrap();
        assert_eq!((once, failed), (1, (true, true)));
    }

    #[test]
    fn two_at_the_same_time_make_it_once() {
        let (root, place) = root_with_old_text("twice");
        let (begun, has_begun) = std::sync::mpsc::channel();
        std::thread::scope(|all| {
            all.spawn(|| {
                let make = || {
                    fs::remove_file(place.join("ready.json"))?; // as `put_in_place` does
                    begun.send(())?;
                    std::thread::sleep(Duration::from_millis(300));
                    fs::write(place.join("ready.json"), about("new"))?;
                    Ok(0)
                };
                bring_up_to_date(&root, &m(), make, never).unwrap();
            });
            has_begun.recv().unwrap();
            bring_up_to_date(&root, &m(), never, never).unwrap();
        });
        fs::remove_dir_all(&root).unwrap();
    }
}
