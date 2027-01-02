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
    let bin = root.join("data/bin/llm");
    let stamp = root.join("data/bin/llm.sources");
    let mut files = prepared::mojo_files(&root.join("engine"));
    files.extend(prepared::mojo_files(&root.join("shared"))); // what it has in common with the kernels
    let number = prepared::number_of_files(root, &files)?;
    if bin.exists() && fs::read_to_string(&stamp).is_ok_and(|s| s == number) {
        return Ok(bin);
    }
    eprintln!("compiling the engine");
    fs::create_dir_all(root.join("data/bin"))?;
    let new = root.join("data/bin/llm.new");
    let command = words([&"mojo", &"build", &"-I", &root.join("engine"), &"-I", &root, &root.join("engine/main.mojo"), &"-o", &new]);
    let code = limited::run(&command, &Limits { stdin: false, ..Limits::from_env()? })?;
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
    if let Some(ready) = prepared::ready_in(root, &folder).filter(|r| r.measured) {
        let old = ready.old(root);
        if old == ["text"] {
            // this takes seconds, all of it a minute or two
            let code = make(root, &model, &folder, Some("--only-text"))?;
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

/// All steps: the check of the file, what models/ does, and the measurement of what a step needs of the GPU's memory.
fn make_ready(root: &Path, model: &Model, fp8_kv: bool) -> Result<i32, Problem> {
    if let Some(problem) = gguf::problem(&model.file) {
        return Err(format!("{} cannot be prepared: {problem}", model.name).into());
    }
    let folder = prepared::folder_with(root, &model.name, fp8_kv);
    eprintln!("preparing {}, once{}", model.name, if fp8_kv { " (conversations in 8 bits)" } else { "" });
    if !prepared::ready_in(root, &folder).is_some_and(|r| !r.measured && r.old(root).is_empty()) {
        let code = make(root, model, &folder, fp8_kv.then_some("--fp8-kv"))?;
        if code != 0 {
            return Ok(code);
        }
    } // else only the measurement is left, which was interrupted the last time
    let ready = prepared::ready_in(root, &folder).ok_or("the model is not ready, although it was prepared")?;
    eprintln!("measuring how much of the GPU's memory it needs");
    let command = words([&engine(root)?, &model.file, &"--prepared", &folder, &"--measure", &"on"]);
    let from_env = Limits::from_env()?;
    let code = limited::run(&command, &Limits { memory: from_env.memory.or(Some(ready.engine_ram())), stdin: false, ..from_env })?;
    if code == 0 {
        prepared::choose(root, &model.name, &folder)?;
    }
    Ok(code)
}

fn make(root: &Path, model: &Model, folder: &Path, setting: Option<&str>) -> Result<i32, Problem> {
    let _ = fs::create_dir_all(root.join("data/prepared").join(&model.name));
    let mut command = words([&"python", &"-u", &"-m", &"models", &model.file, &folder]);
    command.extend(setting.map(OsString::from));
    let from_env = Limits::from_env()?;
    limited::run(&command, &Limits { memory: from_env.memory.or(Some(14)), stdin: false, ..from_env })
}

/// Sees to it that the model can be used: prepares it if that is still to do. If only what turns text into tokens is old, that alone is made
/// again, which takes seconds; if it fails, the old files are still there, and better than no answer.
fn bring_up_to_date(
    root: &Path,
    model: &str,
    make_text: impl FnOnce() -> Result<i32, Problem>,
    make_all: impl FnOnce() -> Result<i32, Problem>,
) -> Result<(), Problem> {
    let old = || prepared::ready(root, model).map(|ready| ready.old(root).join(" ")); // None: it cannot be used
    if old().is_none_or(|parts| parts == "text") {
        let _alone = prepared::alone(root, model)?; // and then look again, as another skiff may have done it meanwhile
        if old().is_some_and(|parts| parts == "text") {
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
        &model.name,
        || make(root, &model, &prepared::folder(root, &model.name), Some("--only-text")),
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
        let results = [bring_up_to_date(&root, "m", make, never), bring_up_to_date(&root, "m", never, never)];
        // if that fails, the old ones are used; but whoever stops it does not want to go on
        fs::write(place.join("ready.json"), about("old")).unwrap();
        let failed = [
            bring_up_to_date(&root, "m", || Ok(1), never).is_ok(),
            bring_up_to_date(&root, "m", || Err("no python".into()), never).is_ok(),
            bring_up_to_date(&root, "m", || Ok(INTERRUPTED), never).is_ok(),
        ];
        let still = prepared::ready(&root, "m").is_some();
        fs::remove_dir_all(&root).unwrap();
        assert!(results.iter().all(Result::is_ok) && made.get() == 1);
        assert_eq!((failed, still), ([true, true, false], true));
    }

    #[test]
    fn two_at_the_same_time_make_it_once() {
        let (root, place) = root_with_old_text("twice");
        let (begun, has_begun) = std::sync::mpsc::channel();
        std::thread::scope(|all| {
            all.spawn(|| {
                let make = || {
                    fs::remove_file(place.join("ready.json"))?; // as models/ does
                    begun.send(())?;
                    std::thread::sleep(Duration::from_millis(300));
                    fs::write(place.join("ready.json"), about("new"))?;
                    Ok(0)
                };
                bring_up_to_date(&root, "m", make, never).unwrap();
            });
            has_begun.recv().unwrap();
            bring_up_to_date(&root, "m", never, never).unwrap();
        });
        fs::remove_dir_all(&root).unwrap();
    }
}
