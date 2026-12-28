//! Compiles the engine when needed, prepares models, and starts the engine with one.

pub mod gguf;
pub mod gpu;
pub mod models;
pub mod prepared;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use crate::Problem;
use crate::limited::{self, Limits};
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
    match prepared::ready(root, &model.name) {
        Some(ready) if !ready.old(root).is_empty() => {
            eprintln!("(the model's definition has changed since it was prepared: pixi run prepare {name})");
        }
        Some(_) => {}
        None => {
            let code = make_ready(root, &model, prepared::fp8_kv(root, &model.name))?;
            if code != 0 {
                return Err(format!("preparing {} failed with status {code}", model.name).into());
            }
        }
    }
    let ram = prepared::ready(root, &model.name).ok_or("the model is not ready, although it was prepared")?.engine_ram();
    Ok(Start { bin, model, ram })
}

/// Runs the engine with a model until its input ends. Questions come in and answers go out there (engine/front/service.mojo).
pub fn run(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let [name, rest @ ..] = args else { return Err("usage: llm-cli engine MODEL [settings]".into()) };
    let start = get_ready(root, name)?;
    let mut command =
        words([&start.bin, &start.model.file, &"--prepared", &prepared::folder(root, &start.model.name), &"--data", &root.join("data")]);
    command.extend(rest.iter().map(OsString::from));
    let from_env = Limits::from_env()?;
    limited::run(&command, &Limits { memory: from_env.memory.or(Some(start.ram)), ..from_env })
}
