//! Builds the Mojo engine when needed, prepares models, and runs chat/say/serve commands.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::Problem;
use crate::limited::{self, LimitOpts};
use crate::models;

/// Locates the repository root from `PIXI_PROJECT_ROOT` or by walking up to `pixi.toml`.
pub fn find_root() -> PathBuf {
    if let Ok(p) = std::env::var("PIXI_PROJECT_ROOT")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for dir in cwd.ancestors() {
            if dir.join("pixi.toml").exists() {
                return dir.to_path_buf();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors() {
            if dir.join("pixi.toml").exists() {
                return dir.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

/// Builds `data/bin/llm` if missing or older than any Mojo source in `engine/` or `state.mojo`.
pub fn ensure_engine_built(root: &Path) -> Result<PathBuf, Problem> {
    let bin_dir = root.join("data/bin");
    fs::create_dir_all(&bin_dir)?;
    fs::create_dir_all(root.join("data/prepared"))?;
    let bin = bin_dir.join("llm");
    let bin_mtime = fs::metadata(&bin).and_then(|m| m.modified()).ok();
    let needs_build = match bin_mtime {
        None => true,
        Some(t) => has_newer(&root.join("engine"), t, Some("mojo")) || is_newer(&root.join("kernels/experts/state.mojo"), t),
    };
    if needs_build {
        eprintln!("compiling the engine");
        let tmp = bin_dir.join("llm.new");
        let args = vec![
            OsString::from("mojo"),
            OsString::from("build"),
            OsString::from("-I"),
            root.join("engine").into_os_string(),
            OsString::from("-I"),
            root.as_os_str().to_os_string(),
            root.join("engine/main.mojo").into_os_string(),
            OsString::from("-o"),
            tmp.clone().into_os_string(),
        ];
        let mut opts = LimitOpts::from_env();
        opts.inherit_stdin = false;
        let code = limited::run(&args, &opts)?;
        if code != 0 {
            return Err(format!("mojo build failed with status {code}").into());
        }
        fs::rename(&tmp, &bin)?;
    }
    Ok(bin)
}

/// Runs `chat`, `say`, `prepare`, or single-model `serve` through the compiled Mojo engine.
pub fn run_llm_action(root: &Path, action: &str, args: &[String]) -> Result<i32, Problem> {
    let bin = ensure_engine_built(root)?;
    if args.is_empty() {
        let mut opts = LimitOpts::from_env();
        opts.inherit_stdin = true;
        return limited::run(&[bin.into_os_string()], &opts);
    }
    let file = models::find_file(root, &args[0])?;
    let stem = file.file_stem().and_then(|s| s.to_str()).ok_or("invalid model file name")?;
    let ready = root.join("data/prepared").join(stem);
    let model_json = ready.join("model.json");

    if action == "prepare" || !model_json.exists() {
        let fp8_kv = args.get(1).is_some_and(|a| a == "--fp8-kv") || limited::env_flag("KV_FP8");
        let note = if fp8_kv { " (FP8 KV)" } else { "" };
        eprintln!("preparing {}, once{note}", file.file_name().unwrap_or_default().to_string_lossy());
        let mut opts = LimitOpts::from_env();
        opts.mem_gb = opts.mem_gb.or(Some(14));
        opts.inherit_stdin = false;
        if fp8_kv {
            opts.extra_env.push(("KV_FP8".into(), "1".into()));
        }
        let prep_args = vec![
            OsString::from("python"),
            OsString::from("-u"),
            OsString::from("-m"),
            OsString::from("models"),
            file.clone().into_os_string(),
            ready.clone().into_os_string(),
        ];
        let code = limited::run(&prep_args, &opts)?;
        if code != 0 || action == "prepare" {
            return Ok(code);
        }
    } else if let Ok(json_mtime) = fs::metadata(&model_json).and_then(|m| m.modified())
        && (has_newer(&root.join("models"), json_mtime, None) || has_newer(&root.join("kernels"), json_mtime, None))
    {
        eprintln!("(the model's definition has changed since it was prepared: pixi run prepare {})", args[0]);
    }

    let ram_gb = model_ram_gb(&model_json, &file);
    let mut opts = LimitOpts::from_env();
    opts.mem_gb = opts.mem_gb.or(Some(ram_gb + 7));
    opts.net = opts.net || action == "serve";
    opts.inherit_stdin = true;

    let mut run_args = vec![
        bin.into_os_string(),
        OsString::from(action),
        file.into_os_string(),
        OsString::from("--prepared"),
        root.join("data/prepared").into_os_string(),
    ];
    for extra in &args[1..] {
        run_args.push(OsString::from(extra));
    }
    limited::run(&run_args, &opts)
}

/// Reads the prepared model's RAM estimate in GB, falling back to the GGUF file size.
fn model_ram_gb(model_json: &Path, file: &Path) -> u64 {
    if let Ok(text) = fs::read_to_string(model_json)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(ram) = val.get("ram").and_then(|v| v.as_u64())
    {
        return ram;
    }
    fs::metadata(file).map(|m| m.len() / 1_000_000_000).unwrap_or(8)
}

/// Checks whether a single file has a modification time strictly newer than `since`.
fn is_newer(path: &Path, since: SystemTime) -> bool {
    fs::metadata(path).and_then(|m| m.modified()).is_ok_and(|t| t > since)
}

/// Recursively checks whether any file under `dir` (optionally matching `ext`) is newer than `since`.
fn has_newer(dir: &Path, since: SystemTime, ext: Option<&str>) -> bool {
    let Ok(entries) = fs::read_dir(dir) else { return false };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            if has_newer(&path, since, ext) {
                return true;
            }
        } else if meta.is_file() {
            if let Some(want) = ext
                && path.extension().and_then(|e| e.to_str()) != Some(want)
            {
                continue;
            }
            if meta.modified().is_ok_and(|t| t > since) {
                return true;
            }
        }
    }
    false
}
