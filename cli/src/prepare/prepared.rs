//! What has been made from our own files and is still up to date: the compiled engine, and prepared models.
//!
//! Both remember a number for the files they were made from. Times of files would not do: git gives a file a new one without changing it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::Problem;

pub const VERSION: u64 = 7; // of prepared models: format/shared.json

/// `ready.json`, which models/ writes last: without it a folder is not complete.
pub struct Ready {
    version: u64,
    ram: u64,                                            // GB of experts
    pub fp8_kv: bool,                                    // whether conversations are kept in 8 bits
    sources: BTreeMap<String, BTreeMap<String, String>>, // the files of ours that its parts were made with
    tools: String,                                       // and Mojo and MAX
}

pub fn folder(root: &Path, model: &str) -> PathBuf {
    root.join("data/prepared").join(model)
}

/// A prepared model that this engine can run: with other versions of Mojo and MAX it must be prepared again.
pub fn ready(root: &Path, model: &str) -> Option<Ready> {
    any(root, model).filter(|r| r.version == VERSION && r.tools == tools(root))
}

/// The names of all, also of those that this engine cannot run.
pub fn names(root: &Path) -> Vec<String> {
    let all = fs::read_dir(root.join("data/prepared")).into_iter().flatten().flatten();
    let mut out: Vec<_> = all.filter(|f| f.path().join("ready.json").exists()).filter_map(|f| f.file_name().into_string().ok()).collect();
    out.sort();
    out
}

/// Also one from another version.
pub fn any(root: &Path, model: &str) -> Option<Ready> {
    let about: Value = serde_json::from_slice(&fs::read(folder(root, model).join("ready.json")).ok()?).ok()?;
    Some(Ready {
        version: about["version"].as_u64()?,
        ram: about["ram"].as_u64()?,
        fp8_kv: about["fp8_kv"].as_bool()?,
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

/// A program without empty lines and those that only say something to people. As in models/shared/sources.py.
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
        for folder in ["kernels", "models", "data/prepared/m"] {
            fs::create_dir_all(root.join(folder)).unwrap();
        }
        fs::write(root.join("kernels/a.mojo"), "a").unwrap();
        fs::write(root.join("models/b.py"), "b").unwrap();
        let sources = serde_json::json!({"model": {"kernels/a.mojo": number_of(b"a\n")}, "text": {"models/b.py": number_of(b"b\n")}});
        let about = serde_json::json!({"version": VERSION, "ram": 1, "fp8_kv": false, "sources": sources, "tools": ""});
        fs::write(root.join("data/prepared/m/ready.json"), about.to_string()).unwrap();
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
    fn all_languages_mean_the_same() {
        let agreed: Value = serde_json::from_str(include_str!("../../../format/shared.json")).unwrap();
        assert_eq!(agreed["prepared"], VERSION);
        let ours: Vec<_> = crate::ENGINE_SETTINGS.iter().map(|name| name.trim_start_matches("--")).collect();
        let all = agreed["engine_settings"].as_array().unwrap();
        assert!(all[1..].iter().eq(ours.iter()), "{all:?}"); // "data" is not for people
        for (text, number) in agreed["numbers_of"].as_object().unwrap() {
            assert_eq!(*number, number_of(text.as_bytes()));
        }
        let text = |name: &str| agreed["code"][name].as_str().unwrap().as_bytes().to_vec();
        assert_eq!(what_matters(&text("text")), text("matters"));
    }
}
