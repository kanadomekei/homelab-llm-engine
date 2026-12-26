//! What has been made from our own files and is still up to date: the compiled engine, and prepared models.
//!
//! Both remember a number for the files they were made from. Times of files would not do: git gives a file a new one without changing it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::Problem;

pub const VERSION: u64 = 4; // of prepared models; the same as in models/__main__.py and engine/runtime/model.mojo

/// `ready.json`, which models/ writes last: without it a folder is not complete.
pub struct Ready {
    version: u64,
    ram: u64,                          // GB of experts
    pub fp8_kv: bool,                  // whether conversations are kept in 8 bits
    sources: BTreeMap<String, String>, // the files of ours that it was made with
    tools: String,                     // and Mojo and MAX
}

pub fn folder(root: &Path, model: &str) -> PathBuf {
    root.join("data/prepared").join(model)
}

/// A prepared model that this engine can run: with other versions of Mojo and MAX it must be prepared again.
pub fn ready(root: &Path, model: &str) -> Option<Ready> {
    any(root, model).filter(|r| r.version == VERSION && r.tools == tools(root))
}

/// Also one from another version.
pub fn any(root: &Path, model: &str) -> Option<Ready> {
    let about: Value = serde_json::from_slice(&fs::read(folder(root, model).join("ready.json")).ok()?).ok()?;
    Some(Ready {
        version: about["version"].as_u64()?,
        ram: about["ram"].as_u64()?,
        fp8_kv: about["fp8_kv"].as_bool()?,
        tools: about["tools"].as_str().unwrap_or("").into(),
        sources: about["sources"].as_object()?.iter().filter_map(|(path, n)| Some((path.clone(), n.as_str()?.to_string()))).collect(),
    })
}

impl Ready {
    /// GB of RAM that the engine may take with this model: its experts, conversations, and what MAX needs.
    pub fn engine_ram(&self) -> u64 {
        self.ram + 7
    }

    /// Whether our files have changed since.
    pub fn is_old(&self, root: &Path) -> bool {
        self.sources.iter().any(|(path, number)| fs::read(root.join(path)).map(|bytes| number_of(&bytes)).ok().as_ref() != Some(number))
    }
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
    fn all_languages_mean_the_same() {
        let version = format!("VERSION = {VERSION}");
        assert!(include_str!("../../models/__main__.py").contains(&format!("\n{version}")));
        assert!(include_str!("../../engine/runtime/model.mojo").contains(&format!("\ncomptime {version}")));
        let main = include_str!("../../engine/main.mojo");
        for name in crate::ENGINE_SETTINGS {
            assert!(main.contains(&format!("\"{}\"", name.trim_start_matches("--"))), "{name}");
        }
        assert_eq!(number_of(b"abc"), "e71fa2190541574b"); // as in models/shared/sources.py
    }
}
