//! Which models there are: the GGUF files in the user's folder that have been prepared.

use std::fs;
use std::path::{Path, PathBuf};

use crate::Problem;

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub file: PathBuf,
}

/// All that can start at once, by name. `pixi run models FOLDER` has noted where the files are.
pub fn ready(root: &Path) -> Result<Vec<Model>, Problem> {
    let folder = fs::read_to_string(root.join("data/model_folder")).map_err(|_| "Say once where your GGUF files are:  pixi run models FOLDER")?;
    let folder = PathBuf::from(folder.trim_end_matches('\n'));
    let mut files = files_in(&folder);
    let inner: Vec<_> = files.iter().filter(|f| f.is_dir()).flat_map(|f| files_in(f)).collect();
    files.extend(inner);
    let mut out: Vec<Model> = files
        .into_iter()
        .filter(|f| f.extension().is_some_and(|e| e == "gguf") && f.symlink_metadata().is_ok_and(|m| m.is_file()))
        .filter_map(|file| Some(Model { name: file.file_stem()?.to_str()?.to_string(), file }))
        .filter(|m| root.join("data/prepared").join(&m.name).join("model.json").exists())
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn files_in(folder: &Path) -> Vec<PathBuf> {
    fs::read_dir(folder).map(|all| all.flatten().map(|f| f.path()).collect()).unwrap_or_default()
}

/// The model with this name, or the only one whose name has this in it.
pub fn find<'a>(models: &'a [Model], name: &str) -> Option<&'a Model> {
    if let Some(m) = models.iter().find(|m| m.name == name) {
        return Some(m);
    }
    let name = name.to_lowercase();
    let mut like = models.iter().filter(|m| !name.is_empty() && m.name.to_lowercase().contains(&name));
    like.next().filter(|_| like.next().is_none())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_of_a_name_is_enough_if_only_one_has_it() {
        let all = ["gpt-oss-20b", "Qwen3.6-35B", "Qwen3.6-35B-long"].map(|n| Model { name: n.into(), file: n.into() });
        assert_eq!(find(&all, "GPT-oss"), Some(&all[0]));
        assert_eq!(find(&all, "qwen"), None);
        assert_eq!(find(&all, "Qwen3.6-35B"), Some(&all[1]));
        assert_eq!(find(&all, ""), None);
        assert_eq!(find(&all, "llama"), None);
    }
}
