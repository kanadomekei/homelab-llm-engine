//! Which models there are: GGUF files in the user's folder, and which of them have been prepared.

use std::fs;
use std::path::{Path, PathBuf};

use crate::Problem;
use crate::prepared;

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub file: PathBuf,
}

/// Returns whether a GGUF filename is a secondary split shard (`-00002-of-NNNNN.gguf` or higher).
pub fn is_extra_split_part(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".gguf") else { return false };
    let Some((before_of, total)) = stem.rsplit_once("-of-") else { return false };
    if total.len() != 5 || !total.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let Some((_, part)) = before_of.rsplit_once('-') else { return false };
    if part.len() != 5 || !part.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    part != "00001"
}

/// Returns all GGUF files in the configured model folder (up to depth 2), excluding secondary split parts.
pub fn all_gguf(root: &Path) -> Result<Vec<Model>, Problem> {
    let folder = fs::read_to_string(root.join("data/model_folder")).map_err(|_| "Say once where your GGUF files are:  pixi run models FOLDER")?;
    let folder = PathBuf::from(folder.trim_end_matches('\n'));
    let mut files = files_in(&folder);
    let inner: Vec<_> = files.iter().filter(|f| f.is_dir()).flat_map(|f| files_in(f)).collect();
    files.extend(inner);
    let mut out: Vec<Model> = files
        .into_iter()
        .filter(|f| f.extension().is_some_and(|e| e == "gguf") && f.symlink_metadata().is_ok_and(|m| m.is_file()))
        .filter(|f| !f.file_name().and_then(|n| n.to_str()).is_some_and(is_extra_split_part))
        .filter_map(|file| Some(Model { name: file.file_stem()?.to_str()?.to_string(), file }))
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// All models that can start at once, sorted by name.
pub fn ready(root: &Path) -> Result<Vec<Model>, Problem> {
    Ok(all_gguf(root)?.into_iter().filter(|m| prepared::ready(root, &m.name).is_some()).collect())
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

/// A GGUF file by its path, or by its name as `find` does: first among the prepared models, then among all.
pub fn find_file(root: &Path, query: &str) -> Result<Model, Problem> {
    let direct = Path::new(query);
    if direct.is_file() {
        let file = fs::canonicalize(direct)?;
        let name = file.file_stem().and_then(|s| s.to_str()).ok_or("the file's name cannot be read")?.to_string();
        return Ok(Model { name, file });
    }
    let all = all_gguf(root)?;
    let query = query.strip_suffix(".gguf").unwrap_or(query);
    if let Some(m) = find(&ready(root)?, query).or_else(|| find(&all, query)) {
        return Ok(m.clone());
    }
    let needle = query.to_lowercase();
    let like: Vec<_> = all.iter().filter(|m| m.name.to_lowercase().contains(&needle)).collect();
    let names: String = like.iter().map(|m| format!("\n  {}", m.name)).collect();
    Err(format!("{} models have \"{query}\" in their names:{names}", like.len()).into())
}

/// Records the model folder if provided, then prints prepared and unprepared GGUF models.
pub fn list_models(root: &Path, folder: Option<&str>) -> Result<(), Problem> {
    if let Some(dir) = folder {
        let p = Path::new(dir);
        if !p.is_dir() {
            return Err(format!("there is no folder {dir}").into());
        }
        fs::create_dir_all(root.join("data"))?;
        let real = fs::canonicalize(p)?;
        fs::write(root.join("data/model_folder"), format!("{}\n", real.display()))?;
    }
    let all = all_gguf(root)?;
    let (ready, others): (Vec<_>, Vec<_>) = all.iter().partition(|m| prepared::ready(root, &m.name).is_some());
    for (word, models) in [("ready", ready), ("", others)] {
        for m in models {
            println!("{word:5}  {}", m.name);
        }
    }
    println!(
        "(\"ready\": prepared, starts at once. Of the others only gpt-oss, Gemma 4 26B-A4B, Qwen3.6-35B-A3B, Qwen4-35B-A3B and LFM2.5-24B-A2B can be prepared, in the forms that models/ names.)"
    );
    Ok(())
}

fn files_in(folder: &Path) -> Vec<PathBuf> {
    fs::read_dir(folder).map(|all| all.flatten().map(|f| f.path()).collect()).unwrap_or_default()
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

    #[test]
    fn extra_split_parts_are_ignored() {
        assert!(!is_extra_split_part("Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"));
        assert!(is_extra_split_part("Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf"));
        assert!(is_extra_split_part("Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf"));
        assert!(!is_extra_split_part("gemma-4-26B.gguf"));
    }
}
