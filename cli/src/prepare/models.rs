//! Which models there are: GGUF files in the user's folders, and which of them have been prepared.

use std::fs;
use std::path::{Path, PathBuf};

use super::gguf;
use super::prepared::{self, State};
use crate::Problem;

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub file: PathBuf,
}

impl Model {
    /// Whether its name has this in it.
    pub fn is_like(&self, name: &str) -> bool {
        !name.is_empty() && self.name.to_lowercase().contains(&name.to_lowercase())
    }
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

/// All GGUF files in the user's folders and the folders in these, without the later parts of split ones. Of two with one name, the one in
/// the folder that was named first: a prepared model is known by its name.
pub fn all_gguf(root: &Path) -> Result<Vec<Model>, Problem> {
    let folders = fs::read_to_string(root.join("data/model_folder")).map_err(|_| "Say once where your GGUF files are:  pixi run models FOLDER...")?;
    let mut files: Vec<_> = folders.lines().filter(|line| !line.is_empty()).flat_map(|folder| files_in(Path::new(folder))).collect();
    let inner: Vec<_> = files.iter().filter(|f| f.is_dir()).flat_map(|f| files_in(f)).collect();
    files.extend(inner);
    let mut out: Vec<Model> = files
        .into_iter()
        .filter(|f| f.extension().is_some_and(|e| e == "gguf") && f.symlink_metadata().is_ok_and(|m| m.is_file()))
        .filter(|f| !f.file_name().and_then(|n| n.to_str()).is_some_and(is_extra_split_part))
        .filter_map(|file| Some(Model { name: file.file_stem()?.to_str()?.to_string(), file }))
        .collect();
    let place = |m: &Model| folders.lines().position(|folder| m.file.starts_with(folder));
    out.sort_by(|a, b| (&a.name, place(a), &a.file).cmp(&(&b.name, place(b), &b.file)));
    out.dedup_by(|a, b| a.name == b.name);
    Ok(out)
}

/// Whether this model can be used, and if not, why.
fn state(root: &Path, m: &Model) -> State {
    match prepared::state(root, &m.name) {
        State::Ready(ready) if !ready.is_from(&m.file) => State::OfAnotherFile,
        state => state,
    }
}

/// All models that can start at once, sorted by name.
pub fn ready(root: &Path) -> Result<Vec<Model>, Problem> {
    Ok(all_gguf(root)?.into_iter().filter(|m| matches!(state(root, m), State::Ready(_))).collect())
}

/// Why a model cannot start at once, and what to do about it. None if it can.
pub fn problem(root: &Path, m: &Model) -> Option<String> {
    let state = state(root, m);
    if let State::Ready(_) = state {
        return None;
    }
    if let Some(problem) = gguf::problem(&m.file) {
        return Some(format!("{} cannot be used: {problem}", m.name));
    }
    Some(format!("{} cannot start, as {}: pixi run prepare {}", m.name, state.problem(), m.name))
}

/// Those that have been prepared, even if they cannot start any more, such as after a new version of MAX.
pub fn prepared_before(root: &Path, all: &[Model]) -> Vec<Model> {
    all.iter().filter(|m| !matches!(prepared::state(root, &m.name), State::Never)).cloned().collect()
}

/// What is wrong with those of them that cannot start.
pub fn not_any_more(root: &Path) -> Result<Vec<String>, Problem> {
    Ok(prepared_before(root, &all_gguf(root)?).iter().filter_map(|m| problem(root, m)).collect())
}

/// The model with this name, or the only one whose name has this in it.
pub fn find<'a>(models: &'a [Model], name: &str) -> Option<&'a Model> {
    if let Some(m) = models.iter().find(|m| m.name == name) {
        return Some(m);
    }
    let mut like = models.iter().filter(|m| m.is_like(name));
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

/// Records the folders if there are any, then prints prepared and unprepared GGUF models.
pub fn list_models(root: &Path, folders: &[String]) -> Result<(), Problem> {
    if !folders.is_empty() {
        let mut lines = String::new();
        for folder in folders {
            if !Path::new(folder).is_dir() {
                return Err(format!("there is no folder {folder}").into());
            }
            lines += &format!("{}\n", fs::canonicalize(folder)?.display());
        }
        fs::create_dir_all(root.join("data"))?;
        fs::write(root.join("data/model_folder"), lines)?;
    }
    let all = all_gguf(root)?;
    let (ready, others): (Vec<_>, Vec<_>) = all.iter().partition(|m| matches!(state(root, m), State::Ready(_)));
    for m in ready {
        println!("ready  {}", m.name);
    }
    let (usable, unusable): (Vec<_>, Vec<_>) = others.into_iter().map(|m| (m, gguf::problem(&m.file))).partition(|(_, problem)| problem.is_none());
    for (m, _) in usable {
        match state(root, m) {
            State::Never => println!("new    {}", m.name),
            state => println!("again  {}: {}", m.name, state.problem()),
        }
    }
    for (m, problem) in unusable {
        println!("-      {}: {}", m.name, problem.unwrap_or_default());
    }
    println!("(\"ready\": prepared, starts at once. \"new\": will be prepared the first time, which takes a minute or two.");
    println!("\"again\": will be prepared once more the next time. \"-\": cannot be used.)");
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
    fn models_can_be_in_several_folders() {
        let root = std::env::temp_dir().join(format!("llm-models-{}", std::process::id()));
        let [one, two] = ["one", "two"].map(|name| root.join(name));
        fs::create_dir_all(one.join("inner")).unwrap();
        fs::create_dir_all(&two).unwrap();
        for file in [one.join("inner/b.gguf"), two.join("b.gguf"), two.join("a.gguf")] {
            fs::write(file, "").unwrap();
        }
        list_models(&root, &[&one, &two].map(|f| f.display().to_string())).unwrap();
        let all = all_gguf(&root).unwrap();
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(all.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert!(all[1].file.ends_with("one/inner/b.gguf"));
    }

    #[test]
    fn extra_split_parts_are_ignored() {
        assert!(!is_extra_split_part("Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"));
        assert!(is_extra_split_part("Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf"));
        assert!(is_extra_split_part("Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf"));
        assert!(!is_extra_split_part("gemma-4-26B.gguf"));
    }
}
