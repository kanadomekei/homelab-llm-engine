//! `pixi run test`: compiles the engine's checks when something has changed, and runs them.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::Problem;
use crate::limited::{self, Limits};
use crate::models::{self, Model};
use crate::prepared;

const AT_ONCE: usize = 4; // compilers

/// What a check is given, besides a prepared model and its file.
#[derive(Clone, Copy, PartialEq)]
enum Given {
    Nothing,       // it needs no model either
    Forms,         // tests/cases/forms.json, and no model
    Texts,         // the recorded texts of this family of models
    Model,         // no more than that
    Answers,       // llama.cpp's answers, from tools/make_reference.py
    Long,          // the long ones of these
    LongAndFolder, // and an empty folder to save conversations in
    Numbers,       // what it recorded the first time
}

struct Check {
    name: &'static str,
    gpu: bool,
    given: Given,
}

impl Check {
    fn needs_model(&self) -> bool {
        !matches!(self.given, Given::Nothing | Given::Forms)
    }
}

const fn check(name: &'static str, gpu: bool, given: Given) -> Check {
    Check { name, gpu, given }
}

/// In the order in which they run. What each of them is for, the README says.
const CHECKS: [Check; 12] = [
    check("picking", false, Given::Nothing),
    check("forms", false, Given::Forms),
    check("places", false, Given::Nothing),
    check("text", false, Given::Texts),
    check("kernels", true, Given::Nothing),
    check("numbers", true, Given::Numbers),
    check("answers", true, Given::Answers),
    check("reuse", true, Given::Long),
    check("saved", true, Given::LongAndFolder),
    check("drafts", true, Given::Long),
    check("walk", true, Given::LongAndFolder),
    check("room", true, Given::Model),
];
const WORKING: Check = check("working", true, Given::Model); // no check but a measurement: only when named

/// `test [MODEL [NAME...]]`: without a model, all that needs no GPU, with every prepared model.
pub fn run(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let (chosen, with): (Vec<&Check>, Vec<Model>) = match args {
        [] => (CHECKS.iter().filter(|c| !c.gpu).collect(), models::ready(root)?),
        [model] => (CHECKS.iter().collect(), vec![models::find_file(root, model)?]),
        [model, names @ ..] => {
            let one = |name: &String| CHECKS.iter().chain([&WORKING]).find(|c| c.name == name).ok_or_else(|| unknown(name));
            (names.iter().map(one).collect::<Result<_, _>>()?, vec![models::find_file(root, model)?])
        }
    };
    let programs = compile(root, &chosen)?;
    let mut failed = vec![];
    for check in chosen {
        let models: Vec<_> = if check.needs_model() { with.iter().map(Some).collect() } else { vec![None] };
        for model in models {
            let name = check.name.to_string() + &model.map(|m| format!(" with {}", m.name)).unwrap_or_default();
            println!("== {name}");
            if run_one(root, check, &programs[check.name], model)? != 0 {
                failed.push(name);
            }
        }
    }
    if failed.is_empty() {
        println!("all is right");
        return Ok(0);
    }
    println!("FAILED: {}", failed.join(", "));
    Ok(1)
}

fn unknown(name: &str) -> String {
    let all: Vec<_> = CHECKS.iter().chain([&WORKING]).map(|c| c.name).collect();
    format!("there is no check \"{name}\"; there are: {}", all.join(", "))
}

/// The checks as programs in data/tests. Those whose files have not changed since the last time are there already.
fn compile(root: &Path, checks: &[&Check]) -> Result<HashMap<&'static str, PathBuf>, Problem> {
    let out = root.join("data/tests");
    fs::create_dir_all(&out)?;
    let shared: Vec<_> = ["engine", "kernels"].iter().flat_map(|folder| prepared::mojo_files(&root.join(folder))).collect();
    let mut programs = HashMap::new();
    let mut todo = vec![];
    for check in checks {
        let from =
            if check.name == WORKING.name { root.join("tools/working.mojo") } else { root.join(format!("tests/engine/test_{}.mojo", check.name)) };
        let program = out.join(format!("test_{}", check.name));
        let mut files = shared.clone();
        files.extend([root.join("tests/engine/follow.mojo"), from.clone()]);
        let number = prepared::number_of_files(root, &files)?;
        let stamp = program.with_extension("sources");
        if !(program.exists() && fs::read_to_string(&stamp).is_ok_and(|s| s == number)) {
            todo.push((from, program.clone(), stamp, number));
        }
        programs.insert(check.name, program);
    }
    for some in todo.chunks(AT_ONCE) {
        let mut running = vec![];
        for (from, program, stamp, number) in some {
            eprintln!("compiling {}", from.strip_prefix(root)?.display());
            let _ = fs::remove_file(stamp);
            // each in a process of its own, as one process can limit one program at a time
            let mut command = Command::new(std::env::current_exe()?);
            command.args(["limit", "mojo", "build", "-I"]).arg(root.join("engine")).arg("-I").arg(root).arg(from).arg("-o").arg(program);
            running.push((command.env("MEM", "6").stdin(Stdio::null()).spawn()?, stamp, number));
        }
        let mut bad = false;
        for (mut child, stamp, number) in running {
            if child.wait()?.success() {
                fs::write(stamp, number)?;
            } else {
                bad = true;
            }
        }
        if bad {
            return Err("a check could not be compiled".into());
        }
    }
    Ok(programs)
}

fn run_one(root: &Path, check: &Check, program: &Path, model: Option<&Model>) -> Result<i32, Problem> {
    let mut command = vec![program.into()];
    let mut folder = None;
    let mut ram = 8;
    let cases = root.join("tests/cases");
    if check.given == Given::Forms {
        command.push(cases.join("forms.json").into());
    }
    if let Some(model) = model {
        ram = prepared::ready(root, &model.name).ok_or("the model is not prepared: pixi run prepare MODEL")?.engine_ram() + 2;
        command.push(prepared::folder(root, &model.name).into());
        let recorded = root.join("data/cases").join(&model.name);
        fs::create_dir_all(&recorded)?;
        let file: OsString = model.file.clone().into();
        match check.given {
            Given::Texts => command.push(texts_of(&cases, &model.name).ok_or("there are no cases for this model: pixi run cases")?.into()),
            Given::Answers => command.extend([file, recorded.join("answers.json").into(), recorded.join("answers_long.json").into()]),
            Given::Long | Given::LongAndFolder => command.extend([file, recorded.join("answers_long.json").into()]),
            Given::Numbers => command.extend([file, recorded.join("numbers").into()]),
            _ => command.push(file),
        }
        if check.given == Given::LongAndFolder {
            let new = root.join(format!("data/tests/saved.{}", std::process::id()));
            fs::create_dir(&new)?;
            command.push(new.clone().into());
            folder = Some(new);
        }
    }
    let from_env = Limits::from_env();
    let code = limited::run(&command, &Limits { memory: from_env.memory.or(Some(ram)), watch: true, stdin: false, ..from_env });
    if let Some(folder) = folder {
        fs::remove_dir_all(folder)?;
    }
    if let (Given::Numbers, Some(model), Ok(0)) = (check.given, model, &code) {
        let new = root.join("data/cases").join(&model.name).join("numbers.logits.new"); // the first time
        if new.exists() {
            fs::rename(&new, new.with_extension(""))?;
        }
    }
    code
}

/// The same texts for every form of a model: the file's name may begin with the cases' name.
fn texts_of(cases: &Path, model: &str) -> Option<PathBuf> {
    let all = fs::read_dir(cases).ok()?.flatten().map(|entry| entry.path());
    all.filter(|p| p.extension().is_some_and(|e| e == "json") && p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| model.starts_with(s)))
        .max_by_key(|p| p.as_os_str().len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_check_has_a_file_and_every_file_a_check() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut there: Vec<_> = fs::read_dir(root.join("tests/engine")).unwrap().flatten().filter_map(|f| f.file_name().into_string().ok()).collect();
        there.retain(|name| name.starts_with("test_"));
        there.sort();
        let mut ours: Vec<_> = CHECKS.iter().map(|c| format!("test_{}.mojo", c.name)).collect();
        ours.sort();
        assert_eq!(there, ours);
        assert!(root.join("tools/working.mojo").exists());
    }

    #[test]
    fn no_folder_of_the_engine_uses_one_above_it() {
        let may_use = |folder: &str| match folder {
            "base" => vec!["base"],
            "memory" => vec!["base", "memory"],
            "runtime" => vec!["base", "memory", "runtime"],
            "text" => vec!["base", "text"],
            _ => vec!["base", "memory", "runtime", "text", "front"],
        };
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine");
        for file in prepared::mojo_files(&engine) {
            let place = file.strip_prefix(&engine).unwrap();
            let folder = place.iter().next().unwrap().to_str().unwrap();
            for line in fs::read_to_string(&file).unwrap().lines() {
                let used = line.strip_prefix("from ").and_then(|rest| rest.split(['.', ' ']).next()).unwrap_or("base");
                if engine.join(used).is_dir() {
                    assert!(may_use(folder).contains(&used), "{} uses {used}", place.display());
                }
            }
        }
    }

    #[test]
    fn a_model_has_the_cases_of_its_family() {
        let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/cases");
        assert!(texts_of(&cases, "LFM2.5-24B-A2B-trial-Q4_K").unwrap().ends_with("LFM2.5-24B-A2B.json"));
        assert!(texts_of(&cases, "unknown").is_none());
    }
}
