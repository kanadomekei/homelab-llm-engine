//! `pixi run test`: compiles the engine's checks when something has changed, and runs them.
//!
//!   skiff-checks [MODEL [NAME...]]

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use skiff::Problem;
use skiff::limited::{self, Limits};
use skiff::prepare::{self, models, models::Model, prepared};
use skiff::template::{self, Template};

const AT_ONCE: usize = 4; // compilers

/// What a check is given, besides a prepared model and its file.
#[derive(Clone, Copy, PartialEq)]
enum Given {
    Nothing,       // it needs no model either
    Cases,         // the file of its own name in tests/cases, and no model
    Format,        // the folder format/, and no model
    Texts,         // the recorded texts of this family of models
    Template,      // the same. This check is no program but in template.rs
    Model,         // no more than that
    Answers,       // llama.cpp's answers, from tools/new_model/make_reference.py
    Long,          // the long ones of these
    LongAndTexts,  // and what to write, in data/tests
    LongAndFolder, // or an empty folder to save conversations in
    Numbers,       // what it recorded the first time
}

struct Check {
    name: &'static str,
    gpu: bool,
    given: Given,
}

impl Check {
    fn needs_model(&self) -> bool {
        !matches!(self.given, Given::Nothing | Given::Cases | Given::Format)
    }
}

const fn check(name: &'static str, gpu: bool, given: Given) -> Check {
    Check { name, gpu, given }
}

/// In the order in which they run. What each of them is for, the README says.
const CHECKS: [Check; 18] = [
    check("format", false, Given::Format),
    check("picking", false, Given::Nothing),
    check("forms", false, Given::Cases),
    check("prepared", false, Given::Cases),
    check("plan", false, Given::Nothing),
    check("places", false, Given::Nothing),
    check("packing", false, Given::Nothing),
    check("template", false, Given::Template),
    check("text", false, Given::Texts),
    check("calls", false, Given::Texts),
    check("kernels", true, Given::Nothing),
    check("numbers", true, Given::Numbers),
    check("answers", true, Given::Answers),
    check("reuse", true, Given::Long),
    check("saved", true, Given::LongAndFolder),
    check("drafts", true, Given::LongAndTexts),
    check("walk", true, Given::LongAndFolder),
    check("room", true, Given::Model),
];
/// What a model writes to show whether guessing its next words saves time.
const TO_WRITE: [&str; 3] = [
    "Repeat this program, and add a triangle to it. Only the program:\ndef area(shape):\n    if shape.kind == 'circle':\n        return 3.14 * shape.radius ** 2\n    if shape.kind == 'square':\n        return shape.side ** 2\n    raise ValueError(shape.kind)\n",
    "日本の四季について、300字くらいで説明してください。",
    "Invent a short story about a lighthouse.",
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = run(&prepare::find_root(), &args).unwrap_or_else(|problem| {
        eprintln!("{problem}");
        1
    });
    std::process::exit(code);
}

/// Without a model, all that needs no GPU, with every prepared model.
fn run(root: &Path, args: &[String]) -> Result<i32, Problem> {
    let (chosen, with): (Vec<&Check>, Vec<Model>) = match args {
        [] => (CHECKS.iter().filter(|c| !c.gpu).collect(), models::ready(root)?),
        [model] => (CHECKS.iter().collect(), vec![models::find_file(root, model)?]),
        [model, names @ ..] => {
            let one = |name: &String| CHECKS.iter().find(|c| c.name == name).ok_or_else(|| unknown(name));
            (names.iter().map(one).collect::<Result<_, _>>()?, vec![models::find_file(root, model)?])
        }
    };
    let (programs, mut failed) = compile(root, &chosen)?;
    let mut unseen = vec![];
    if args.is_empty() {
        for name in prepared::names(root).into_iter().filter(|name| with.iter().all(|m| m.name != *name)) {
            if prepared::ready(root, &name).is_none() {
                println!("{name} was prepared for another version of this engine: pixi run prepare {name}");
                failed.push(name);
            } else {
                unseen.push(name);
            }
        }
    }
    // one that cannot be compiled is said at the end, and keeps none of the others from running
    for check in chosen.into_iter().filter(|c| c.given == Given::Template || programs.contains_key(c.name)) {
        let models: Vec<_> = if check.needs_model() { with.iter().map(Some).collect() } else { vec![None] };
        for model in models {
            let name = check.name.to_string() + &model.map(|m| format!(" with {}", m.name)).unwrap_or_default();
            println!("== {name}");
            if run_one(root, check, programs.get(check.name), model)? != 0 {
                failed.push(name);
            }
        }
    }
    if !unseen.is_empty() {
        println!("NOT CHECKED, as their files are in none of your folders (pixi run models FOLDER...): {}", unseen.join(", "));
    }
    if failed.is_empty() {
        println!("all is right");
        return Ok(0);
    }
    println!("FAILED: {}", failed.join(", "));
    Ok(1)
}

fn unknown(name: &str) -> String {
    let all: Vec<_> = CHECKS.iter().map(|c| c.name).collect();
    format!("there is no check \"{name}\"; there are: {}", all.join(", "))
}

/// The checks as programs in data/tests, and what is to say of those that could not be compiled. Those whose files have not changed since the
/// last time are there already.
fn compile(root: &Path, checks: &[&Check]) -> Result<(HashMap<&'static str, PathBuf>, Vec<String>), Problem> {
    let out = root.join("data/tests");
    fs::create_dir_all(&out)?;
    let shared: Vec<_> = ["engine", "kernels", "shared"].iter().flat_map(|folder| prepared::mojo_files(&root.join(folder))).collect();
    let (mut programs, mut failed, mut todo) = (HashMap::new(), vec![], vec![]);
    for check in checks.iter().filter(|c| c.given != Given::Template) {
        let from = root.join(format!("tests/engine/test_{}.mojo", check.name));
        let program = out.join(format!("test_{}", check.name));
        let mut files = shared.clone();
        files.extend(["follow", "chance"].map(|name| root.join(format!("tests/engine/{name}.mojo"))));
        files.push(from.clone());
        let number = prepared::number_of_files(root, &files)?;
        let stamp = program.with_extension("sources");
        if !(program.exists() && fs::read_to_string(&stamp).is_ok_and(|s| s == number)) {
            todo.push((check.name, from, program.clone(), stamp, number));
        }
        programs.insert(check.name, program);
    }
    for some in todo.chunks(AT_ONCE) {
        let mut running = vec![];
        for (name, from, program, stamp, number) in some {
            eprintln!("compiling {}", from.strip_prefix(root)?.display());
            let _ = fs::remove_file(stamp);
            // each in a process of its own, as one process can limit one program at a time
            let mut command = Command::new(std::env::current_exe()?.with_file_name("skiff"));
            command.args(["limit", "mojo", "build", "-I"]).arg(root.join("engine")).arg("-I").arg(root).arg(from).arg("-o").arg(program);
            running.push((command.env("MEM", "6").stdin(Stdio::null()).spawn()?, name, stamp, number));
        }
        for (mut child, name, stamp, number) in running {
            if child.wait()?.success() {
                fs::write(stamp, number)?;
            } else {
                programs.remove(name);
                failed.push(format!("{name} (could not be compiled)"));
            }
        }
    }
    Ok((programs, failed))
}

fn run_one(root: &Path, check: &Check, program: Option<&PathBuf>, model: Option<&Model>) -> Result<i32, Problem> {
    if let Some(model) = model {
        let ready = prepared::ready(root, &model.name).ok_or("the model is not prepared: pixi run prepare MODEL")?;
        // else this would check what the files were, not what they are. Without the GPU only what makes tokens matters
        if ready.old(root).iter().any(|part| check.gpu || *part == "text") {
            println!("our files have changed since the model was prepared: pixi run prepare {}", model.name);
            return Ok(1);
        }
    }
    let mut folder = None;
    let mut ram = 8;
    let cases = root.join("tests/cases");
    let texts = |model: &Model| texts_of(&cases, &model.name).ok_or("there are no cases for this model: pixi run cases");
    let Some(program) = program else {
        let model = model.ok_or("this check needs a model")?;
        return Ok(i32::from(template::check(root, &model.name, &texts(model)?)? > 0));
    };
    let mut command = vec![OsString::from(program)];
    if check.given == Given::Cases {
        command.push(cases.join(format!("{}.json", check.name)).into());
    }
    if check.given == Given::Format {
        command.push(root.join("format").into());
    }
    if let Some(model) = model {
        ram = prepared::ready(root, &model.name).ok_or("the model is not prepared: pixi run prepare MODEL")?.engine_ram() + 2;
        command.push(prepared::folder(root, &model.name).into());
        let recorded = root.join("data/cases").join(&model.name);
        fs::create_dir_all(&recorded)?;
        let file: OsString = model.file.clone().into();
        match check.given {
            Given::Texts => command.extend([texts(model)?.into(), root.join("format").into()]),
            Given::Answers => command.extend([file, recorded.join("answers.json").into(), recorded.join("answers_long.json").into()]),
            Given::Long | Given::LongAndFolder => command.extend([file, recorded.join("answers_long.json").into()]),
            Given::LongAndTexts => {
                let template = Template::read(root, &model.name)?;
                let ask = |text: &&str| template.text(&[json!({"role": "user", "content": text})], &Value::Null, "none");
                let prompts = root.join("data/tests/prompts.json");
                fs::write(&prompts, Value::from(TO_WRITE.iter().map(ask).collect::<Result<Vec<_>, _>>()?).to_string())?;
                command.extend([file, recorded.join("answers_long.json").into(), prompts.into()]);
            }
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
    let from_env = Limits::from_env()?;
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
        let mut ours: Vec<_> = CHECKS.iter().filter(|c| c.given != Given::Template).map(|c| format!("test_{}.mojo", c.name)).collect();
        ours.sort();
        assert_eq!(there, ours);
    }

    #[test]
    fn no_folder_of_the_engine_uses_one_above_it() {
        let may_use = |folder: &str| match folder {
            "base" => vec!["base"],
            "plan" => vec!["base", "plan"],
            "memory" => vec!["base", "plan", "memory"],
            "device" => vec!["base", "device"],
            "runtime" => vec!["base", "plan", "device", "memory", "runtime"],
            "text" => vec!["base", "text"],
            _ => vec!["base", "plan", "device", "memory", "runtime", "text", "front"],
        };
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine");
        for file in prepared::mojo_files(&engine) {
            let place = file.strip_prefix(&engine).unwrap();
            let folder = place.iter().next().unwrap().to_str().unwrap();
            for line in fs::read_to_string(&file).unwrap().lines() {
                let used = line.strip_prefix("from ").and_then(|rest| rest.split(['.', ' ']).next()).unwrap_or("base");
                if !used.is_empty() && engine.join(used).is_dir() {
                    assert!(may_use(folder).contains(&used), "{} uses {used}", place.display());
                }
                assert!(folder != "plan" || used != "max", "{} decides, and must not know MAX", place.display());
            }
        }
    }

    #[test]
    fn only_one_folder_of_the_kernels_is_for_one_maker() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for file in ["kernels", "shared"].iter().flat_map(|folder| prepared::mojo_files(&root.join(folder))) {
            let place = file.strip_prefix(&root).unwrap().to_str().unwrap().to_string();
            let text = fs::read_to_string(&file).unwrap();
            let uses = |what: &str| text.lines().any(|line| !line.trim_start().starts_with('#') && line.contains(what));
            if !place.starts_with("kernels/device/nvidia/") {
                assert!(!uses("inlined_assembly") && !uses("compute.mma"), "{place} has instructions of one maker's GPUs");
                assert!(place == "kernels/device/__init__.mojo" || !uses("nvidia."), "{place} uses kernels/device/nvidia/ itself");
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
