//! `pixi run test`: compiles the engine's checks when something has changed, and runs them.
//!
//!   skiff-checks [MODEL [NAME...]]

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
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

    /// The folders that its program is made of, besides its own: no program has the engine and the kernels in it.
    fn folders(&self) -> [&'static str; 2] {
        [if self.name == "kernels" { "kernels" } else { "engine" }, "shared"]
    }

    /// Its file, and a number for all that its program is made of.
    fn sources(&self, root: &Path) -> Result<(PathBuf, String), Problem> {
        let own = ["follow", "chance", &format!("test_{}", self.name)].map(|name| root.join(format!("tests/engine/{name}.mojo")));
        let mut files: Vec<_> = self.folders().iter().flat_map(|folder| prepared::mojo_files(&root.join(folder))).collect();
        files.extend_from_slice(&own);
        let [.., from] = own;
        Ok((from, prepared::number_of_files(root, &files)?))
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
    let files = commit(root); // now, as somebody may change them while the checks run
    let first = with.first().is_some_and(|model| !numbers_of(root, model).exists());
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
    for check in chosen.iter().filter(|c| c.given == Given::Template || programs.contains_key(c.name)) {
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
        if let ([_, ..], [model]) = (args, &with[..]) {
            note(root, &model.name, &files, &chosen, first)?;
        }
        println!("all is right");
        return Ok(0);
    }
    println!("FAILED: {}", failed.join(", "));
    Ok(1)
}

/// What the files are that are checked: the last commit, and whether something has changed since.
fn commit(root: &Path) -> String {
    let git = |words: &[&str]| {
        let out = Command::new("git").arg("--no-optional-locks").arg("-C").arg(root).args(words).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    match (git(&["rev-parse", "--short=12", "HEAD"]), git(&["status", "--porcelain"])) {
        (Some(commit), Some(changes)) if changes.is_empty() => format!("{commit} (clean)"),
        (Some(commit), _) => format!("{commit} (with changes)"),
        _ => "no commit".into(),
    }
}

/// What the check "numbers" compares with. The first time there is none, and it is only recorded.
fn numbers_of(root: &Path, model: &Model) -> PathBuf {
    root.join("data/cases").join(&model.name).join("numbers.logits")
}

/// Adds a line to data/cases/MODEL/passed.txt: GitHub cannot run the checks on the GPU, so only this says later which have passed with what.
/// `first`: there were no numbers to compare with.
fn note(root: &Path, model: &str, files: &str, checks: &[&Check], first: bool) -> Result<(), Problem> {
    let names = checks.iter().map(|c| if first && c.given == Given::Numbers { "numbers(only recorded)" } else { c.name });
    let date = Command::new("date").arg("+%Y-%m-%d %H:%M").output()?;
    let date = String::from_utf8_lossy(&date.stdout);
    let folder = root.join("data/cases").join(model);
    fs::create_dir_all(&folder)?;
    let mut all = fs::OpenOptions::new().create(true).append(true).open(folder.join("passed.txt"))?;
    writeln!(all, "{} {files}: {}", date.trim(), names.collect::<Vec<_>>().join(" "))?;
    Ok(())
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
    let (mut programs, mut failed, mut todo) = (HashMap::new(), vec![], vec![]);
    for check in checks.iter().filter(|c| c.given != Given::Template) {
        let (from, number) = check.sources(root)?;
        let program = out.join(format!("test_{}", check.name));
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
        prepare::renew_text(root, model)?; // takes seconds, and no GPU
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
        let new = numbers_of(root, model).with_added_extension("new"); // the first time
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

    /// A change in the kernels must not compile all checks again, which takes minutes; but one that is missed would leave an old program.
    #[test]
    fn a_check_is_compiled_again_only_for_what_is_in_it() {
        let root = std::env::temp_dir().join(format!("llm-checks-{}", std::process::id()));
        let names = ["engine/a", "kernels/b", "shared/c", "tests/engine/follow", "tests/engine/chance", "tests/engine/test_kernels"];
        for name in names.into_iter().chain(["tests/engine/test_places"]) {
            let file = root.join(name).with_extension("mojo");
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, "").unwrap();
        }
        let checks = ["kernels", "places"].map(|name| CHECKS.iter().find(|c| c.name == name).unwrap());
        let mut before = checks.map(|c| c.sources(&root).unwrap());
        let seen = ["engine/a", "kernels/b", "shared/c", "tests/engine/test_places"].map(|name| {
            fs::write(root.join(name).with_extension("mojo"), "changed").unwrap();
            let now = checks.map(|c| c.sources(&root).unwrap());
            let changed = [0, 1].map(|i| now[i] != before[i]);
            before = now;
            changed
        });
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(seen, [[false, true], [true, false], [true, true], [false, true]]);
    }

    #[test]
    fn a_check_has_no_other_folders_in_it() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let engine: Vec<_> = fs::read_dir(root.join("engine")).unwrap().flatten().filter_map(|f| f.file_name().into_string().ok()).collect();
        let uses = |file: &Path, folder: &str| {
            let text = fs::read_to_string(file).unwrap();
            let used = text.lines().filter_map(|line| line.trim_start().strip_prefix("from ").or(line.trim_start().strip_prefix("import ")));
            let mut used = used.filter_map(|rest| rest.split(['.', ' ', ',']).next());
            used.any(|name| if folder == "engine" { engine.iter().any(|e| e.trim_end_matches(".mojo") == name) } else { name == folder })
        };
        for check in CHECKS.iter().filter(|c| c.given != Given::Template) {
            let other = if check.folders().contains(&"kernels") { "engine" } else { "kernels" };
            let mut files: Vec<_> = check.folders().iter().flat_map(|folder| prepared::mojo_files(&root.join(folder))).collect();
            files.push(check.sources(&root).unwrap().0);
            files.extend((other == "kernels").then(|| root.join("tests/engine/follow.mojo")));
            for file in files {
                assert!(!uses(&file, other), "{} uses {other}/, so the check {} must look at it", file.display(), check.name);
            }
        }
        assert!(uses(&root.join("tests/engine/test_kernels.mojo"), "kernels") && uses(&root.join("tests/engine/test_places.mojo"), "engine"));
    }

    #[test]
    fn what_has_passed_is_noted() {
        let root = std::env::temp_dir().join(format!("llm-passed-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let git = |words: &[&str]| {
            let who = ["-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false"];
            assert!(Command::new("git").arg("-C").arg(&root).args(who).args(words).stdout(Stdio::null()).status().unwrap().success());
        };
        let mut seen = vec![commit(&root)];
        git(&["init", "--quiet"]);
        fs::write(root.join(".gitignore"), "/data/\n").unwrap();
        git(&["add", "."]);
        git(&["commit", "--quiet", "--message", "one"]);
        seen.push(commit(&root));
        fs::write(root.join("new"), "").unwrap();
        seen.push(commit(&root));
        let of = |names: &[&str]| CHECKS.iter().filter(|c| names.contains(&c.name)).collect::<Vec<_>>();
        note(&root, "m", &seen[1], &of(&["numbers"]), false).unwrap();
        note(&root, "m", &seen[2], &of(&["kernels", "answers"]), false).unwrap();
        note(&root, "m", &seen[1], &of(&["numbers", "answers"]), true).unwrap();
        let noted = fs::read_to_string(root.join("data/cases/m/passed.txt")).unwrap();
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(seen[0], "no commit");
        assert!(seen[1].len() == 20 && seen[1].ends_with(" (clean)") && seen[2].ends_with(" (with changes)"), "{seen:?}");
        let lines: Vec<_> = noted.lines().collect();
        assert!(lines.len() == 3 && lines[0].starts_with("20") && lines[0].ends_with(" (clean): numbers"), "{noted}");
        assert!(lines[1].ends_with(" (with changes): kernels answers"), "{noted}");
        assert!(lines[2].ends_with(" (clean): numbers(only recorded) answers"), "{noted}");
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
