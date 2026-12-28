//! The command behind `pixi run`, and the server that programs made for OpenAI's API talk to.
//!
//!   llm-cli chat MODEL [settings]         a chat in the terminal
//!   llm-cli say MODEL TEXT... [settings]  asks one thing after the other, and shows where the time goes
//!   llm-cli serve [MODEL] [settings]      the server, for one model or for all that are prepared
//!   llm-cli prepare MODEL [--fp8-kv on|off]
//!   llm-cli models [FOLDER...]
//!   llm-cli model-find NAME               the file of a model, for scripts
//!   llm-cli model-folder NAME             where its prepared files are, for scripts
//!   llm-cli model-ram NAME                how many GB of RAM the engine may take with it, for scripts
//!   llm-cli limit COMMAND [ARGS...]       any command with limits: MEM, CPUS, NET, WATCH
//!   llm-cli engine FILE [settings]        an engine for the server itself

use std::ffi::OsString;

use llm_cli::prepare::{self, models, prepared};
use llm_cli::{Problem, chat, http, limited, template};

const USAGE: &str = "usage: llm-cli chat|say|serve|prepare|models|limit ...";

fn main() {
    let raw: Vec<OsString> = std::env::args_os().skip(1).collect();
    match run(&raw) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(problem) => {
            eprintln!("{problem}");
            std::process::exit(1);
        }
    }
}

fn run(raw: &[OsString]) -> Result<i32, Problem> {
    let [action, rest @ ..] = raw else { return Err(USAGE.into()) };
    limited::Limits::from_env()?; // said at once, not when the first question comes
    let root = prepare::find_root();
    let args: Vec<String> = rest.iter().map(|s| s.to_string_lossy().into_owned()).collect();
    match action.to_string_lossy().as_ref() {
        "chat" => in_turns(chat::chat(&root, &args)),
        "say" => in_turns(chat::say(&root, &args)),
        "engine" => prepare::run(&root, &args),
        "serve" => {
            let settings = http::settings(&root, &args)?;
            in_turns(http::serve(settings))
        }
        "prepare" => prepare::prepare(&root, &args),
        "models" => models::list_models(&root, &args).map(|()| 0),
        "model-find" => {
            println!("{}", models::find_file(&root, args.first().ok_or(USAGE)?)?.file.display());
            Ok(0)
        }
        "model-ram" => {
            let model = models::find_file(&root, args.first().ok_or(USAGE)?)?;
            println!("{}", prepared::ready(&root, &model.name).ok_or("the model is not prepared")?.engine_ram());
            Ok(0)
        }
        "model-folder" => {
            let model = models::find_file(&root, args.first().ok_or(USAGE)?)?;
            println!("{}", prepared::folder(&root, &model.name).display());
            Ok(0)
        }
        "model-question" => {
            let [name, text] = &args[..] else { return Err(USAGE.into()) };
            let messages = serde_json::json!({"messages": [{"role": "user", "content": text}], "temperature": 0});
            println!("{}", template::Template::read(&root, &models::find_file(&root, name)?.name)?.question(&messages, 0)?);
            Ok(0)
        }
        "limit" => limited::run(rest, &limited::Limits::from_env()?),
        other => Err(format!("there is no \"{other}\"; {USAGE}").into()),
    }
}

/// Runs something that waits for many things, all in one thread.
fn in_turns(what: impl Future<Output = Result<i32, Problem>>) -> Result<i32, Problem> {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    rt.block_on(tokio::task::LocalSet::new().run_until(what))
}
