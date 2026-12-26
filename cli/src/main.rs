//! The command behind `pixi run`, and the server that programs made for OpenAI's API talk to.
//!
//!   llm-cli chat MODEL [settings]         a chat in the terminal
//!   llm-cli say MODEL TEXT... [settings]  asks one thing after the other, and shows where the time goes
//!   llm-cli serve [MODEL] [settings]      the server, for one model or for all that are prepared
//!   llm-cli prepare MODEL [--fp8-kv on|off]
//!   llm-cli models [FOLDER...]
//!   llm-cli test [MODEL [NAME...]]        checks the engine
//!   llm-cli model-find NAME               the file of a model, for scripts
//!   llm-cli model-ram NAME                how many GB of RAM the engine may take with it, for scripts
//!   llm-cli limit COMMAND [ARGS...]       any command with limits: MEM, CPUS, NET, WATCH
//!   llm-cli engine FILE [settings]        an engine for the server itself

mod chat;
mod checks;
mod cli;
mod client;
mod engine;
mod front;
mod limited;
mod models;
mod openai;
mod prepared;
mod template;
mod terminal;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

pub type Problem = Box<dyn std::error::Error>;

const USAGE: &str = "usage: llm-cli chat|say|serve|prepare|models|test|limit ...";
pub const ENGINE_SETTINGS: [&str; 5] = ["--length", "--vram", "--keep", "--disk", "--spec"]; // engine/main.mojo reads them
pub const PORT: u16 = 8090;

struct Settings {
    root: PathBuf,
    only: Option<models::Model>,
    port: u16,
    idle: Option<Duration>, // None: the engine stays
    engine: Vec<String>,
}

/// `[MODEL] [settings]`, after `serve`.
fn settings(root: &Path, args: &[String]) -> Result<Settings, Problem> {
    let (name, mut rest) = match args {
        [name, rest @ ..] if !name.starts_with("--") => (Some(name), rest),
        _ => (None, args),
    };
    let (mut port, mut idle, mut engine) = (PORT, name.is_none().then_some(10.0), vec![]);
    while let [name, more @ ..] = rest {
        let [value, more @ ..] = more else { return Err(format!("{name} has no value after it").into()) };
        match name.as_str() {
            "--port" => port = value.parse().map_err(|_| "--port needs a number")?,
            "--idle" => idle = Some(value.parse().map_err(|_| "--idle needs a number of minutes")?),
            _ if ENGINE_SETTINGS.contains(&name.as_str()) => engine.extend([name.clone(), value.clone()]),
            _ => return Err(format!("{name} is not known: there are --port, --idle, {}", ENGINE_SETTINGS.join(", ")).into()),
        }
        rest = more;
    }
    let minutes = |m: f64| Duration::try_from_secs_f64(m * 60.0).map_err(|_| "--idle needs a number of minutes");
    let only = name.map(|name| models::find_file(root, name)).transpose()?;
    Ok(Settings { root: root.into(), only, port, idle: idle.map(minutes).transpose()?, engine })
}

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
    let root = cli::find_root();
    let args: Vec<String> = rest.iter().map(|s| s.to_string_lossy().into_owned()).collect();
    match action.to_string_lossy().as_ref() {
        "chat" => in_turns(chat::chat(&root, &args)),
        "say" => in_turns(chat::say(&root, &args)),
        "engine" => cli::run(&root, &args),
        "serve" => {
            let settings = settings(&root, &args)?;
            in_turns(serve(settings))
        }
        "test" => checks::run(&root, &args),
        "prepare" => cli::prepare(&root, &args),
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

/// Answers requests from this PC until it is told to end.
async fn serve(s: Settings) -> Result<i32, Problem> {
    let key = std::env::var("ENGINE_API_KEY").unwrap_or_default();
    let door = TcpListener::bind(("127.0.0.1", s.port)).await.map_err(|e| format!("port {}: {e}", s.port))?;
    let ready = match &s.only {
        Some(only) => vec![only.clone()],
        None => models::ready(&s.root)?,
    };
    let front = Rc::new(front::Front::new(s.root, key.clone(), s.only.clone(), s.engine));
    if let Some(idle) = s.idle {
        tokio::task::spawn_local(front.engine.clone().stop_when_idle(idle));
    }
    println!("ready at http://127.0.0.1:{}/v1, {} a key. Models:", s.port, if key.is_empty() { "without" } else { "with" });
    for m in &ready {
        println!("  {}", m.name);
    }
    if let Some(only) = s.only {
        tokio::task::spawn_local(front.engine.clone().with(only)); // the first question need not wait for it
    }

    let mut end = [SignalKind::interrupt(), SignalKind::terminate(), SignalKind::hangup()].map(|kind| signal(kind).unwrap());
    let [interrupt, terminate, hangup] = &mut end;
    loop {
        tokio::select! {
            new = door.accept() => {
                let Ok((socket, _)) = new else {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                };
                let _ = socket.set_nodelay(true);
                let front = front.clone();
                tokio::task::spawn_local(async move {
                    let answer = service_fn(move |request| front.clone().answer(request));
                    let mut http = http1::Builder::new();
                    http.timer(TokioTimer::new()).header_read_timeout(Duration::from_secs(60));
                    let _ = http.serve_connection(TokioIo::new(socket), answer).await;
                });
            }
            _ = interrupt.recv() => break,
            _ = terminate.recv() => break,
            _ = hangup.recv() => break,
        }
    }
    println!("stopping");
    front.engine.end().await;
    Ok(0)
}
