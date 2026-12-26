//! Unified CLI and HTTP proxy server for the inference engine.
//!
//! Subcommands:
//!   server chat|say|prepare MODEL [settings]
//!   server serve [--port 8090] [--idle MINUTES] [engine settings]
//!   server serve MODEL [settings]
//!   server models [FOLDER]
//!   server model-find NAME
//!   server limit COMMAND [ARGS...]

mod cli;
mod engine;
mod front;
mod limited;
mod models;

use std::ffi::OsString;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

pub type Problem = Box<dyn std::error::Error>;

struct Settings {
    root: PathBuf,
    port: u16,
    idle: Duration,
    engine: Vec<String>,
}

/// Parses proxy server flags after the root directory or `serve` subcommand.
fn parse_server_settings(root: PathBuf, args: &[String]) -> Result<Settings, Problem> {
    let (mut port, mut idle, mut engine) = (8090, 10.0, vec![]);
    let mut i = 0;
    while i < args.len() {
        let name = &args[i];
        let value = args.get(i + 1).ok_or(format!("{name} has no value after it"))?;
        i += 2;
        match name.as_str() {
            "--port" => port = value.parse().map_err(|_| "--port needs a number")?,
            "--idle" => idle = value.parse().map_err(|_| "--idle needs a number of minutes")?,
            "--length" | "--vram" | "--keep" | "--disk" | "--spec" => engine.extend([name.clone(), value.clone()]),
            _ => {
                return Err(format!("{name} is not known: there are --port, --idle, --length, --vram, --keep, --disk and --spec").into());
            }
        }
    }
    let idle = Duration::try_from_secs_f64(idle * 60.0).map_err(|_| "--idle needs a number of minutes")?;
    Ok(Settings { root, port, idle, engine })
}

/// Entry point dispatching CLI subcommands or starting the OpenAI-compatible proxy server.
fn main() {
    let raw: Vec<OsString> = std::env::args_os().skip(1).collect();
    if raw.is_empty() {
        eprintln!("usage: server <chat|say|prepare|serve|models|model-find|limit> ...");
        std::process::exit(1);
    }
    let cmd = raw[0].to_string_lossy();
    let root = cli::find_root();

    let result: Result<i32, Problem> = match cmd.as_ref() {
        "limit" => limited::run(&raw[1..], &limited::LimitOpts::from_env()),
        "models" => {
            let folder = raw.get(1).map(|s| s.to_string_lossy().into_owned());
            models::list_models(&root, folder.as_deref()).map(|()| 0)
        }
        "model-find" => {
            let Some(name) = raw.get(1) else {
                eprintln!("usage: server model-find NAME");
                std::process::exit(1);
            };
            models::find_file(&root, &name.to_string_lossy()).map(|p| {
                println!("{}", p.display());
                0
            })
        }
        "chat" | "say" | "prepare" => {
            let args: Vec<String> = raw[1..].iter().map(|s| s.to_string_lossy().into_owned()).collect();
            cli::run_llm_action(&root, &cmd, &args)
        }
        "serve" => {
            let args: Vec<String> = raw[1..].iter().map(|s| s.to_string_lossy().into_owned()).collect();
            if args.first().is_none_or(|a| a.starts_with("--")) {
                run_proxy_server(root, &args).map(|()| 0)
            } else {
                cli::run_llm_action(&root, "serve", &args)
            }
        }
        _ => {
            let args: Vec<String> = raw[1..].iter().map(|s| s.to_string_lossy().into_owned()).collect();
            run_proxy_server(PathBuf::from(&raw[0]), &args).map(|()| 0)
        }
    };

    match result {
        Ok(code) if code != 0 => std::process::exit(code),
        Ok(_) => {}
        Err(problem) => {
            eprintln!("{problem}");
            std::process::exit(1);
        }
    }
}

/// Starts the single-threaded Tokio runtime and serves the proxy HTTP loop.
fn run_proxy_server(root: PathBuf, args: &[String]) -> Result<(), Problem> {
    let settings = parse_server_settings(root, args)?;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    rt.block_on(tokio::task::LocalSet::new().run_until(serve_loop(settings)))
}

/// Accepts local HTTP requests and manages the engine lifecycle until interrupted.
async fn serve_loop(s: Settings) -> Result<(), Problem> {
    let key = std::env::var("ENGINE_API_KEY").unwrap_or_default();
    let door = TcpListener::bind(("127.0.0.1", s.port)).await.map_err(|e| format!("port {}: {e}", s.port))?;
    let ready = models::ready(&s.root)?;
    println!("ready at http://127.0.0.1:{}/v1, {} a key. Models:", s.port, if key.is_empty() { "without" } else { "with" });
    for m in &ready {
        println!("  {}", m.name);
    }
    let front = Rc::new(front::Front::new(s.root, key, s.engine));
    tokio::task::spawn_local(front.engine.clone().stop_when_idle(s.idle));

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
    Ok(())
}
