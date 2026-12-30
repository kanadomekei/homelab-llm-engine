//! The server that programs made for OpenAI's API talk to.

mod front;
mod messages;
pub mod openai;
mod parts;
mod responses;

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use crate::prepare::models;
use crate::{ENGINE_SETTINGS, PORT, Problem};

pub struct Settings {
    root: PathBuf,
    only: Option<models::Model>,
    port: u16,
    idle: Option<Duration>, // None: the engine stays
    thought: Option<u64>,
    engine: Vec<String>,
}

/// `[MODEL] [settings]`, after `serve`.
pub fn settings(root: &Path, args: &[String]) -> Result<Settings, Problem> {
    let (name, mut rest) = match args {
        [name, rest @ ..] if !name.starts_with("--") => (Some(name), rest),
        _ => (None, args),
    };
    let (mut port, mut idle, mut thought, mut engine) = (PORT, name.is_none().then_some(10.0), None, vec![]);
    while let [name, more @ ..] = rest {
        let [value, more @ ..] = more else { return Err(format!("{name} has no value after it").into()) };
        match name.as_str() {
            "--port" => port = value.parse().map_err(|_| "--port needs a number")?,
            "--idle" => idle = Some(value.parse().map_err(|_| "--idle needs a number of minutes")?),
            "--think-limit" => thought = Some(value.parse().map_err(|_| "--think-limit needs a number of tokens")?),
            _ if ENGINE_SETTINGS.contains(name) => engine.extend([name.clone(), value.clone()]),
            _ => return Err(format!("{name} is not known: there are --port, --idle, --think-limit, {}", ENGINE_SETTINGS.join(", ")).into()),
        }
        rest = more;
    }
    let minutes = |m: f64| Duration::try_from_secs_f64(m * 60.0).map_err(|_| "--idle needs a number of minutes");
    let only = name.map(|name| models::find_file(root, name)).transpose()?;
    Ok(Settings { root: root.into(), only, port, idle: idle.map(minutes).transpose()?, thought, engine })
}

/// Answers requests from this PC until it is told to end.
pub async fn serve(s: Settings) -> Result<i32, Problem> {
    let key = std::env::var("ENGINE_API_KEY").unwrap_or_default();
    let door = TcpListener::bind(("127.0.0.1", s.port)).await.map_err(|e| format!("port {}: {e}", s.port))?;
    let ready = match &s.only {
        Some(only) => vec![only.clone()],
        None => models::ready(&s.root)?,
    };
    let front = Rc::new(front::Front::new(s.root, key.clone(), s.only.clone(), s.thought, s.engine));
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
