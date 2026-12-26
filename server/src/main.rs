//! The server that is always there. The engine (engine/, in Mojo) fills the GPU and up to 20 GB of RAM, so this small program starts it
//! when somebody asks for one of its models, changes the model, and stops it when nobody has asked for a while.
//!
//! Usage: server ROOT [--port 8090] [--idle MINUTES] [the engine's settings]    (pixi run serve)

mod engine;
mod front;
mod models;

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
    engine: Vec<String>, // passed on as they are
}

fn settings() -> Result<Settings, Problem> {
    let mut words = std::env::args().skip(1);
    let root = PathBuf::from(words.next().ok_or("usage: server ROOT [--port N] [--idle MINUTES] [the engine's settings]")?);
    let (mut port, mut idle, mut engine) = (8090, 10.0, vec![]);
    while let Some(name) = words.next() {
        let value = words.next().ok_or(format!("{name} has no value after it"))?;
        match name.as_str() {
            "--port" => port = value.parse().map_err(|_| "--port needs a number")?,
            "--idle" => idle = value.parse().map_err(|_| "--idle needs a number of minutes")?,
            "--length" | "--vram" | "--keep" | "--disk" | "--spec" => engine.extend([name, value]),
            _ => return Err(format!("{name} is not known: there are --port, --idle, --length, --vram, --keep, --disk and --spec").into()),
        }
    }
    let idle = Duration::try_from_secs_f64(idle * 60.0).map_err(|_| "--idle needs a number of minutes")?;
    Ok(Settings { root, port, idle, engine })
}

/// Everything runs in this one thread, taking turns: it only passes things on.
#[tokio::main(flavor = "current_thread")]
async fn main() {
    if let Err(problem) = tokio::task::LocalSet::new().run_until(run()).await {
        eprintln!("{problem}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Problem> {
    let s = settings()?;
    let key = std::env::var("ENGINE_API_KEY").unwrap_or_default();
    let door = TcpListener::bind(("127.0.0.1", s.port)).await.map_err(|e| format!("port {}: {e}", s.port))?; // this PC only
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
                    tokio::time::sleep(Duration::from_millis(100)).await; // too many open files, for example
                    continue;
                };
                let _ = socket.set_nodelay(true); // each word at once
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
