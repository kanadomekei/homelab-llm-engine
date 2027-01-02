//! The server that programs made for OpenAI's API talk to.

mod front;
mod messages;
pub mod openai;
mod parts;
mod responses;

use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};

use crate::prepare::models;
use crate::{ENGINE_SETTINGS, PORT, Problem, check_setting};

pub struct Settings {
    root: PathBuf,
    only: Option<models::Model>,
    port: u16,
    containers: bool,       // on this PC may ask, too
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
    let (mut port, mut containers, mut idle, mut thought, mut engine) = (PORT, false, name.is_none().then_some(10.0), None, vec![]);
    while let [name, more @ ..] = rest {
        let [value, more @ ..] = more else { return Err(format!("{name} has no value after it").into()) };
        match name.as_str() {
            "--port" => port = value.parse().map_err(|_| "--port needs a number")?,
            "--containers" if ["on", "off"].contains(&value.as_str()) => containers = value == "on",
            "--containers" => return Err("--containers needs on or off".into()),
            "--idle" => idle = Some(value.parse().map_err(|_| "--idle needs a number of minutes")?),
            "--think-limit" => thought = Some(value.parse().map_err(|_| "--think-limit needs a number of tokens")?),
            _ if ENGINE_SETTINGS.contains(name) => {
                check_setting(name, value)?;
                engine.extend([name.clone(), value.clone()]);
            }
            _ => {
                return Err(
                    format!("{name} is not known: there are --port, --containers, --idle, --think-limit, {}", ENGINE_SETTINGS.join(", ")).into()
                );
            }
        }
        rest = more;
    }
    let minutes = |m: f64| Duration::try_from_secs_f64(m * 60.0).map_err(|_| "--idle needs a number of minutes");
    let only = name.map(|name| models::find_file(root, name)).transpose()?;
    Ok(Settings { root: root.into(), only, port, containers, idle: idle.map(minutes).transpose()?, thought, engine })
}

/// Whether somebody on this PC calls, and not another one in the network: then both ends have the same address. So has a container of rootless
/// Podman, whose calls leave through a program of the PC; one in a network of its own (Docker's) has another address, and is refused.
fn is_from_here(from: IpAddr, to: IpAddr) -> bool {
    from == to || (from.is_loopback() && to.is_loopback())
}

/// Answers requests from this PC until it is told to end.
pub async fn serve(s: Settings) -> Result<i32, Problem> {
    let key = std::env::var("ENGINE_API_KEY").unwrap_or_default();
    if s.containers && key.is_empty() {
        return Err("--containers on needs a key: set ENGINE_API_KEY".into());
    }
    // a container cannot reach 127.0.0.1 of the PC, but its other addresses
    let place = if s.containers { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST };
    let door = TcpListener::bind((place, s.port)).await.map_err(|e| format!("port {}: {e}", s.port))?;
    let (ready, others) = match &s.only {
        Some(only) => (vec![only.clone()], vec![]),
        None => (models::ready(&s.root)?, models::not_any_more(&s.root)?),
    };
    let front = Rc::new(front::Front::new(s.root, key.clone(), s.only.clone(), s.thought, s.engine));
    if let Some(idle) = s.idle {
        tokio::task::spawn_local(front.engine.clone().stop_when_idle(idle));
    }
    println!("ready at http://127.0.0.1:{}/v1, {} a key. Models:", s.port, if key.is_empty() { "without" } else { "with" });
    for m in &ready {
        println!("  {}", m.name);
    }
    if ready.is_empty() {
        println!("  none that can start: pixi run prepare MODEL (pixi run models shows which there are)");
    }
    for problem in others {
        println!("  ({problem})");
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
                let ends = (socket.peer_addr(), socket.local_addr());
                if !matches!(ends, (Ok(from), Ok(to)) if is_from_here(from.ip(), to.ip())) {
                    continue; // hangs up
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_setting_is_said_at_once() {
        let read = |line: &str| settings(Path::new("nowhere"), &line.split(' ').map(String::from).collect::<Vec<_>>());
        assert_eq!(read("--length 4096 --port 9").ok().unwrap().engine, ["--length", "4096"]);
        for wrong in ["--length 32k", "--spec of", "--disk of", "--port x", "--idle -1", "--keep"] {
            assert!(read(wrong).is_err_and(|e| e.to_string().starts_with(wrong.split(' ').next().unwrap())), "{wrong}");
        }
    }

    #[test]
    fn who_calls() {
        let here = |from: &str, to: &str| is_from_here(from.parse().unwrap(), to.parse().unwrap());
        assert!(here("127.0.0.1", "127.0.0.1") && here("127.0.0.2", "127.0.0.1") && here("192.168.1.5", "192.168.1.5"));
        for other in ["192.168.1.6", "172.17.0.2", "10.0.0.1", "127.0.0.1"] {
            assert!(!here(other, "192.168.1.5"), "{other}");
        }
    }
}
