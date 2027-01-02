//! The engine as a process: from its start to its end, and what goes in and comes out meanwhile.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::sync::{oneshot, watch};
use tokio::time::{Instant, sleep_until, timeout};

use super::lines::{Failure, Said};
use super::running::{About, Asking, Input, Running};
use super::stats::Stats;
use crate::limited::{STOPPED, free_ram, unit_of};
use crate::prepare::{models::Model, prepared};
use crate::template::Template;

/// So long it may say nothing while it starts. The first time, the engine is compiled and the model prepared; each step says that it begins.
const SILENCE: Duration = Duration::from_secs(600);
const STOP: Duration = Duration::from_secs(30); // it may have some GB of conversations to write
const GB: u64 = 1_000_000_000;
const TIDY: Duration = Duration::from_secs(5); // `skiff engine` needs a moment after its engine's end

/// Starts an engine with this model, and waits until it is ready. `input_of` gets the way to it at once: whoever has no lock needs it to end it.
pub async fn start(root: &Path, settings: &[String], model: Model, quiet: bool, input_of: &RefCell<Option<Input>>) -> Result<Running, String> {
    if let Some(short) = needed_ram(root, &model.name).and_then(|needed| short_of_ram(needed, free_ram()?)) {
        println!("{short}"); // no more than that: what other programs have may be free in a moment
    }
    // not by its name: another program may be there by now, or none, if skiff was compiled again since we started
    let exe = std::env::var_os("ENGINE_CMD").unwrap_or("/proc/self/exe".into());
    let mut command = Command::new(&exe);
    command.arg0("skiff"); // for people who look at what runs
    command.arg("engine").arg(&model.file).args(settings).env("PIXI_PROJECT_ROOT", root).env_remove("ENGINE_API_KEY");
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command.process_group(0); // Ctrl+C is for us: we end the engine ourselves
    let mut child = command.spawn().map_err(|e| format!("{}: {e}", exe.to_string_lossy()))?;
    let (input, lines) = unbounded_channel();
    let (tell, mut ended) = watch::channel(false);
    let (ready, mut is_ready) = watch::channel(None);
    let asking = Asking::default();
    let stats = Arc::<Mutex<Stats>>::default();
    let said = Rc::new(RefCell::new(VecDeque::new()));
    let heard = Rc::new(Cell::new(Instant::now()));
    let hears = Hears { heard: heard.clone(), ready, asking: asking.clone(), input: input.clone(), stats: stats.clone(), said: said.clone(), quiet };
    tokio::task::spawn_local(look_after(child_parts(&mut child), child, model.name.clone(), lines, hears, tell));
    *input_of.borrow_mut() = Some(input.clone());
    let engine = tokio::select! {
        Ok(Some(engine)) = async { is_ready.wait_for(Option::is_some).await.map(|engine| engine.clone()) } => Ok(engine),
        _ = ended.wait_for(|ended| *ended) => {
            let said = said.borrow();
            return Err(reason(&said).or(said.back().cloned()).unwrap_or("it said nothing".into()));
        }
        () = silence(&heard) => Err(format!("it said nothing for {} minutes", SILENCE.as_secs() / 60)),
    };
    // the template comes last, as the engine's start may have prepared the model
    match engine.and_then(|engine| Ok((engine, Template::read(root, &model.name).map_err(|e| e.to_string())?))) {
        Ok((engine, template)) => {
            let length = engine["length"].as_u64().unwrap_or(0);
            let old = prepared::ready(root, &model.name).map(|ready| ready.old(root).into_iter().map(String::from).collect());
            let about = About { length, thinking: template.thinking().into(), engine, old: old.unwrap_or_default() };
            Ok(Running::new(model, about, template, input, asking, stats, ended))
        }
        Err(problem) => {
            let _ = input.send(None);
            let _ = ended.wait_for(|ended| *ended).await;
            Err(problem)
        }
    }
}

/// Bytes that a prepared model takes when it starts: all its weights, in round GB. `Ready::engine_ram` is more, as that is what it may take at most.
fn needed_ram(root: &Path, model: &str) -> Option<u64> {
    let about: Value = serde_json::from_slice(&std::fs::read(prepared::folder(root, model).join("ready.json")).ok()?).ok()?;
    Some(about["ram"].as_u64()? * GB)
}

fn short_of_ram(needed: u64, free: u64) -> Option<String> {
    let in_gb = |bytes: u64| bytes as f64 / GB as f64;
    let what = || format!("the PC has only {:.1} GB of RAM free, and this model needs about {}", in_gb(free), in_gb(needed));
    (free < needed).then(|| what() + ": it may be slow to start, or be stopped")
}

/// Until nothing has been heard for too long.
async fn silence(heard: &Cell<Instant>) {
    while heard.get().elapsed() < SILENCE {
        sleep_until(heard.get() + SILENCE).await;
    }
}

type Pipes = (ChildStdin, Box<dyn AsyncRead + Unpin>, Box<dyn AsyncRead + Unpin>);

fn child_parts(child: &mut Child) -> Pipes {
    (child.stdin.take().unwrap(), Box::new(child.stdout.take().unwrap()), Box::new(child.stderr.take().unwrap()))
}

/// Where to go with what an engine says.
#[derive(Clone)]
struct Hears {
    heard: Rc<Cell<Instant>>,            // when it last said something
    ready: watch::Sender<Option<Value>>, // what it says of itself then
    asking: Asking,
    input: Input,
    stats: Arc<Mutex<Stats>>,
    said: Rc<RefCell<VecDeque<String>>>, // the last lines that are no messages
    quiet: bool,
}

/// From the engine's start to its end: passes on what goes in and comes out.
async fn look_after(
    (mut stdin, stdout, stderr): Pipes,
    mut child: Child,
    name: String,
    mut lines: UnboundedReceiver<Option<Vec<u8>>>,
    hears: Hears,
    tell: watch::Sender<bool>,
) {
    let (closed, is_closed) = oneshot::channel();
    let write = tokio::task::spawn_local(async move {
        while let Some(Some(line)) = lines.recv().await {
            if stdin.write_all(&line).await.is_err() {
                break; // it has ended
            }
        }
        drop(stdin);
        let _ = closed.send(());
    });
    let listeners = [(stdout, true), (stderr, false)].map(|(pipe, messages)| tokio::task::spawn_local(listen(pipe, messages, hears.clone())));
    let pid = child.id().unwrap_or(0);
    tokio::select! {
        how = child.wait() => if !hears.quiet { println!("the engine with {name} has ended by itself: {how:?}") },
        _ = is_closed => {
            if timeout(STOP, child.wait()).await.is_err() {
                println!("the engine did not end; killing it");
                let _ = Command::new("systemctl").args(["--user", "kill", "-s", "KILL", &unit_of(pid)]).status().await;
                if timeout(TIDY, child.wait()).await.is_err() {
                    let _ = child.kill().await;
                }
            }
        }
    }
    write.abort();
    for listener in listeners {
        let _ = timeout(Duration::from_secs(1), listener).await; // its last words
    }
    let why = Failure::ended_by(reason(&hears.said.borrow()));
    for (_, to) in hears.asking.lock().unwrap().drain() {
        let _ = to.send(Said::Failed(why.clone())); // whoever still waits hears that nothing more comes
    }
    let _ = tell.send(true);
}

/// Why limited.rs or systemd has ended the engine, if it was so.
fn reason(said: &VecDeque<String>) -> Option<String> {
    said.iter().rev().find_map(|line| line.strip_prefix(STOPPED)).map(String::from)
}

/// Hands on the messages in what the engine says, shows the rest, and remembers the last lines of that.
async fn listen(pipe: Box<dyn AsyncRead + Unpin>, messages: bool, to: Hears) {
    let mut pipe = BufReader::new(pipe);
    let mut bytes = vec![];
    while pipe.read_until(b'\n', &mut bytes).await.is_ok_and(|n| n > 0) {
        let line = String::from_utf8_lossy(&bytes).trim_end_matches(['\n', '\r']).to_string(); // one wrong letter must not end all
        bytes.clear();
        to.heard.set(Instant::now());
        if messages && to.is_message(&line) {
            continue;
        }
        if !to.quiet || to.ready.borrow().is_none() {
            println!("  {line}");
        }
        let mut said = to.said.borrow_mut();
        said.push_back(line);
        if said.len() > 20 {
            said.pop_front();
        }
    }
}

impl Hears {
    fn is_message(&self, line: &str) -> bool {
        let (first, rest) = line.split_once(' ').unwrap_or((line, ""));
        if first == "ready" {
            let about = serde_json::from_str::<Value>(rest).ok().filter(|v| v["length"].is_u64());
            return about.is_some_and(|about| self.ready.send(Some(about)).is_ok());
        }
        let Ok(number) = first.parse::<u64>() else { return false };
        let mut asking = self.asking.lock().unwrap();
        let Some(said) = Said::parse(rest) else {
            // its next lines may be good, but something would be missing between them
            if let Some(to) = asking.remove(&number) {
                let _ = to.send(Said::Failed(Failure::new(500, "", "the engine said something that cannot be read")));
                let _ = self.input.send(Some(format!("leave {number}\n").into_bytes()));
            }
            return false; // so that it is shown
        };
        if let Said::End(end) = &said {
            self.stats.lock().unwrap().add(end);
        }
        let to = if said.is_last() { asking.remove(&number) } else { asking.get(&number).cloned() };
        if let Some(to) = to {
            let _ = to.send(said);
        } // else its client has left
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_told_from_other_lines() {
        let (ready, about) = watch::channel(None);
        let (input, mut sent) = unbounded_channel();
        let heard = Rc::new(Cell::new(Instant::now()));
        let hears = Hears { heard, ready, asking: Asking::default(), input, stats: Default::default(), said: Default::default(), quiet: true };
        let ask = |number| {
            let (to, said) = unbounded_channel();
            hears.asking.lock().unwrap().insert(number, to);
            said
        };
        let mut said = ask(7);
        for line in ["compiling the engine", "", "12 of 32 experts", "12", "ready soon"] {
            assert!(!hears.is_message(line), "{line}");
        }
        let failed = r#"7 failed {"status": 400, "code": "", "message": "c d"}"#;
        for line in [r#"ready {"length": 32768}"#, r#"7 answer "a\n""#, r#"8 answer """#, failed, r#"7 answer "late""#] {
            assert!(hears.is_message(line), "{line}");
        }
        assert_eq!(about.borrow().as_ref().unwrap()["length"], 32768);
        assert_eq!(said.try_recv(), Ok(Said::Answer("a\n".into())));
        assert_eq!(said.try_recv(), Ok(Said::Failed(Failure::new(400, "", "c d"))));
        assert!(said.try_recv().is_err() && hears.asking.lock().unwrap().is_empty() && sent.try_recv().is_err());

        for line in ["7", "7 answer x", "7 end {}", "7 answer"] {
            let mut said = ask(7);
            assert!(!hears.is_message(line), "{line}"); // it is shown
            assert!(matches!(said.try_recv(), Ok(Said::Failed(why)) if why.status == 500), "{line}");
            assert_eq!(sent.try_recv().unwrap().unwrap(), b"leave 7\n");
        }
    }

    #[test]
    fn too_little_ram_is_said() {
        assert_eq!(short_of_ram(21 * GB, 21 * GB), None);
        let said = short_of_ram(21 * GB, 9_540_000_000).unwrap();
        assert!(said.starts_with("the PC has only 9.5 GB of RAM free, and this model needs about 21:"), "{said}");
    }

    #[test]
    fn the_reason_is_found_among_other_lines() {
        let said = |lines: &[&str]| lines.iter().map(|line| line.to_string()).collect();
        assert_eq!(reason(&said(&["loading", "stopped: the PC ran out of RAM", "bye"])).unwrap(), "the PC ran out of RAM");
        assert_eq!(reason(&said(&["loading", "it was stopped: why"])), None);
    }
}
