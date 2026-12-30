//! The engine as a process: from its start to its end, and what goes in and comes out meanwhile.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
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

use super::lines::Said;
use super::running::{About, Asking, Input, Running};
use super::stats::Stats;
use crate::limited::unit_of;
use crate::prepare::models::Model;
use crate::template::Template;

/// So long it may say nothing while it starts. The first time, the engine is compiled and the model prepared; each step says that it begins.
const SILENCE: Duration = Duration::from_secs(600);
const STOP: Duration = Duration::from_secs(30); // it may have some GB of conversations to write

/// Starts an engine with this model, and waits until it is ready. `input_of` gets the way to it at once: whoever has no lock needs it to end it.
pub async fn start(root: &Path, settings: &[String], model: Model, quiet: bool, input_of: &RefCell<Option<Input>>) -> Result<Running, String> {
    let exe = std::env::var_os("ENGINE_CMD").map(PathBuf::from).or_else(|| std::env::current_exe().ok()).ok_or("the server cannot find itself")?;
    let mut command = Command::new(&exe);
    command.arg("engine").arg(&model.file).args(settings).env("PIXI_PROJECT_ROOT", root).env_remove("ENGINE_API_KEY");
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    command.process_group(0); // Ctrl+C is for us: we end the engine ourselves
    let mut child = command.spawn().map_err(|e| format!("{}: {e}", exe.display()))?;
    let (input, lines) = unbounded_channel();
    let (tell, mut ended) = watch::channel(false);
    let (ready, mut is_ready) = watch::channel(None);
    let asking = Asking::default();
    let stats = Arc::<Mutex<Stats>>::default();
    let said = Rc::new(RefCell::new(VecDeque::new()));
    let heard = Rc::new(Cell::new(Instant::now()));
    let hears = Hears { heard: heard.clone(), ready, asking: asking.clone(), stats: stats.clone(), said: said.clone(), quiet };
    tokio::task::spawn_local(look_after(child_parts(&mut child), child, model.name.clone(), lines, hears, tell));
    *input_of.borrow_mut() = Some(input.clone());
    let engine = tokio::select! {
        Ok(Some(engine)) = async { is_ready.wait_for(Option::is_some).await.map(|engine| engine.clone()) } => Ok(engine),
        _ = ended.wait_for(|ended| *ended) => return Err(said.borrow().back().cloned().unwrap_or("it said nothing".into())),
        () = silence(&heard) => Err(format!("it said nothing for {} minutes", SILENCE.as_secs() / 60)),
    };
    // the template comes last, as the engine's start may have prepared the model
    match engine.and_then(|engine| Ok((engine, Template::read(root, &model.name).map_err(|e| e.to_string())?))) {
        Ok((engine, template)) => {
            let length = engine["length"].as_u64().unwrap_or(0);
            let about = About { length, thinking: template.thinking().into(), engine };
            Ok(Running::new(model, about, template, input, asking, stats, ended))
        }
        Err(problem) => {
            let _ = input.send(None);
            let _ = ended.wait_for(|ended| *ended).await;
            Err(problem)
        }
    }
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
                let _ = child.kill().await;
            }
        }
    }
    write.abort();
    for listener in listeners {
        let _ = timeout(Duration::from_secs(1), listener).await; // its last words
    }
    hears.asking.lock().unwrap().clear(); // whoever still waits hears that nothing more comes
    let _ = tell.send(true);
}

/// Hands on the messages in what the engine says, shows the rest, and remembers the last lines of that.
async fn listen(pipe: Box<dyn AsyncRead + Unpin>, messages: bool, to: Hears) {
    let mut lines = BufReader::new(pipe).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        to.heard.set(Instant::now());
        if messages && is_message(&line, &to.ready, &to.asking, &to.stats) {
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

fn is_message(line: &str, ready: &watch::Sender<Option<Value>>, asking: &Asking, stats: &Mutex<Stats>) -> bool {
    let Some((first, rest)) = line.split_once(' ') else { return false };
    if first == "ready" {
        let about = serde_json::from_str::<Value>(rest).ok().filter(|v| v["length"].is_u64());
        return about.is_some_and(|about| ready.send(Some(about)).is_ok());
    }
    let Ok(number) = first.parse::<u64>() else { return false };
    let Some(said) = Said::parse(rest) else { return false };
    if let Said::End(end) = &said {
        stats.lock().unwrap().add(end);
    }
    let mut asking = asking.lock().unwrap();
    let to = if said.is_last() { asking.remove(&number) } else { asking.get(&number).cloned() };
    if let Some(to) = to {
        let _ = to.send(said);
    } // else its client has left
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::lines::Failure;

    #[test]
    fn messages_are_told_from_other_lines() {
        let (ready, about) = watch::channel(None);
        let asking = Asking::default();
        let (to, mut said) = unbounded_channel();
        asking.lock().unwrap().insert(7, to);
        for line in ["compiling the engine", "", "12 of 32 experts", "7", "7 answer x", "7 end {}", "ready soon"] {
            assert!(!is_message(line, &ready, &asking, &Default::default()), "{line}");
        }
        let failed = r#"7 failed {"status": 400, "code": "", "message": "c d"}"#;
        for line in [r#"ready {"length": 32768}"#, r#"7 answer "a\n""#, r#"8 answer """#, failed, r#"7 answer "late""#] {
            assert!(is_message(line, &ready, &asking, &Default::default()), "{line}");
        }
        assert_eq!(about.borrow().as_ref().unwrap()["length"], 32768);
        assert_eq!(said.try_recv(), Ok(Said::Answer("a\n".into())));
        assert_eq!(said.try_recv(), Ok(Said::Failed(Failure::new(400, "", "c d"))));
        assert!(said.try_recv().is_err() && asking.lock().unwrap().is_empty());
    }
}
