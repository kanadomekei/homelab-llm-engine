//! Starts and stops the engine. At most one runs at a time.
//!
//! Whoever wants an answer holds `Use`, a share of a lock, until the answer is over. Changing or stopping the model takes the whole lock,
//! so it waits until all answers are over. The lock is given in the order in which it was asked for: a question for another model gets its
//! turn, even if questions for this one keep coming.
//!
//! The engine has no network. Questions go to its input and answers come from its output, one message a line: engine/front/service.mojo
//! says which there are. When its input ends, it puts its conversations on the SSD and ends too.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, oneshot, watch};
use tokio::time::{Instant, sleep, timeout};

use crate::models::Model;

const START: Duration = Duration::from_secs(900); // the first time, the engine is compiled and the model prepared
const STOP: Duration = Duration::from_secs(30); // it may have some GB of conversations to write
const LAST_ANSWERS: Duration = Duration::from_secs(5); // when the server itself ends

/// What the engine says about a question.
pub enum Said {
    Whole(u16, String), // all of it, with an HTTP status
    Event(String),
    End,
}

type Asking = Arc<Mutex<HashMap<u64, UnboundedSender<Said>>>>;

/// An engine that runs.
pub struct Running {
    pub model: Model,
    pub length: u64,                         // tokens a conversation can have
    input: UnboundedSender<Option<Vec<u8>>>, // None ends it
    asking: Asking,
    last_number: AtomicU64,
    ended: watch::Receiver<bool>,
}

/// A question to the engine. Dropped before its answer is over, it tells the engine that nobody waits any more.
pub struct Question {
    number: u64,
    pub said: UnboundedReceiver<Said>,
    too_late: bool,
    input: UnboundedSender<Option<Vec<u8>>>,
    asking: Asking,
}

pub type Use = OwnedRwLockReadGuard<Option<Running>>;

pub struct Engine {
    root: PathBuf,
    settings: Vec<String>,
    running: Arc<RwLock<Option<Running>>>,
    input: RefCell<Option<UnboundedSender<Option<Vec<u8>>>>>, // of the one that runs, also for those without the lock
    last_use: Cell<Instant>,
}

impl Running {
    fn alive(&self) -> bool {
        !*self.ended.borrow()
    }

    /// `body`: a request in the form of OpenAI's API, which must be JSON.
    pub fn ask(&self, body: &[u8]) -> Question {
        let number = self.last_number.fetch_add(1, Ordering::Relaxed) + 1;
        let (to, said) = unbounded_channel();
        self.asking.lock().unwrap().insert(number, to);
        let mut line = format!("ask {number} ").into_bytes();
        line.extend(body.iter().map(|b| if matches!(b, b'\n' | b'\r') { b' ' } else { *b })); // in JSON these are only blanks
        line.push(b'\n');
        let too_late = self.input.send(Some(line)).is_err() || !self.alive(); // it has just ended
        if too_late {
            self.asking.lock().unwrap().clear();
        }
        Question { number, said, too_late, input: self.input.clone(), asking: self.asking.clone() }
    }

    /// Asks the engine to end, and waits until its memory is free again.
    async fn end(mut self) {
        let _ = self.input.send(None);
        let _ = self.ended.wait_for(|ended| *ended).await;
    }
}

impl Question {
    /// Whether the engine had already ended when it was asked.
    pub fn never_begun(&self) -> bool {
        self.too_late
    }
}

impl Drop for Question {
    fn drop(&mut self) {
        if self.asking.lock().unwrap().remove(&self.number).is_some() {
            let _ = self.input.send(Some(format!("leave {}\n", self.number).into_bytes()));
        }
    }
}

impl Engine {
    pub fn new(root: PathBuf, settings: Vec<String>) -> Rc<Engine> {
        Rc::new(Engine { root, settings, running: Arc::new(RwLock::new(None)), input: RefCell::new(None), last_use: Cell::new(Instant::now()) })
    }

    /// The engine with this model in it, started if necessary.
    pub async fn with(self: Rc<Self>, model: Model) -> Result<Use, String> {
        // In a task of its own: if the client leaves meanwhile, the engine still ends up either running or not
        let (done, result) = oneshot::channel();
        tokio::task::spawn_local(async move {
            let _ = done.send(self.start_for(model).await);
        });
        result.await.unwrap_or(Err("the server failed; its output says why".into()))
    }

    async fn start_for(&self, model: Model) -> Result<Use, String> {
        let has_it = |running: &Option<Running>| running.as_ref().is_some_and(|r| r.model == model && r.alive());
        let share = self.running.clone().read_owned().await;
        if has_it(&share) {
            return Ok(share);
        }
        drop(share);
        let mut all: OwnedRwLockWriteGuard<_> = self.running.clone().write_owned().await;
        if !has_it(&all) {
            if let Some(old) = all.take() {
                println!("stopping {}", old.model.name);
                old.end().await;
            }
            let start = Instant::now();
            println!("starting {}", model.name);
            let new = self.start(model.clone()).await.inspect_err(|problem| println!("{} did not start: {problem}", model.name))?;
            println!("{} is ready after {:.1} s", new.model.name, start.elapsed().as_secs_f64());
            *all = Some(new);
        }
        self.used();
        Ok(all.downgrade())
    }

    async fn start(&self, model: Model) -> Result<Running, String> {
        let exe =
            std::env::var_os("ENGINE_CMD").map(PathBuf::from).or_else(|| std::env::current_exe().ok()).ok_or("the server cannot find itself")?;
        let mut command = Command::new(&exe);
        command.arg("engine").arg(&model.file).args(&self.settings).env("PIXI_PROJECT_ROOT", &self.root).env_remove("ENGINE_API_KEY");
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        command.process_group(0); // Ctrl+C is for us: we end the engine ourselves
        let mut child = command.spawn().map_err(|e| format!("{}: {e}", exe.display()))?;
        let (input, lines) = unbounded_channel();
        let (tell, mut ended) = watch::channel(false);
        let (ready, mut is_ready) = watch::channel(0);
        let asking = Asking::default();
        let said = Rc::new(RefCell::new(VecDeque::new()));
        tokio::task::spawn_local(look_after(child_parts(&mut child), child, model.name.clone(), lines, ready, asking.clone(), said.clone(), tell));
        *self.input.borrow_mut() = Some(input.clone());
        let running = Running { model, length: 0, input, asking, last_number: AtomicU64::new(0), ended: ended.clone() };
        tokio::select! {
            Ok(length) = async { is_ready.wait_for(|length| *length > 0).await.map(|length| *length) } => Ok(Running { length, ..running }),
            _ = ended.wait_for(|ended| *ended) => Err(said.borrow().back().cloned().unwrap_or("it said nothing".into())),
            _ = sleep(START) => {
                running.end().await;
                Err("it took too long".into())
            }
        }
    }

    /// Notes that somebody needs the engine now, which puts off its end.
    pub fn used(&self) {
        self.last_use.set(Instant::now());
    }

    /// The model that is running, and how many tokens a conversation can have, if the lock is free enough to say.
    pub fn now(&self) -> Option<(String, u64)> {
        self.running.try_read().ok()?.as_ref().filter(|r| r.alive()).map(|r| (r.model.name.clone(), r.length))
    }

    pub async fn stop_when_idle(self: Rc<Self>, idle: Duration) {
        loop {
            sleep(Duration::from_secs(1).min(idle.max(Duration::from_millis(100)))).await;
            if self.last_use.get().elapsed() < idle {
                continue;
            }
            let Ok(mut all) = self.running.try_write() else { continue }; // it is answering
            if let Some(old) = all.take() {
                println!("nobody has asked for a while: stopping {}", old.model.name);
                old.end().await;
            }
        }
    }

    /// Stops the engine once the answers that are being written are over.
    pub async fn stop(&self) {
        if let Some(old) = self.running.write().await.take() {
            println!("asked to stop {}", old.model.name);
            old.end().await;
        }
    }

    /// Stops the engine at the server's own end: answers get a moment, but no more.
    pub async fn end(&self) {
        if timeout(LAST_ANSWERS, self.running.write()).await.is_err() {
            println!("an answer was cut off");
            if let Some(input) = &*self.input.borrow() {
                let _ = input.send(None);
            }
        }
        self.stop().await;
    }
}

type Pipes = (ChildStdin, Box<dyn AsyncRead + Unpin>, Box<dyn AsyncRead + Unpin>);

fn child_parts(child: &mut Child) -> Pipes {
    (child.stdin.take().unwrap(), Box::new(child.stdout.take().unwrap()), Box::new(child.stderr.take().unwrap()))
}

/// From the engine's start to its end: passes on what goes in and comes out.
#[allow(clippy::too_many_arguments)]
async fn look_after(
    (mut stdin, stdout, stderr): Pipes,
    mut child: Child,
    name: String,
    mut lines: UnboundedReceiver<Option<Vec<u8>>>,
    ready: watch::Sender<u64>,
    asking: Asking,
    said: Rc<RefCell<VecDeque<String>>>,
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
    let listeners =
        [tokio::task::spawn_local(listen(stdout, Some((ready, asking.clone())), said.clone())), tokio::task::spawn_local(listen(stderr, None, said))];
    let pid = child.id().unwrap_or(0) as i32;
    tokio::select! {
        how = child.wait() => println!("the engine with {name} has ended by itself: {how:?}"),
        _ = is_closed => {
            if timeout(STOP, child.wait()).await.is_err() {
                println!("the engine did not end; killing it");
                let _ = Command::new("systemctl").args(["--user", "kill", "-s", "KILL", &format!("llm-{pid}")]).status().await;
                let _ = child.kill().await;
            }
        }
    }
    write.abort();
    for listener in listeners {
        let _ = timeout(Duration::from_secs(1), listener).await; // its last words
    }
    asking.lock().unwrap().clear(); // whoever still waits hears that nothing more comes
    let _ = tell.send(true);
}

/// Hands on the messages in what the engine says, shows the rest, and remembers the last lines of that.
async fn listen(pipe: Box<dyn AsyncRead + Unpin>, messages: Option<(watch::Sender<u64>, Asking)>, said: Rc<RefCell<VecDeque<String>>>) {
    let mut lines = BufReader::new(pipe).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if let Some((ready, asking)) = &messages
            && is_message(&line, ready, asking)
        {
            continue;
        }
        println!("  {line}");
        let mut said = said.borrow_mut();
        said.push_back(line);
        if said.len() > 20 {
            said.pop_front();
        }
    }
}

fn is_message(line: &str, ready: &watch::Sender<u64>, asking: &Asking) -> bool {
    let Some((first, rest)) = line.split_once(' ') else { return false };
    if first == "ready" {
        return rest.parse().is_ok_and(|length| ready.send(length).is_ok());
    }
    let Ok(number) = first.parse::<u64>() else { return false };
    let (kind, content) = rest.split_once(' ').unwrap_or((rest, ""));
    let said = match kind {
        "event" => Said::Event(content.into()),
        "end" => Said::End,
        "whole" => match content.split_once(' ').map(|(status, content)| (status.parse(), content)) {
            Some((Ok(status), content)) => Said::Whole(status, content.into()),
            _ => return false,
        },
        _ => return false,
    };
    let mut asking = asking.lock().unwrap();
    let over = !matches!(said, Said::Event(_));
    let to = if over { asking.remove(&number) } else { asking.get(&number).cloned() };
    if let Some(to) = to {
        let _ = to.send(said);
    } // else its client has left
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_told_from_other_lines() {
        let (ready, length) = watch::channel(0);
        let asking = Asking::default();
        let (to, mut said) = unbounded_channel();
        asking.lock().unwrap().insert(7, to);
        for line in ["compiling the engine", "", "12 of 32 experts", "7", "7 whole x {}", "ready soon"] {
            assert!(!is_message(line, &ready, &asking), "{line}");
        }
        for line in ["ready 32768", "7 event {\"a\": 1}", "8 event {}", "7 whole 400 {\"b\": \"c d\"}", "7 end"] {
            assert!(is_message(line, &ready, &asking), "{line}");
        }
        assert_eq!(*length.borrow(), 32768);
        assert!(matches!(said.try_recv(), Ok(Said::Event(e)) if e == "{\"a\": 1}"));
        assert!(matches!(said.try_recv(), Ok(Said::Whole(400, e)) if e == "{\"b\": \"c d\"}"));
        assert!(said.try_recv().is_err() && asking.lock().unwrap().is_empty());
    }
}
