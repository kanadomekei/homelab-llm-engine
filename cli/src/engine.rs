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

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, oneshot, watch};
use tokio::time::{Instant, sleep, timeout};

use crate::models::Model;
use crate::template::Template;

const START: Duration = Duration::from_secs(900); // the first time, the engine is compiled and the model prepared
const STOP: Duration = Duration::from_secs(30); // it may have some GB of conversations to write
const LAST_ANSWERS: Duration = Duration::from_secs(5); // when the server itself ends

/// What the engine says about a question: the lines of engine/front/service.mojo. How many of a conversation's oldest questions were
/// left out, we add ourselves.
#[derive(Debug, PartialEq)]
pub enum Said {
    Begin { forgotten: usize },
    Thinking(String),
    Answer(String),
    Call(String),
    Arguments(String),
    End(End),
    Failed { status: u16, code: String, message: String },
}

/// How an answer has ended.
#[derive(Debug, Default, PartialEq)]
pub struct End {
    pub complete: bool, // the model has said so
    pub prompt: u64,    // tokens before the answer
    pub reused: u64,    // of these, known from before
    pub written: u64,
    pub reading_ms: f64, // until the first token
    pub token_ms: f64,   // each of the others
    pub experts: u64,    // used since the first token
    pub copied: u64,     // and of these, fetched from RAM
}

impl Said {
    /// From a line without its number.
    pub fn parse(line: &str) -> Option<Said> {
        let (kind, content) = line.split_once(' ')?;
        let v: Value = serde_json::from_str(content).ok()?;
        let text = || v.as_str().map(String::from);
        Some(match kind {
            "begin" => Said::Begin { forgotten: v["forgotten"].as_u64().unwrap_or(0) as usize },
            "thinking" => Said::Thinking(text()?),
            "answer" => Said::Answer(text()?),
            "call" => Said::Call(text()?),
            "arguments" => Said::Arguments(text()?),
            "end" => Said::End(End {
                complete: v["complete"].as_bool()?,
                prompt: v["prompt"].as_u64()?,
                reused: v["reused"].as_u64()?,
                written: v["written"].as_u64()?,
                reading_ms: v["reading_ms"].as_f64()?,
                token_ms: v["token_ms"].as_f64()?,
                experts: v["experts"].as_u64()?,
                copied: v["copied"].as_u64()?,
            }),
            "failed" => Said::Failed {
                status: v["status"].as_u64()?.try_into().ok()?,
                code: v["code"].as_str()?.into(),
                message: v["message"].as_str()?.into(),
            },
            _ => return None,
        })
    }

    /// The same line again.
    pub fn line(&self) -> String {
        let text = |kind: &str, text: &str| format!("{kind} {}", Value::from(text));
        match self {
            Said::Begin { forgotten } => format!("begin {}", json!({"forgotten": forgotten})),
            Said::Thinking(t) => text("thinking", t),
            Said::Answer(t) => text("answer", t),
            Said::Call(t) => text("call", t),
            Said::Arguments(t) => text("arguments", t),
            Said::End(e) => {
                let numbers = json!({
                    "complete": e.complete, "prompt": e.prompt, "reused": e.reused, "written": e.written,
                    "reading_ms": e.reading_ms, "token_ms": e.token_ms, "experts": e.experts, "copied": e.copied,
                });
                format!("end {numbers}")
            }
            Said::Failed { status, code, message } => format!("failed {}", json!({"status": status, "code": code, "message": message})),
        }
    }

    pub fn is_last(&self) -> bool {
        matches!(self, Said::End(_) | Said::Failed { .. })
    }
}

/// An engine that is ready, and its model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct About {
    pub length: u64,      // tokens a conversation can have
    pub thinking: String, // whether the model can do without it: "free", "always" or "fixed"
}

/// How a question was taken.
pub enum Taken {
    /// The answer begins. `forgotten`: how many of the oldest questions were left out, as there was no room for them.
    Begun {
        question: Question,
        forgotten: usize,
    },
    Failed {
        status: u16,
        code: String,
        message: String,
    },
    /// The engine has ended. `asked`: it may have been because of this question.
    Ended {
        asked: bool,
    },
}

impl About {
    pub fn parse(content: &str) -> Option<About> {
        let v: Value = serde_json::from_str(content).ok()?;
        Some(About { length: v["length"].as_u64()?, thinking: v["thinking"].as_str()?.into() })
    }
}

type Asking = Arc<Mutex<HashMap<u64, UnboundedSender<Said>>>>;

/// An engine that runs.
pub struct Running {
    pub model: Model,
    pub about: About,
    template: Template,
    input: UnboundedSender<Option<Vec<u8>>>, // None ends it
    asking: Asking,
    last_number: AtomicU64,
    ended: watch::Receiver<bool>,
}

/// A question to the engine. Dropped before its answer is over, it tells the engine that nobody waits any more.
pub struct Question {
    number: u64,
    pub said: UnboundedReceiver<Said>,
    input: UnboundedSender<Option<Vec<u8>>>,
    asking: Asking,
}

pub type Use = OwnedRwLockReadGuard<Option<Running>>;

pub struct Engine {
    root: PathBuf,
    settings: Vec<String>,
    quiet: bool, // says only what happens until an engine is ready
    running: Arc<RwLock<Option<Running>>>,
    input: RefCell<Option<UnboundedSender<Option<Vec<u8>>>>>, // of the one that runs, also for those without the lock
    last_use: Cell<Instant>,
}

impl Running {
    fn alive(&self) -> bool {
        !*self.ended.borrow()
    }

    /// Asks, and waits until the answer begins. `asked`: see `Template::question`.
    pub async fn ask(&self, asked: &Value) -> Taken {
        let mut asked = asked.clone();
        let asked_to_forget = asked["forget"] == true;
        let mut forgotten = 0;
        loop {
            let line = match self.template.question(&asked, self.about.length) {
                Ok(line) => line,
                Err(message) => return Taken::Failed { status: 400, code: String::new(), message },
            };
            let (mut question, sent) = self.send(&line);
            match question.said.recv().await {
                Some(Said::Failed { status, code, message }) => {
                    let messages = asked["messages"].as_array_mut().filter(|all| all.len() > 2);
                    match messages {
                        Some(messages) if asked_to_forget && code == "context_length_exceeded" => {
                            messages.drain(..2); // the oldest question and its answer
                            forgotten += 1;
                        }
                        _ => return Taken::Failed { status, code, message },
                    }
                }
                Some(_) => return Taken::Begun { question, forgotten },
                None => return Taken::Ended { asked: sent },
            }
        }
    }

    /// `question`: see engine/front/service.mojo. Returns also whether the engine was still there to get it.
    fn send(&self, question: &Value) -> (Question, bool) {
        let number = self.last_number.fetch_add(1, Ordering::Relaxed) + 1;
        let (to, said) = unbounded_channel();
        self.asking.lock().unwrap().insert(number, to);
        let line = format!("ask {number} {question}\n");
        let too_late = self.input.send(Some(line.into_bytes())).is_err() || !self.alive(); // it has just ended
        if too_late {
            self.asking.lock().unwrap().clear();
        }
        (Question { number, said, input: self.input.clone(), asking: self.asking.clone() }, !too_late)
    }

    /// Asks the engine to end, and waits until its memory is free again.
    async fn end(mut self) {
        let _ = self.input.send(None);
        let _ = self.ended.wait_for(|ended| *ended).await;
    }
}

impl Question {
    /// Asks the engine to end the answer here. Its end is still to come.
    pub fn stop(&self) {
        let _ = self.input.send(Some(format!("stop {}\n", self.number).into_bytes()));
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
    pub fn new(root: PathBuf, settings: Vec<String>, quiet: bool) -> Rc<Engine> {
        Rc::new(Engine {
            root,
            settings,
            quiet,
            running: Arc::new(RwLock::new(None)),
            input: RefCell::new(None),
            last_use: Cell::new(Instant::now()),
        })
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
                self.say(format_args!("stopping {}", old.model.name));
                old.end().await;
            }
            let start = Instant::now();
            self.say(format_args!("starting {}", model.name));
            let new = self.start(model.clone()).await.inspect_err(|problem| self.say(format_args!("{} did not start: {problem}", model.name)))?;
            self.say(format_args!("{} is ready after {:.1} s", new.model.name, start.elapsed().as_secs_f64()));
            *all = Some(new);
        }
        self.used();
        Ok(all.downgrade())
    }

    fn say(&self, what: std::fmt::Arguments) {
        if !self.quiet {
            println!("{what}");
        }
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
        let (ready, mut is_ready) = watch::channel(None);
        let asking = Asking::default();
        let said = Rc::new(RefCell::new(VecDeque::new()));
        let hears = Hears { ready, asking: asking.clone(), said: said.clone(), quiet: self.quiet };
        tokio::task::spawn_local(look_after(child_parts(&mut child), child, model.name.clone(), lines, hears, tell));
        *self.input.borrow_mut() = Some(input.clone());
        let length = tokio::select! {
            Ok(Some(length)) = async { is_ready.wait_for(Option::is_some).await.map(|length| *length) } => Ok(length),
            _ = ended.wait_for(|ended| *ended) => return Err(said.borrow().back().cloned().unwrap_or("it said nothing".into())),
            _ = sleep(START) => Err("it took too long".to_string()),
        };
        // the template comes last, as the engine's start may have prepared the model
        match length.and_then(|length| Ok((length, Template::read(&self.root, &model.name).map_err(|e| e.to_string())?))) {
            Ok((length, template)) => {
                let about = About { length, thinking: template.thinking().into() };
                Ok(Running { model, about, template, input, asking, last_number: AtomicU64::new(0), ended })
            }
            Err(problem) => {
                let _ = input.send(None);
                let _ = ended.wait_for(|ended| *ended).await;
                Err(problem)
            }
        }
    }

    /// Notes that somebody needs the engine now, which puts off its end.
    pub fn used(&self) {
        self.last_use.set(Instant::now());
    }

    /// The model that is running, and how many tokens a conversation can have, if the lock is free enough to say.
    pub fn now(&self) -> Option<(String, u64)> {
        self.running.try_read().ok()?.as_ref().filter(|r| r.alive()).map(|r| (r.model.name.clone(), r.about.length))
    }

    pub async fn stop_when_idle(self: Rc<Self>, idle: Duration) {
        loop {
            sleep(Duration::from_secs(1).min(idle.max(Duration::from_millis(100)))).await;
            if self.last_use.get().elapsed() < idle {
                continue;
            }
            let Ok(mut all) = self.running.try_write() else { continue }; // it is answering
            if let Some(old) = all.take() {
                self.say(format_args!("nobody has asked for a while: stopping {}", old.model.name));
                old.end().await;
            }
        }
    }

    /// Stops the engine once the answers that are being written are over.
    pub async fn stop(&self) {
        if let Some(old) = self.running.write().await.take() {
            self.say(format_args!("asked to stop {}", old.model.name));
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

/// Where to go with what an engine says.
#[derive(Clone)]
struct Hears {
    ready: watch::Sender<Option<u64>>, // the tokens that a conversation can have
    asking: Asking,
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
    let pid = child.id().unwrap_or(0) as i32;
    tokio::select! {
        how = child.wait() => if !hears.quiet { println!("the engine with {name} has ended by itself: {how:?}") },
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
    hears.asking.lock().unwrap().clear(); // whoever still waits hears that nothing more comes
    let _ = tell.send(true);
}

/// Hands on the messages in what the engine says, shows the rest, and remembers the last lines of that.
async fn listen(pipe: Box<dyn AsyncRead + Unpin>, messages: bool, to: Hears) {
    let mut lines = BufReader::new(pipe).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if messages && is_message(&line, &to.ready, &to.asking) {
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

fn is_message(line: &str, ready: &watch::Sender<Option<u64>>, asking: &Asking) -> bool {
    let Some((first, rest)) = line.split_once(' ') else { return false };
    if first == "ready" {
        let length = serde_json::from_str::<Value>(rest).ok().and_then(|v| v["length"].as_u64());
        return length.is_some_and(|length| ready.send(Some(length)).is_ok());
    }
    let Ok(number) = first.parse::<u64>() else { return false };
    let Some(said) = Said::parse(rest) else { return false };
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

    #[test]
    fn a_line_and_what_it_says() {
        let end = End { complete: true, prompt: 3, reused: 1, written: 2, reading_ms: 1.5, token_ms: 8.0, experts: 9, copied: 4 };
        for said in [Said::Begin { forgotten: 2 }, Said::Thinking("\n\"日本\"".into()), Said::Call("f".into()), Said::End(end)] {
            assert_eq!(Said::parse(&said.line()), Some(said));
        }
    }

    #[test]
    fn the_lines_of_all_languages() {
        let lines = include_str!("../../format/lines.txt");
        for line in lines.lines().filter_map(|line| line.strip_prefix("< ")).filter(|line| !line.starts_with("ready")) {
            let (_, rest) = line.split_once(' ').unwrap();
            let said = Said::parse(rest).unwrap();
            let content = |line: &str| serde_json::from_str::<Value>(line.split_once(' ').unwrap().1).unwrap();
            assert!(content(&said.line()) == content(rest) || matches!(said, Said::Begin { forgotten: 0 }), "{line}");
        }
        let template = Template::new(&json!({"template": "Hi", "bos": "", "efforts": {"": {}}})).unwrap();
        for line in lines.lines().filter_map(|line| line.strip_prefix("> ask ")) {
            let example: Value = serde_json::from_str(line.split_once(' ').unwrap().1).unwrap();
            let mut body = example.clone();
            body["messages"] = json!([{"role": "user", "content": "Hi"}]);
            body["max_tokens"] = example["most"].clone();
            body["tool_choice"] = if example["begin"].is_null() { Value::Null } else { "required".into() };
            if example["form"].is_object() {
                body["response_format"] = json!({"type": "json_schema", "json_schema": example["form"]});
            }
            let asked = crate::openai::Asked::new(&body, &Default::default()).unwrap();
            assert_eq!(template.question(&asked.question, 32768).unwrap(), example);
        }
    }

    #[test]
    fn messages_are_told_from_other_lines() {
        let (ready, length) = watch::channel(None);
        let asking = Asking::default();
        let (to, mut said) = unbounded_channel();
        asking.lock().unwrap().insert(7, to);
        for line in ["compiling the engine", "", "12 of 32 experts", "7", "7 answer x", "7 end {}", "ready soon"] {
            assert!(!is_message(line, &ready, &asking), "{line}");
        }
        let failed = r#"7 failed {"status": 400, "code": "", "message": "c d"}"#;
        for line in [r#"ready {"length": 32768}"#, r#"7 answer "a\n""#, r#"8 answer """#, failed, r#"7 answer "late""#] {
            assert!(is_message(line, &ready, &asking), "{line}");
        }
        assert_eq!(*length.borrow(), Some(32768));
        assert_eq!(said.try_recv(), Ok(Said::Answer("a\n".into())));
        assert_eq!(said.try_recv(), Ok(Said::Failed { status: 400, code: String::new(), message: "c d".into() }));
        assert!(said.try_recv().is_err() && asking.lock().unwrap().is_empty());
    }
}
