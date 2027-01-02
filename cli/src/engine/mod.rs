//! Starts and stops the engine. At most one runs at a time.
//!
//! Whoever wants an answer holds `Use`, a share of a lock, until the answer is over. Changing or stopping the model takes the whole lock,
//! so it waits until all answers are over. The lock is given in the order in which it was asked for: a question for another model gets its
//! turn, even if questions for this one keep coming. What the engine is doing is kept beside the lock (`State`), for those who only want to
//! know it and cannot wait.
//!
//! The engine has no network. Questions go to its input and answers come from its output, one message a line: engine/front/service.mojo
//! says which there are. When its input ends, it puts its conversations on the SSD and ends too.

mod lines;
mod process;
mod running;
mod stats;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, oneshot, watch};
use tokio::time::{Instant, sleep, timeout};

use crate::prepare::models::Model;
pub use lines::{End, Failure, Said};
pub use running::{About, Question, Running, Taken};
use running::{Input, Known};

const LAST_ANSWERS: Duration = Duration::from_secs(5); // when the server itself ends
const NEXT_TRY: Duration = Duration::from_secs(30); // after a start that failed

pub type Use = OwnedRwLockReadGuard<Option<Running>>;

/// What the engine is doing.
enum State {
    Idle,             // there is none
    Starting(String), // with this model
    Ready(Known),
    Stopping,
    Ending, // the server itself, so nothing is started any more; this is the last one
}

pub struct Engine {
    root: PathBuf,
    settings: Vec<String>,
    quiet: bool, // says only what happens until an engine is ready
    running: Arc<RwLock<Option<Running>>>,
    state: watch::Sender<State>,
    input: RefCell<Option<Input>>, // of the one that runs, also for those without the lock
    last_use: Cell<Instant>,
    failed: RefCell<Vec<Failed>>, // one for each model at most
}

/// A model's last start, if it failed. Programs ask again and again, and each try would take as long, and stop an engine that works.
struct Failed {
    model: Model,
    when: Instant,
    problem: String,
}

impl Engine {
    pub fn new(root: PathBuf, settings: Vec<String>, quiet: bool) -> Rc<Engine> {
        Rc::new(Engine {
            root,
            settings,
            quiet,
            running: Arc::new(RwLock::new(None)),
            state: watch::Sender::new(State::Idle),
            input: RefCell::new(None),
            last_use: Cell::new(Instant::now()),
            failed: RefCell::default(),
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
        let share = self.unless_ending(self.running.clone().read_owned()).await?;
        if has_it(&share) {
            return Ok(share);
        }
        self.may_try(&model)?;
        drop(share);
        let mut all: OwnedRwLockWriteGuard<_> = self.unless_ending(self.running.clone().write_owned()).await?;
        if !has_it(&all) {
            self.may_try(&model)?; // it may have failed while this question waited
            self.stop_this(&mut all, "stopping").await;
            self.unless_ending(async {}).await?; // that may have taken long
            let start = Instant::now();
            self.say(format_args!("starting {}", model.name));
            self.becomes(State::Starting(model.name.clone()));
            let new = process::start(&self.root, &self.settings, model.clone(), self.quiet, &self.input).await.inspect_err(|problem| {
                self.becomes(State::Idle);
                self.say(format_args!("{} did not start: {problem}", model.name));
                let mut failed = self.failed.borrow_mut();
                failed.retain(|other| other.model != model && other.when.elapsed() < NEXT_TRY);
                failed.push(Failed { model: model.clone(), when: Instant::now(), problem: problem.clone() });
            })?;
            self.becomes(State::Ready(new.known()));
            self.say(format_args!("{} is ready after {:.1} s", new.model.name, start.elapsed().as_secs_f64()));
            *all = Some(new);
        }
        self.used();
        Ok(all.downgrade())
    }

    /// Not if this model failed to start a moment ago: then why it did.
    fn may_try(&self, model: &Model) -> Result<(), String> {
        let failed = self.failed.borrow();
        let Some(Failed { when, problem, .. }) = failed.iter().find(|failed| failed.model == *model) else { return Ok(()) };
        let ago = when.elapsed();
        if ago >= NEXT_TRY {
            return Ok(());
        }
        Err(format!("{problem} (that was {} s ago; the next try can be in {} s)", ago.as_secs(), (NEXT_TRY - ago).as_secs() + 1))
    }

    /// Waits for the lock, but not when the server ends: an engine for a question that waited would only be in the way then.
    async fn unless_ending<T>(&self, lock: impl Future<Output = T>) -> Result<T, String> {
        let mut state = self.state.subscribe();
        tokio::select! {
            biased;
            _ = state.wait_for(|state| matches!(state, State::Ending)) => Err("the server is ending".into()),
            lock = lock => Ok(lock),
        }
    }

    /// Ends the engine that runs, if there is one.
    async fn stop_this(&self, all: &mut Option<Running>, why: &str) {
        if let Some(old) = all.take() {
            self.say(format_args!("{why} {}", old.model.name));
            self.becomes(State::Stopping);
            old.end().await;
            self.becomes(State::Idle);
        }
    }

    fn becomes(&self, new: State) {
        self.state.send_if_modified(|state| {
            let goes_on = !matches!(state, State::Ending);
            if goes_on {
                *state = new;
            }
            goes_on
        });
    }

    fn say(&self, what: std::fmt::Arguments) {
        if !self.quiet {
            println!("{what}");
        }
    }

    /// Notes that somebody needs the engine now, which puts off its end.
    pub fn used(&self) {
        self.last_use.set(Instant::now());
    }

    /// The model that is ready, and how many tokens a conversation can have.
    pub fn now(&self) -> Option<(String, u64)> {
        self.ready(|r| (r.model.clone(), r.about.length))
    }

    /// Which parts of the model that is ready were prepared with older files of ours: "model", "text".
    pub fn old(&self) -> Vec<String> {
        self.ready(|r| r.about.old.clone()).unwrap_or_default()
    }

    /// The model with which an engine is just starting.
    pub fn starting(&self) -> Option<String> {
        if let State::Starting(model) = &*self.state.borrow() { Some(model.clone()) } else { None }
    }

    /// What the engine that runs says of itself and has done so far. Null if none is ready.
    pub fn stats(&self) -> Value {
        let about = |r: &Known| json!({"model": r.model, "engine": r.about.engine, "since_start": r.stats.lock().unwrap().say()});
        self.ready(about).unwrap_or_default()
    }

    /// Of the engine that is ready, unless it has died.
    fn ready<T>(&self, what: impl Fn(&Known) -> T) -> Option<T> {
        match &*self.state.borrow() {
            State::Ready(known) if !*known.ended.borrow() => Some(what(known)),
            _ => None,
        }
    }

    pub async fn stop_when_idle(self: Rc<Self>, idle: Duration) {
        loop {
            sleep(Duration::from_secs(1).min(idle.max(Duration::from_millis(100)))).await;
            if self.last_use.get().elapsed() < idle {
                continue;
            }
            let Ok(mut all) = self.running.try_write() else { continue }; // it is answering
            self.stop_this(&mut all, "nobody has asked for a while: stopping").await;
        }
    }

    /// Stops the engine once the answers that are being written are over.
    pub async fn stop(self: &Rc<Self>) {
        let mut all = self.running.clone().write_owned().await;
        let engine = self.clone();
        // In a task of its own: if the client leaves meanwhile, no other engine may start before this one has ended
        let _ = tokio::task::spawn_local(async move { engine.stop_this(&mut all, "asked to stop").await }).await;
    }

    /// Stops the engine at the server's own end: answers get a moment, but no more. Whoever still waits for an engine gets none.
    pub async fn end(self: &Rc<Self>) {
        self.becomes(State::Ending);
        if timeout(LAST_ANSWERS, self.running.write()).await.is_err() {
            println!("an answer was cut off");
            if let Some(input) = &*self.input.borrow() {
                let _ = input.send(None);
            }
        }
        self.stop().await;
    }
}
