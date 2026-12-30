//! Starts and stops the engine. At most one runs at a time.
//!
//! Whoever wants an answer holds `Use`, a share of a lock, until the answer is over. Changing or stopping the model takes the whole lock,
//! so it waits until all answers are over. The lock is given in the order in which it was asked for: a question for another model gets its
//! turn, even if questions for this one keep coming.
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
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, oneshot};
use tokio::time::{Instant, sleep, timeout};

use crate::prepare::models::Model;
pub use lines::{End, Failure, Said};
use running::Input;
pub use running::{About, Question, Running, Taken};

const LAST_ANSWERS: Duration = Duration::from_secs(5); // when the server itself ends

pub type Use = OwnedRwLockReadGuard<Option<Running>>;

pub struct Engine {
    root: PathBuf,
    settings: Vec<String>,
    quiet: bool, // says only what happens until an engine is ready
    running: Arc<RwLock<Option<Running>>>,
    input: RefCell<Option<Input>>, // of the one that runs, also for those without the lock
    last_use: Cell<Instant>,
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
            let new = process::start(&self.root, &self.settings, model.clone(), self.quiet, &self.input)
                .await
                .inspect_err(|problem| self.say(format_args!("{} did not start: {problem}", model.name)))?;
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

    /// Notes that somebody needs the engine now, which puts off its end.
    pub fn used(&self) {
        self.last_use.set(Instant::now());
    }

    /// The model that is running, and how many tokens a conversation can have, if the lock is free enough to say.
    pub fn now(&self) -> Option<(String, u64)> {
        self.running.try_read().ok()?.as_ref().filter(|r| r.alive()).map(|r| (r.model.name.clone(), r.about.length))
    }

    /// What the engine that runs says of itself and has done so far. Null if there is none, or if another one is just starting.
    pub fn stats(&self) -> Value {
        let share = self.running.try_read().ok();
        share.as_ref().and_then(|all| all.as_ref()).filter(|r| r.alive()).map_or(Value::Null, |r| {
            let (engine, so_far) = (&r.about.engine, r.stats.lock().unwrap().say());
            json!({"model": r.model.name, "engine": engine, "since_start": so_far})
        })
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
