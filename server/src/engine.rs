//! Starts and stops the engine. At most one runs at a time.
//!
//! Whoever wants an answer holds `Use`, a share of a lock, until the answer is over. Changing or stopping the model takes the whole lock,
//! so it waits until all answers are over. The lock is given in the order in which it was asked for: a question for another model gets its
//! turn, even if questions for this one keep coming.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, oneshot, watch};
use tokio::time::{Instant, sleep, timeout};

use crate::Problem;
use crate::models::Model;

const START: Duration = Duration::from_secs(600); // the first time, the engine is compiled
const STOP: Duration = Duration::from_secs(20);

/// An engine that runs.
pub struct Running {
    pub model: Model,
    pub port: u16,
    pub key: String, // made up for each engine, so that nobody gets past our own door
    ended: watch::Receiver<bool>,
    stop: Option<oneshot::Sender<()>>,
}

pub type Use = OwnedRwLockReadGuard<Option<Running>>;

pub struct Engine {
    root: PathBuf,
    settings: Vec<String>,
    running: Arc<RwLock<Option<Running>>>,
    last_use: Cell<Instant>,
}

impl Running {
    fn alive(&self) -> bool {
        !*self.ended.borrow()
    }

    /// Waits a moment for the engine to have ended, if nobody is at its door any more. Whether it has.
    pub async fn is_ending(&self) -> bool {
        timeout(Duration::from_secs(5), self.ended.clone().wait_for(|ended| *ended)).await.is_ok()
    }

    /// Asks the engine to end, and waits until its memory is free again.
    async fn end(mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        let _ = self.ended.wait_for(|ended| *ended).await;
    }
}

impl Engine {
    pub fn new(root: PathBuf, settings: Vec<String>) -> Rc<Engine> {
        Rc::new(Engine { root, settings, running: Arc::new(RwLock::new(None)), last_use: Cell::new(Instant::now()) })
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
        let port = free_port().await.map_err(|e| e.to_string())?;
        let key = new_key().map_err(|e| e.to_string())?;
        let exe = std::env::var_os("ENGINE_CMD")
            .map(PathBuf::from)
            .or_else(|| std::env::current_exe().ok())
            .unwrap_or_else(|| self.root.join("data/cargo/release/server"));
        let mut command = Command::new(&exe);
        command.args(["serve".as_ref(), model.file.as_os_str(), "--port".as_ref(), port.to_string().as_ref()]).args(&self.settings);
        command.env("PIXI_PROJECT_ROOT", &self.root);
        command.env("ENGINE_API_KEY", &key).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        command.process_group(0); // Ctrl+C is for us: we end the engine ourselves
        // SAFETY: only a system call, which is allowed between fork and exec
        unsafe {
            command.pre_exec(|| match libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) {
                0 => Ok(()), // should we be killed, the engine gets SIGTERM as well
                _ => Err(std::io::Error::last_os_error()),
            });
        }
        let mut child = command.spawn().map_err(|e| format!("{}: {e}", exe.display()))?;
        let said = Rc::new(RefCell::new(VecDeque::new()));
        let pipes: [Box<dyn AsyncRead + Unpin>; 2] = [Box::new(child.stdout.take().unwrap()), Box::new(child.stderr.take().unwrap())];
        let listeners = pipes.map(|pipe| tokio::task::spawn_local(listen(pipe, said.clone())));

        let (stop, asked) = oneshot::channel();
        let (tell, mut ended) = watch::channel(false);
        let name = model.name.clone();
        tokio::task::spawn_local(async move {
            tokio::select! {
                how = child.wait() => println!("the engine with {name} has ended by itself: {how:?}"),
                _ = asked => {
                    let pid = child.id().unwrap_or(0) as i32;
                    if pid > 0 {
                        // SAFETY: the child has not been waited for yet, so the number is still its own
                        unsafe { libc::kill(pid, libc::SIGTERM) };
                    }
                    if timeout(STOP, child.wait()).await.is_err() {
                        println!("the engine did not end; killing it");
                        let _ = Command::new("systemctl").args(["--user", "kill", "-s", "KILL", &format!("llm-{pid}")]).status().await;
                        let _ = child.kill().await;
                    }
                }
            }
            for listener in listeners {
                let _ = timeout(Duration::from_secs(1), listener).await; // its last words
            }
            let _ = tell.send(true);
        });
        let running = Running { model, port, key, ended: ended.clone(), stop: Some(stop) };
        let door = async {
            while TcpStream::connect(("127.0.0.1", port)).await.is_err() {
                sleep(Duration::from_millis(50)).await;
            }
        };
        tokio::select! {
            _ = door => Ok(running),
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

    /// The name of the model that is running, if the lock is free enough to say.
    pub fn now(&self) -> Option<String> {
        self.running.try_read().ok()?.as_ref().filter(|r| r.alive()).map(|r| r.model.name.clone())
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
        if timeout(Duration::from_secs(5), self.stop()).await.is_ok() {
            return;
        }
        // Still answering. The engine is told to end when we do (PR_SET_PDEATHSIG)
        println!("an answer was cut off");
    }
}

/// Passes on what the engine says, and remembers the last lines.
async fn listen(pipe: Box<dyn AsyncRead + Unpin>, said: Rc<RefCell<VecDeque<String>>>) {
    let mut lines = BufReader::new(pipe).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        println!("  {line}");
        let mut said = said.borrow_mut();
        said.push_back(line);
        if said.len() > 20 {
            said.pop_front();
        }
    }
}

async fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0)).await?.local_addr()?.port())
}

fn new_key() -> Result<String, Problem> {
    let mut bytes = [0u8; 32];
    std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut bytes)?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
