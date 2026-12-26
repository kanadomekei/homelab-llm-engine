//! Asks an engine: the one of the server, if that runs on this PC, or else one of our own. Two engines would not fit into the GPU.

use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::client::conn::http1;
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HOST};
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;
use tokio::time::timeout;

use crate::engine::{About, Engine, Question, Said, Taken, Use};
use crate::models::{self, Model};
use crate::{Problem, cli};

pub struct Client {
    pub about: About,
    model: Model,
    way: Way,
}

enum Way {
    Own(Rc<Engine>),
    Server(Server),
}

/// Why there is no answer: OpenAI's code, or "", and words.
pub struct Failure {
    pub code: String,
    pub message: String,
}

fn failure(message: impl ToString) -> Failure {
    Failure { code: String::new(), message: message.to_string() }
}

/// An answer that is being written. Dropped before its end, it tells the engine that nobody waits any more.
pub enum Reply {
    Own { question: Question, _share: Use },
    Server(Lines),
}

impl Client {
    /// `settings`: for an engine of our own.
    pub async fn new(root: &Path, name: &str, port: u16, mut settings: Vec<String>) -> Result<Client, Problem> {
        let server = Server { port, key: std::env::var("ENGINE_API_KEY").unwrap_or_default() };
        let model = models::find_file(root, name)?;
        if std::env::var_os("ENGINE_CMD").is_none() {
            cli::get_ready(root, name)?; // now, as it says much that is not for whoever chats
        }
        let running = server.running().await;
        if let Some(running) = running {
            if !settings.is_empty() {
                if let Some(other) = running.as_str() {
                    return Err(format!("{} is for a new engine, but the server on port {port} has {other} in the GPU", settings[0]).into());
                }
            } else {
                println!("asking the server on port {port}");
                let about = server.load(&model.name).await.map_err(|e| e.message)?;
                return Ok(Client { about, model, way: Way::Server(server) });
            }
        }
        if !settings.iter().any(|s| s == "--disk") {
            settings.extend(["--disk", "off"].map(String::from)); // only programs come back with a conversation from before
        }
        let engine = Engine::new(root.into(), settings, true);
        let share = engine.clone().with(model.clone()).await?;
        let about = share.as_ref().ok_or("the engine has ended")?.about.clone();
        Ok(Client { about, model, way: Way::Own(engine) })
    }

    /// Waits until the answer begins. Returns also how many of the oldest questions were left out. `question`: see `Template::question`.
    pub async fn ask(&self, question: &Value) -> Result<(Reply, usize), Failure> {
        let ended = || failure("the engine ended before its answer");
        match &self.way {
            Way::Own(engine) => {
                let share = engine.clone().with(self.model.clone()).await.map_err(failure)?;
                let taken = share.as_ref().ok_or_else(ended)?.ask(question).await;
                match taken {
                    Taken::Begun { question, forgotten } => Ok((Reply::Own { question, _share: share }, forgotten)),
                    Taken::Failed { code, message, .. } => Err(Failure { code, message }),
                    Taken::Ended { .. } => Err(ended()),
                }
            }
            Way::Server(server) => {
                let mut lines = server.post("/ask", &json!({"model": self.model.name, "question": question})).await?;
                match lines.next().await {
                    Some(Said::Begin { forgotten }) => Ok((Reply::Server(lines), forgotten)),
                    _ => Err(ended()),
                }
            }
        }
    }

    pub async fn end(self) {
        if let Way::Own(engine) = self.way {
            engine.end().await;
        }
    }
}

impl Reply {
    /// None: the engine has ended before the answer did.
    pub async fn next(&mut self) -> Option<Said> {
        match self {
            Reply::Own { question, .. } => question.said.recv().await,
            Reply::Server(lines) => lines.next().await,
        }
    }

    /// Ends the answer here. Returns whether its last words are still to come; else the reply can only be dropped.
    pub fn stop(&self) -> bool {
        match self {
            Reply::Own { question, .. } => {
                question.stop();
                true
            }
            Reply::Server(_) => false,
        }
    }
}

/// The server of front.rs, on this PC.
struct Server {
    port: u16,
    key: String,
}

/// A connection, which closes when nobody holds it any more.
struct Open(JoinHandle<()>);

impl Drop for Open {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The body of an answer.
pub struct Lines {
    body: Incoming,
    got: Vec<u8>, // what came after the last whole line
    _open: Open,
}

impl Lines {
    async fn next(&mut self) -> Option<Said> {
        loop {
            if let Some(end) = self.got.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = self.got.drain(..=end).collect();
                return Said::parse(str::from_utf8(&line[..end]).ok()?);
            }
            if let Ok(more) = self.body.frame().await?.ok()?.into_data() {
                self.got.extend_from_slice(&more);
            }
        }
    }

    async fn all(self) -> Vec<u8> {
        let Lines { body, _open, .. } = self;
        body.collect().await.map(|all| all.to_bytes().to_vec()).unwrap_or_default()
    }
}

impl Server {
    /// Which model it has in the GPU, or null. None: our server is not there.
    async fn running(&self) -> Option<Value> {
        let ask = async {
            let (_, answer) = self.send("GET", "/health", String::new()).await.ok()?;
            serde_json::from_slice::<Value>(&answer.all().await).ok()?.get("running").cloned()
        };
        timeout(Duration::from_secs(2), ask).await.ok().flatten()
    }

    async fn load(&self, model: &str) -> Result<About, Failure> {
        let answer = self.post("/load", &json!({"model": model})).await?;
        let answer = String::from_utf8_lossy(&answer.all().await).into_owned();
        let has: Value = serde_json::from_str(&answer).map_err(failure)?;
        if has["model"] != model {
            return Err(failure(format!("the server on port {} is only for {}", self.port, has["model"])));
        }
        About::parse(&answer).ok_or_else(|| failure("the server is from another version"))
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Lines, Failure> {
        let (good, answer) = self.send("POST", path, body.to_string()).await.map_err(failure)?;
        if good {
            return Ok(answer);
        }
        let why: Value = serde_json::from_slice(&answer.all().await).unwrap_or_default();
        let text = |name: &str| why["error"][name].as_str().unwrap_or("").to_string();
        Err(Failure { code: text("code"), message: format!("the server on port {}: {}", self.port, text("message")) })
    }

    async fn send(&self, method: &str, path: &str, body: String) -> Result<(bool, Lines), Problem> {
        let socket = TcpStream::connect(("127.0.0.1", self.port)).await?;
        let (mut to, connection) = http1::handshake(TokioIo::new(socket)).await?;
        let open = Open(tokio::task::spawn_local(async move {
            let _ = connection.await;
        }));
        let mut request = Request::builder().method(method).uri(path).header(HOST, "localhost").header(CONTENT_TYPE, "application/json");
        if !self.key.is_empty() {
            request = request.header(AUTHORIZATION, format!("Bearer {}", self.key));
        }
        let answer: Response<Incoming> = to.send_request(request.body(Full::<Bytes>::from(body))?).await?;
        Ok((answer.status().is_success(), Lines { body: answer.into_body(), got: vec![], _open: open }))
    }
}
