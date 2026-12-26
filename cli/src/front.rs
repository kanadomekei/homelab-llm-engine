//! What programs made for OpenAI's API see. All HTTP is here; the engine gets the questions through a pipe (engine.rs).
//!
//!   GET  /v1/models              all prepared models, whether they run or not
//!   POST /v1/chat/completions    text only, in one piece or as a stream (openai.rs)
//!   POST /unload                 stops the engine, to have the GPU for something else
//!   GET  /health                 also says which model is running
//!
//! For our own chat in the terminal (client.rs), which so need not start a second engine:
//!
//!   POST /load                   starts a model: {"model"}; returns "model", "length" and "thinking"
//!   POST /ask                    {"model", "question"}, a question as `Template::question` wants it; returns the engine's lines
//!
//! With ENGINE_API_KEY in the environment, everything but /health needs that key. Web pages from elsewhere are refused with or without one.

use std::cell::RefCell;
use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

use http_body_util::{BodyExt, Either, Full, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, HeaderMap, ORIGIN};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::engine::{Engine, Question, Said, Taken, Use};
use crate::models::{self, Model};
use crate::openai::{self, Asked, Thoughts};

const LARGEST: usize = 8 << 20; // bytes of a request

type Answer = Response<Either<Full<Bytes>, Events>>;

pub struct Front {
    root: PathBuf,
    key: String,
    only: Option<Model>, // then it answers all questions, whatever model they name
    thoughts: Rc<RefCell<Thoughts>>,
    pub engine: Rc<Engine>,
}

struct Refused(StatusCode, String, String);

fn refused(status: StatusCode, code: &str, message: impl Into<String>) -> Refused {
    Refused(status, code.into(), message.into())
}

impl Refused {
    fn wrong(message: impl Into<String>) -> Refused {
        refused(StatusCode::BAD_REQUEST, "", message)
    }

    fn content(&self) -> Value {
        let kind = if self.0.is_server_error() { "server_error" } else { "invalid_request_error" };
        let code = if self.1.is_empty() { Value::Null } else { self.1.clone().into() };
        json!({"error": {"message": self.2, "type": kind, "code": code}})
    }
}

/// The engine has ended in the middle of an answer.
fn ended() -> Refused {
    refused(StatusCode::BAD_GATEWAY, "", "the engine ended before its answer")
}

fn failed(status: u16, code: &str, message: String) -> Refused {
    refused(StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), code, message)
}

impl Front {
    pub fn new(root: PathBuf, key: String, only: Option<Model>, settings: Vec<String>) -> Front {
        Front { engine: Engine::new(root.clone(), settings, false), root, key, only, thoughts: Rc::default() }
    }

    pub async fn answer(self: Rc<Self>, request: Request<Incoming>) -> Result<Answer, std::convert::Infallible> {
        Ok(self.try_to(request).await.unwrap_or_else(|refused| whole(refused.0, refused.content())))
    }

    async fn try_to(&self, request: Request<Incoming>) -> Result<Answer, Refused> {
        if request.headers().get_all(ORIGIN).iter().any(|origin| is_foreign(origin.as_bytes())) {
            return Err(refused(StatusCode::FORBIDDEN, "", "web pages from elsewhere may not use this server"));
        }
        let path = request.uri().path().to_string();
        if request.method() == Method::GET && path == "/health" {
            return Ok(whole(StatusCode::OK, json!({"status": "ok", "running": self.engine.now().map(|now| now.0)})));
        }
        self.allow(request.headers())?;
        match (request.method(), path.as_str()) {
            (&Method::GET, "/v1/models") => {
                let (now, length) = self.engine.now().unwrap_or_default();
                let about = |m: &Model| {
                    let mut one = json!({"id": m.name, "object": "model", "created": 0, "owned_by": "homelab-llm-engine"});
                    if m.name == now {
                        one["max_model_len"] = length.into();
                    }
                    one
                };
                let all: Vec<_> = self.models()?.iter().map(about).collect();
                Ok(whole(StatusCode::OK, json!({"object": "list", "data": all})))
            }
            (&Method::POST, "/v1/chat/completions") => self.chat(body_of(request).await?).await,
            (&Method::POST, "/load") => {
                let engine = self.start(self.wanted(&body_of(request).await?["model"])?).await?;
                let running = engine.as_ref().expect("whoever has a share has an engine");
                let about = &running.about;
                Ok(whole(StatusCode::OK, json!({"model": running.model.name, "length": about.length, "thinking": about.thinking})))
            }
            (&Method::POST, "/ask") => self.ask(body_of(request).await?).await,
            (&Method::POST, "/unload") => {
                self.engine.stop().await;
                Ok(whole(StatusCode::OK, json!({"status": "ok"})))
            }
            _ => Err(refused(StatusCode::NOT_FOUND, "", "there is nothing here")),
        }
    }

    fn models(&self) -> Result<Vec<Model>, Refused> {
        if let Some(only) = &self.only {
            return Ok(vec![only.clone()]);
        }
        models::ready(&self.root).map_err(|e| refused(StatusCode::INTERNAL_SERVER_ERROR, "", e.to_string()))
    }

    fn allow(&self, head: &HeaderMap) -> Result<(), Refused> {
        let given = head.get(AUTHORIZATION).map_or(&b""[..], |v| v.as_bytes());
        if self.key.is_empty() || same(given, format!("Bearer {}", self.key).as_bytes()) {
            return Ok(());
        }
        Err(refused(StatusCode::UNAUTHORIZED, "invalid_api_key", "wrong or missing API key"))
    }

    async fn start(&self, model: Model) -> Result<Use, Refused> {
        let engine = self.engine.clone().with(model).await;
        engine.map_err(|e| refused(StatusCode::SERVICE_UNAVAILABLE, "", format!("the engine did not start: {e}")))
    }

    /// Waits until the engine has begun to answer. If the client leaves meanwhile, hyper drops all this, and so the question.
    async fn begin(&self, model: Model, question: &Value) -> Result<(Question, Use, usize), Refused> {
        loop {
            let engine = self.start(model.clone()).await?;
            let taken = engine.as_ref().expect("whoever has a share has an engine").ask(question).await;
            self.engine.used();
            return match taken {
                Taken::Begun { question, forgotten } => Ok((question, engine, forgotten)),
                Taken::Failed { status, code, message } => Err(failed(status, &code, message)),
                Taken::Ended { asked: false } => continue, // it died before it got the question: another one is started
                Taken::Ended { asked: true } => Err(ended()),
            };
        }
    }

    async fn chat(&self, body: Value) -> Result<Answer, Refused> {
        let model = self.wanted(&body["model"])?;
        let asked = Asked::new(&body, &self.thoughts.borrow()).map_err(Refused::wrong)?;
        let mut answer = openai::Answer::new(&model.name, &asked);
        let (question, engine, _) = self.begin(model, &asked.question).await?;
        let mut writing = Writing { question, _engine: engine, engines: self.engine.clone(), thoughts: self.thoughts.clone(), stopped: false };
        if asked.stream {
            let (to, events) = unbounded_channel();
            tokio::task::spawn_local(async move { writing.stream(answer, to).await });
            return Ok(new_answer(StatusCode::OK, "text/event-stream; charset=utf-8", Either::Right(Events(events))));
        }
        while !writing.next(&mut answer).await?.1 {}
        Ok(whole(StatusCode::OK, answer.whole()))
    }

    /// The engine's own words, for a program of ours.
    async fn ask(&self, body: Value) -> Result<Answer, Refused> {
        let model = self.wanted(&body["model"])?;
        let (mut question, engine, forgotten) = self.begin(model, &body["question"]).await?;
        let (to, events) = unbounded_channel();
        let engines = self.engine.clone();
        tokio::task::spawn_local(async move {
            let _engine = engine;
            let mut next = Some(Said::Begin { forgotten });
            while let Some(said) = next {
                engines.used();
                if to.send(Some(said.line() + "\n")).is_err() {
                    return;
                }
                if said.is_last() {
                    let _ = to.send(None);
                    return;
                }
                next = tokio::select! {
                    said = question.said.recv() => said,
                    _ = to.closed() => return,
                };
            }
        });
        Ok(new_answer(StatusCode::OK, "text/plain; charset=utf-8", Either::Right(Events(events))))
    }

    fn wanted(&self, name: &Value) -> Result<Model, Refused> {
        let name = name.as_str().unwrap_or("");
        if let Some(only) = &self.only {
            return Ok(only.clone());
        }
        let all = self.models()?;
        models::find(&all, name).cloned().ok_or_else(|| {
            let names: Vec<_> = all.iter().map(|m| m.name.as_str()).collect();
            let message = format!("there is no model \"{name}\", or more than one; there are: {}", names.join(", "));
            refused(StatusCode::NOT_FOUND, "model_not_found", message)
        })
    }
}

/// An answer on its way from the engine to a client. Until it is over the engine keeps its model, and if it is dropped before, the engine
/// stops writing.
struct Writing {
    question: Question,
    _engine: Use,
    engines: Rc<Engine>,
    thoughts: Rc<RefCell<Thoughts>>,
    stopped: bool, // the engine knows that it is enough
}

impl Writing {
    /// The next parts of a stream, and whether the answer is over.
    async fn next(&mut self, answer: &mut openai::Answer) -> Result<(Vec<Value>, bool), Refused> {
        let said = self.question.said.recv().await.ok_or_else(ended)?;
        self.engines.used(); // the time without questions begins when an answer is over
        Ok(match said {
            Said::Failed { status, code, message } => return Err(failed(status, &code, message)),
            Said::End(end) => (answer.end(&end, &mut self.thoughts.borrow_mut()), true),
            piece => {
                let new = answer.add(piece);
                if answer.is_enough() && !self.stopped {
                    self.question.stop();
                    self.stopped = true;
                }
                (new.into_iter().collect(), false)
            }
        })
    }

    /// Passes the answer on as it is written. A client that reads slowly holds up nobody.
    async fn stream(mut self, mut answer: openai::Answer, to: UnboundedSender<Option<String>>) {
        let event = |content: &dyn std::fmt::Display| Some(format!("data: {content}\n\n"));
        let _ = to.send(event(&answer.begin()));
        loop {
            let next = tokio::select! {
                next = self.next(&mut answer) => next,
                _ = to.closed() => return,
            };
            match next {
                Ok((parts, over)) => {
                    for part in parts {
                        let _ = to.send(event(&part));
                    }
                    if !over {
                        continue;
                    }
                    let _ = to.send(event(&"[DONE]"));
                }
                Err(why) => {
                    let _ = to.send(event(&why.content())); // and no [DONE]: nobody should take it for a whole answer
                }
            }
            let _ = to.send(None);
            return;
        }
    }
}

/// What was sent, which must be a JSON object.
async fn body_of(request: Request<Incoming>) -> Result<Value, Refused> {
    // A web page may send other types to this PC without the browser asking first
    let kind = request.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    if !kind.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json") {
        return Err(refused(StatusCode::UNSUPPORTED_MEDIA_TYPE, "", "the request must be application/json"));
    }
    let body = Limited::new(request.into_body(), LARGEST).collect().await;
    let body = body.map_err(|_| refused(StatusCode::PAYLOAD_TOO_LARGE, "", format!("a request can have {LARGEST} bytes")))?.to_bytes();
    let body: Value = serde_json::from_slice(&body).map_err(|_| Refused::wrong("the request is not JSON"))?;
    if body.is_object() { Ok(body) } else { Err(Refused::wrong("the request must be a JSON object")) }
}

/// The body of a stream. `None` is its right end; without one the engine has died, and the client must hear of it.
pub struct Events(UnboundedReceiver<Option<String>>);

impl Body for Events {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(mut self: Pin<&mut Self>, turn: &mut Context) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        self.0.poll_recv(turn).map(|next| match next {
            Some(Some(text)) => Some(Ok(Frame::data(text.into()))),
            Some(None) => None,
            None => Some(Err(std::io::Error::other("the engine ended"))),
        })
    }
}

fn new_answer(status: StatusCode, kind: &str, body: Either<Full<Bytes>, Events>) -> Answer {
    let out = Response::builder().status(status).header(CONTENT_TYPE, kind).header(CACHE_CONTROL, "no-cache");
    out.body(body).expect("nothing in it can be wrong")
}

fn whole(status: StatusCode, content: Value) -> Answer {
    new_answer(status, "application/json", Either::Left(Full::new(content.to_string().into())))
}

/// Whether a browser sends this for a web page that is not from this PC. Such a page could stop the engine, or even ask it, if its name was
/// made to lead here. Other programs send no origin, or one that is not http.
fn is_foreign(origin: &[u8]) -> bool {
    let Ok(origin) = str::from_utf8(origin) else { return true };
    let Some(place) = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://")) else { return origin == "null" };
    let name = place.rsplit_once(':').filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit())).map_or(place, |(name, _)| name);
    !["localhost", "127.0.0.1", "[::1]"].contains(&name)
}

/// Always takes as long, so that the time says nothing about the key.
fn same(a: &[u8], b: &[u8]) -> bool {
    let wrong = a.iter().enumerate().fold(a.len() ^ b.len(), |wrong, (i, x)| wrong | usize::from(x ^ b[i % b.len()]));
    wrong == 0
}

#[cfg(test)]
mod tests {
    use super::{is_foreign, same};

    #[test]
    fn pages_from_elsewhere_are_known() {
        for ours in ["http://localhost", "http://localhost:3000", "https://127.0.0.1:8090", "http://[::1]:80", "http://[::1]", "app://chat"] {
            assert!(!is_foreign(ours.as_bytes()), "{ours}");
        }
        for other in ["https://example.com", "http://example.com:8090", "http://localhost.example.com", "http://127.0.0.1.example.com:80", "null"] {
            assert!(is_foreign(other.as_bytes()), "{other}");
        }
    }

    #[test]
    fn only_the_whole_key_is_right() {
        assert!(same(b"Bearer abc", b"Bearer abc"));
        for wrong in ["", "Bearer ab", "Bearer abd", "Bearer abcBearer abc"] {
            assert!(!same(wrong.as_bytes(), b"Bearer abc"), "{wrong}");
        }
    }
}
