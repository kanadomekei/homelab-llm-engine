//! What programs made for OpenAI's API see. All HTTP is here; the engine gets the questions through a pipe (engine/).
//!
//!   GET  /v1/models              all models that are prepared and can start, whether they run or not
//!   POST /v1/chat/completions    text only, in one piece or as a stream (openai.rs)
//!   POST /v1/responses           the same in the form of OpenAI's newer API (responses.rs)
//!   POST /v1/messages            and of Anthropic's, which Claude Code speaks (messages.rs)
//!   GET  /stats                  what the running engine has in VRAM, and how quick it has been so far
//!   POST /unload                 stops the engine, to have the GPU for something else
//!   GET  /health                 also says which model is running, which one is just starting, and which parts of the running one were
//!                                prepared with older files of ours ("model", "text"): it works, but not as the code says now
//!
//! For our own chat in the terminal (chat/client.rs), which so need not start a second engine:
//!
//!   POST /load                   starts a model: {"model"}; returns "model", "length" and "thinking"
//!   POST /ask                    {"model", "question"}, a question as `Template::question` wants it; returns the engine's lines
//!
//! With ENGINE_API_KEY in the environment, everything but /health needs that key. Web pages from elsewhere are refused with or without one.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

use http_body_util::{BodyExt, Either, Full, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{CACHE_CONTROL, CONTENT_TYPE, HeaderMap, ORIGIN};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use super::openai::{self, Asked, Thoughts};
use super::{messages, responses};
use crate::engine::{Engine, Failure, Question, Said, Taken, Use};
use crate::prepare::models::{self, Model};

const LARGEST: usize = 8 << 20; // bytes of a request

type Answer = Response<Either<Full<Bytes>, Events>>;

pub struct Front {
    root: PathBuf,
    key: String,
    only: Option<Model>,  // then it answers all questions, whatever model they name
    thought: Option<u64>, // tokens to think at most, where a question does not say it
    thoughts: Rc<RefCell<Thoughts>>,
    ignored: RefCell<BTreeSet<String>>, // settings in requests, of which it was said that they are
    pub engine: Rc<Engine>,
}

fn refused(status: StatusCode, code: &str, message: impl Into<String>) -> Failure {
    Failure::new(status.as_u16(), code, message.into())
}

fn wrong(message: impl Into<String>) -> Failure {
    refused(StatusCode::BAD_REQUEST, "", message)
}

/// As OpenAI's API says it.
fn content(why: &Failure) -> Value {
    let kind = if why.status >= 500 { "server_error" } else { "invalid_request_error" };
    let code = if why.code.is_empty() { Value::Null } else { why.code.clone().into() };
    json!({"error": {"message": why.message, "type": kind, "code": code}})
}

fn status_of(why: &Failure) -> StatusCode {
    StatusCode::from_u16(why.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

impl Front {
    pub fn new(root: PathBuf, key: String, only: Option<Model>, thought: Option<u64>, settings: Vec<String>) -> Front {
        Front { engine: Engine::new(root.clone(), settings, false), root, key, only, thought, thoughts: Rc::default(), ignored: RefCell::default() }
    }

    pub async fn answer(self: Rc<Self>, request: Request<Incoming>) -> Result<Answer, std::convert::Infallible> {
        Ok(self.try_to(request).await.unwrap_or_else(|why| whole(status_of(&why), content(&why))))
    }

    async fn try_to(&self, request: Request<Incoming>) -> Result<Answer, Failure> {
        if request.headers().get_all(ORIGIN).iter().any(|origin| is_foreign(origin.as_bytes())) {
            return Err(refused(StatusCode::FORBIDDEN, "", "web pages from elsewhere may not use this server"));
        }
        let path = request.uri().path().to_string();
        if request.method() == Method::GET && path == "/health" {
            let (running, starting) = (self.engine.now().map(|now| now.0), self.engine.starting());
            let about = json!({"status": "ok", "running": running, "starting": starting, "prepared_with_older_files": self.engine.old()});
            return Ok(whole(StatusCode::OK, about));
        }
        if request.method() == Method::POST && path == "/v1/messages" {
            let answer = self.answer_messages(request).await;
            return Ok(answer.unwrap_or_else(|why| whole(status_of(&why), Api::Messages.failure(&why))));
        }
        self.allow(request.headers())?;
        match (request.method(), path.as_str()) {
            (&Method::GET, "/v1/models") => {
                let (now, length) = self.engine.now().unwrap_or_default();
                let about = |m: &Model| {
                    let mut one = json!({"id": m.name, "object": "model", "created": 0, "owned_by": "skiff"});
                    if m.name == now {
                        one["max_model_len"] = length.into();
                    }
                    one
                };
                let all: Vec<_> = self.models()?.iter().map(about).collect();
                Ok(whole(StatusCode::OK, json!({"object": "list", "data": all})))
            }
            (&Method::POST, "/v1/chat/completions") => self.chat(body_of(request).await?, Api::Chat).await,
            (&Method::POST, "/v1/responses") => self.chat(body_of(request).await?, Api::Responses).await,
            (&Method::GET, "/stats") => Ok(whole(StatusCode::OK, json!({"running": self.engine.stats()}))),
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

    fn models(&self) -> Result<Vec<Model>, Failure> {
        if let Some(only) = &self.only {
            return Ok(vec![only.clone()]);
        }
        models::ready(&self.root).map_err(|e| refused(StatusCode::INTERNAL_SERVER_ERROR, "", e.to_string()))
    }

    async fn answer_messages(&self, request: Request<Incoming>) -> Result<Answer, Failure> {
        self.allow(request.headers())?;
        self.chat(body_of(request).await?, Api::Messages).await
    }

    fn allow(&self, head: &HeaderMap) -> Result<(), Failure> {
        let given = |name: &str| head.get(name).map_or(&b""[..], |v| v.as_bytes());
        let bearer = same(given("authorization"), format!("Bearer {}", self.key).as_bytes());
        if self.key.is_empty() || bearer || same(given("x-api-key"), self.key.as_bytes()) {
            return Ok(());
        }
        Err(refused(StatusCode::UNAUTHORIZED, "invalid_api_key", "wrong or missing API key"))
    }

    async fn start(&self, model: Model) -> Result<Use, Failure> {
        let engine = self.engine.clone().with(model).await;
        engine.map_err(|e| refused(StatusCode::SERVICE_UNAVAILABLE, "", format!("the engine did not start: {e}")))
    }

    /// Waits until the engine has begun to answer. If the client leaves meanwhile, hyper drops all this, and so the question.
    async fn begin(&self, model: Model, question: &Value) -> Result<(Question, Use, usize), Failure> {
        let mut question = question.clone();
        if question.is_object() && question["thought"].is_null() {
            question["thought"] = self.thought.into();
        }
        loop {
            let engine = self.start(model.clone()).await?;
            let taken = engine.as_ref().expect("whoever has a share has an engine").ask(&question).await;
            self.engine.used();
            return match taken {
                Taken::Begun { question, forgotten } => Ok((question, engine, forgotten)),
                Taken::Failed(why) => Err(why),
                Taken::Ended { asked: false } => continue, // it died before it got the question: another one is started
                Taken::Ended { asked: true } => Err(Failure::ended()),
            };
        }
    }

    async fn chat(&self, body: Value, api: Api) -> Result<Answer, Failure> {
        let model = self.wanted(&body["model"])?;
        let chat = match api {
            Api::Chat => Ok(body.clone()),
            Api::Responses => responses::as_chat(&body),
            Api::Messages => messages::as_chat(&body),
        };
        let asked = Asked::new(&chat.map_err(wrong)?, &self.thoughts.borrow()).map_err(wrong)?;
        if let Some(names) = new_names(&body, api.read(), &mut self.ignored.borrow_mut()) {
            println!("ignored in a request, as this server does not know it: {names}");
        }
        let mut answer = openai::Answer::new(&model.name, &asked);
        let (question, engine, _) = self.begin(model, &asked.question).await?;
        let mut writing = Writing { question, _engine: engine, engines: self.engine.clone(), thoughts: self.thoughts.clone(), stopped: false };
        if asked.stream {
            let (to, events) = unbounded_channel();
            let shape = match api {
                Api::Chat => Shape::Chat,
                Api::Responses => Shape::Responses(responses::Stream::new(&body)),
                Api::Messages => Shape::Messages(messages::Stream::default()),
            };
            tokio::task::spawn_local(async move { writing.stream(answer, shape, to).await });
            return Ok(new_answer(StatusCode::OK, "text/event-stream; charset=utf-8", Either::Right(Events(events))));
        }
        while !writing.next(&mut answer).await?.1 {}
        let chat = answer.whole();
        Ok(whole(
            StatusCode::OK,
            match api {
                Api::Chat => chat,
                Api::Responses => responses::whole(&chat, &body),
                Api::Messages => messages::whole(&chat),
            },
        ))
    }

    /// The engine's own words, for a program of ours.
    async fn ask(&self, body: Value) -> Result<Answer, Failure> {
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

    fn wanted(&self, name: &Value) -> Result<Model, Failure> {
        let name = name.as_str().unwrap_or("");
        if let Some(only) = &self.only {
            return Ok(only.clone());
        }
        let all = self.models()?;
        if let Some(model) = models::find(&all, name) {
            return Ok(model.clone());
        }
        // such as after a new version of MAX: then it must be prepared again
        let others = models::all_gguf(&self.root).unwrap_or_default();
        let before = models::prepared_before(&self.root, &others);
        let meant = models::find(&before, name).or_else(|| models::find(&others, name));
        if let Some(problem) = meant.and_then(|m| models::problem(&self.root, m)) {
            return Err(refused(StatusCode::BAD_REQUEST, "model_not_ready", problem)); // no 503: programs would ask again and again
        }
        let names = |all: &[Model]| all.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", ");
        let like: Vec<_> = others.into_iter().filter(|m| m.is_like(name)).collect();
        let message = match (like.len(), all.len()) {
            (0, 0) => format!("there is no model \"{name}\", and none that can start"),
            (0, _) => format!("there is no model \"{name}\"; there are: {}", names(&all)),
            _ => format!("more than one model has \"{name}\" in its name: {}", names(&like)),
        };
        Err(refused(StatusCode::NOT_FOUND, "model_not_found", message))
    }
}

/// The forms in which programs ask and get their answers.
#[derive(Clone, Copy)]
enum Api {
    Chat,
    Responses,
    Messages,
}

impl Api {
    /// The settings that are read.
    fn read(self) -> &'static [&'static str] {
        match self {
            Api::Chat => openai::READ,
            Api::Responses => responses::READ,
            Api::Messages => messages::READ,
        }
    }

    fn failure(self, why: &Failure) -> Value {
        match self {
            Api::Messages => messages::failure(why.status, &why.message),
            _ => content(why),
        }
    }
}

/// The form of a stream, and what must be known of its beginning.
enum Shape {
    Chat,
    Responses(responses::Stream),
    Messages(messages::Stream),
}

impl Shape {
    /// A part of openai.rs' stream as events.
    fn events(&mut self, part: &Value) -> String {
        match self {
            Shape::Chat => format!("data: {part}\n\n"),
            Shape::Responses(stream) => named(&stream.add(part)),
            Shape::Messages(stream) => named(&stream.add(part)),
        }
    }

    /// No program should take what it has for a whole answer: in the chat API, there is then no [DONE].
    fn failure(&mut self, why: &Failure) -> String {
        match self {
            Shape::Chat => format!("data: {}\n\n", content(why)),
            Shape::Responses(stream) => named(&[stream.fail(&why.message)]),
            Shape::Messages(_) => named(&[Api::Messages.failure(why)]),
        }
    }

    fn end(&self) -> Option<String> {
        matches!(self, Shape::Chat).then(|| "data: [DONE]\n\n".into())
    }
}

/// Events that say in their first line what they are.
fn named(events: &[Value]) -> String {
    events.iter().map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap_or(""))).collect()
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
    async fn next(&mut self, answer: &mut openai::Answer) -> Result<(Vec<Value>, bool), Failure> {
        let said = self.question.said.recv().await.ok_or_else(Failure::ended)?;
        self.engines.used(); // the time without questions begins when an answer is over
        Ok(match said {
            Said::Failed(why) => return Err(why),
            Said::End(end) => (answer.end(&end, &mut self.thoughts.borrow_mut()), true),
            piece => {
                let new = answer.add(piece);
                if answer.is_enough() && !self.stopped {
                    self.question.stop();
                    self.stopped = true;
                }
                (new, false)
            }
        })
    }

    /// Passes the answer on as it is written. A client that reads slowly holds up nobody.
    async fn stream(mut self, mut answer: openai::Answer, mut shape: Shape, to: UnboundedSender<Option<String>>) {
        let _ = to.send(Some(shape.events(&answer.begin())));
        loop {
            let next = tokio::select! {
                next = self.next(&mut answer) => next,
                _ = to.closed() => return,
            };
            match next {
                Ok((parts, over)) => {
                    for part in parts {
                        let _ = to.send(Some(shape.events(&part)));
                    }
                    if !over {
                        continue;
                    }
                    if let Some(end) = shape.end() {
                        let _ = to.send(Some(end));
                    }
                }
                Err(why) => {
                    let _ = to.send(Some(shape.failure(&why)));
                }
            }
            let _ = to.send(None);
            return;
        }
    }
}

/// The settings of a request that nobody reads, if they were not among the `known` before. Only their names: a value can be private.
fn new_names(body: &Value, read: &[&str], known: &mut BTreeSet<String>) -> Option<String> {
    const MOST: usize = 100; // a program could send new ones for ever
    let mut new = vec![];
    for (name, _) in body.as_object()?.iter().filter(|(name, value)| !value.is_null() && !read.contains(&name.as_str())) {
        let name: String = name.chars().take(60).collect();
        if known.len() < MOST && known.insert(name.clone()) {
            new.push(format!("{name:?}")); // whatever is in it, it stays one line
        }
    }
    (!new.is_empty()).then(|| new.join(", "))
}

/// What was sent, which must be a JSON object.
async fn body_of(request: Request<Incoming>) -> Result<Value, Failure> {
    // A web page may send other types to this PC without the browser asking first
    let kind = request.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    if !kind.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json") {
        return Err(refused(StatusCode::UNSUPPORTED_MEDIA_TYPE, "", "the request must be application/json"));
    }
    let body = Limited::new(request.into_body(), LARGEST).collect().await;
    let body = body.map_err(|_| refused(StatusCode::PAYLOAD_TOO_LARGE, "", format!("a request can have {LARGEST} bytes")))?.to_bytes();
    let body: Value = serde_json::from_slice(&body).map_err(|_| wrong("the request is not JSON"))?;
    if body.is_object() { Ok(body) } else { Err(wrong("the request must be a JSON object")) }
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
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::{is_foreign, messages, new_names, openai, responses, same};

    #[test]
    fn what_is_ignored_is_said_once() {
        let known = &mut BTreeSet::new();
        let body = json!({"messages": [], "logit_bias": {"5": 1}, "user": "a private name", "seed": 1, "logprobs": null});
        assert_eq!(new_names(&body, openai::READ, known).unwrap(), r#""logit_bias", "user""#);
        assert_eq!(new_names(&body, openai::READ, known), None);
        assert_eq!(new_names(&json!({"a\nb": 1, "user": 2}), openai::READ, known).unwrap(), r#""a\nb""#);
        for i in 0..200 {
            new_names(&json!({format!("x{i}"): 1}), openai::READ, known);
        }
        assert_eq!(known.len(), 100);
    }

    /// Else the server would say of a setting that it is ignored, although it is not.
    #[test]
    fn all_settings_that_are_read_are_known() {
        for (code, read) in [
            (include_str!("openai.rs"), openai::READ),
            (include_str!("responses.rs"), responses::READ),
            (include_str!("messages.rs"), messages::READ),
        ] {
            let code = code.split("#[cfg(test)]").next().unwrap();
            let names = ["body[\"", "(body, \"", " or(\""].into_iter().flat_map(|before| code.split(before).skip(1));
            let names: BTreeSet<_> = names.filter_map(|rest| rest.split('"').next()).filter(|name| *name != "functions").collect(); // refused
            assert_eq!(names, read.iter().copied().filter(|name| *name != "model" || names.contains(name)).collect());
        }
    }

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
