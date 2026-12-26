//! What programs made for OpenAI's API see. All HTTP is here; the engine gets the questions through a pipe (engine.rs).
//!
//!   GET  /v1/models              all prepared models, whether they run or not
//!   POST /v1/chat/completions    text only, in one piece or as a stream
//!   POST /unload                 stops the engine, to have the GPU for something else
//!   GET  /health                 also says which model is running
//!
//! With ENGINE_API_KEY in the environment, everything but /health needs that key.

use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

use http_body_util::{BodyExt, Either, Full, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming};
use hyper::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, HeaderMap};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::engine::{Engine, Question, Said, Use};
use crate::models::{self, Model};

const LARGEST: usize = 8 << 20; // bytes of a request

type Answer = Response<Either<Full<Bytes>, Events>>;

pub struct Front {
    root: PathBuf,
    key: String,
    only: Option<Model>, // then it answers all questions, whatever model they name
    pub engine: Rc<Engine>,
}

struct Refused(StatusCode, &'static str, String);

fn refused(status: StatusCode, code: &'static str, message: impl Into<String>) -> Refused {
    Refused(status, code, message.into())
}

impl Front {
    pub fn new(root: PathBuf, key: String, only: Option<Model>, settings: Vec<String>) -> Front {
        Front { engine: Engine::new(root.clone(), settings), root, key, only }
    }

    pub async fn answer(self: Rc<Self>, request: Request<Incoming>) -> Result<Answer, std::convert::Infallible> {
        Ok(self.try_to(request).await.unwrap_or_else(|Refused(status, code, message)| {
            let kind = if status.is_server_error() { "server_error" } else { "invalid_request_error" };
            let code = if code.is_empty() { Value::Null } else { code.into() };
            whole(status, json!({"error": {"message": message, "type": kind, "code": code}}))
        }))
    }

    async fn try_to(&self, request: Request<Incoming>) -> Result<Answer, Refused> {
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
            (&Method::POST, "/v1/chat/completions") => self.chat(request).await,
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

    async fn chat(&self, request: Request<Incoming>) -> Result<Answer, Refused> {
        // A web page may send other types to this PC without the browser asking first
        let kind = request.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
        if !kind.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json") {
            return Err(refused(StatusCode::UNSUPPORTED_MEDIA_TYPE, "", "the request must be application/json"));
        }
        let body = Limited::new(request.into_body(), LARGEST).collect().await;
        let body = body.map_err(|_| refused(StatusCode::PAYLOAD_TOO_LARGE, "", format!("a request can have {LARGEST} bytes")))?.to_bytes();
        let asked: Value = serde_json::from_slice(&body).map_err(|_| refused(StatusCode::BAD_REQUEST, "", "the request is not JSON"))?;
        if !asked.is_object() {
            return Err(refused(StatusCode::BAD_REQUEST, "", "the request must be a JSON object"));
        }
        let model = self.wanted(asked["model"].as_str().unwrap_or(""))?;
        loop {
            let engine = self.engine.clone().with(model.clone()).await;
            let engine = engine.map_err(|e| refused(StatusCode::SERVICE_UNAVAILABLE, "", format!("the engine did not start: {e}")))?;
            let mut question = engine.as_ref().expect("whoever has a share has an engine").ask(&body);
            let first = question.said.recv().await; // if the client leaves now, hyper drops all this, and so the question
            self.engine.used();
            return match first {
                Some(Said::Whole(status, content)) => {
                    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    Ok(answer(status, "application/json", Either::Left(Full::new(content.into()))))
                }
                Some(first) => {
                    let (to, events) = unbounded_channel();
                    tokio::task::spawn_local(hand_on(first, question, engine, self.engine.clone(), to));
                    Ok(answer(StatusCode::OK, "text/event-stream; charset=utf-8", Either::Right(Events(events))))
                }
                None if question.never_begun() => continue, // the engine died before it got the question: another one is started
                None => Err(refused(StatusCode::BAD_GATEWAY, "", "the engine ended before its answer")),
            };
        }
    }

    fn wanted(&self, name: &str) -> Result<Model, Refused> {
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

/// Passes a stream on as it is written. Until the engine is done with it, the engine keeps its model; a client that reads slowly holds up
/// nobody after that. If the client leaves, the question is dropped, and that stops the engine's writing.
async fn hand_on(first: Said, mut question: Question, _engine: Use, engines: Rc<Engine>, to: UnboundedSender<Option<String>>) {
    let mut next = Some(first);
    while let Some(said) = next {
        engines.used(); // the time without questions begins when an answer is over
        let sent = match said {
            Said::Event(content) => to.send(Some(format!("data: {content}\n\n"))),
            over => {
                // Without [DONE] nobody takes an answer that broke off for a whole one
                let last = if let Said::Whole(_, why) = over { why } else { "[DONE]".into() };
                let _ = to.send(Some(format!("data: {last}\n\n")));
                let _ = to.send(None);
                return;
            }
        };
        if sent.is_err() {
            return;
        }
        next = tokio::select! {
            said = question.said.recv() => said,
            _ = to.closed() => return,
        };
    }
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

fn answer(status: StatusCode, kind: &str, body: Either<Full<Bytes>, Events>) -> Answer {
    let out = Response::builder().status(status).header(CONTENT_TYPE, kind).header(CACHE_CONTROL, "no-cache");
    out.body(body).expect("nothing in it can be wrong")
}

fn whole(status: StatusCode, content: Value) -> Answer {
    answer(status, "application/json", Either::Left(Full::new(content.to_string().into())))
}

/// Always takes as long, so that the time says nothing about the key.
fn same(a: &[u8], b: &[u8]) -> bool {
    let wrong = a.iter().enumerate().fold(a.len() ^ b.len(), |wrong, (i, x)| wrong | usize::from(x ^ b[i % b.len()]));
    wrong == 0
}

#[cfg(test)]
mod tests {
    use super::same;

    #[test]
    fn only_the_whole_key_is_right() {
        assert!(same(b"Bearer abc", b"Bearer abc"));
        for wrong in ["", "Bearer ab", "Bearer abd", "Bearer abcBearer abc"] {
            assert!(!same(wrong.as_bytes(), b"Bearer abc"), "{wrong}");
        }
    }
}
