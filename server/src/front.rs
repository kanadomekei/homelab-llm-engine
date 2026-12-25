//! What programs made for OpenAI's API see.
//!
//!   GET  /v1/models              all prepared models, whether they run or not
//!   POST /v1/chat/completions    passed on to the engine, which answers it (engine/server.mojo)
//!   POST /unload                 stops the engine, to have the GPU for something else
//!   GET  /health                 also says which model is running
//!
//! With ENGINE_API_KEY in the environment, everything but /health needs that key.

use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

use http_body_util::{BodyExt, Either, Full, Limited};
use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::client::conn::http1;
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HOST, HeaderMap};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpStream;

use crate::engine::{Engine, Use};
use crate::models;

const LARGEST: usize = 8 << 20; // bytes of a request, as in engine/server.mojo

type Answer = Response<Either<Full<Bytes>, PassedOn>>;

pub struct Front {
    root: PathBuf,
    key: String,
    pub engine: Rc<Engine>,
}

struct Refused(StatusCode, &'static str, String);

fn refused(status: StatusCode, code: &'static str, message: impl Into<String>) -> Refused {
    Refused(status, code, message.into())
}

impl Front {
    pub fn new(root: PathBuf, key: String, settings: Vec<String>) -> Front {
        Front { engine: Engine::new(root.clone(), settings), root, key }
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
            return Ok(whole(StatusCode::OK, json!({"status": "ok", "running": self.engine.now()})));
        }
        self.allow(request.headers())?;
        match (request.method(), path.as_str()) {
            (&Method::GET, "/v1/models") => {
                let all: Vec<_> =
                    self.models()?.iter().map(|m| json!({"id": m.name, "object": "model", "created": 0, "owned_by": "homelab-llm-engine"})).collect();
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

    fn models(&self) -> Result<Vec<models::Model>, Refused> {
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
        let name = asked["model"].as_str().unwrap_or("");
        let all = self.models()?;
        let model = models::find(&all, name).ok_or_else(|| {
            let names: Vec<_> = all.iter().map(|m| m.name.as_str()).collect();
            refused(
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("there is no model \"{name}\", or more than one; there are: {}", names.join(", ")),
            )
        })?;
        let lost = |e: &dyn std::fmt::Display| refused(StatusCode::BAD_GATEWAY, "", format!("the engine does not answer: {e}"));
        let (engine, socket) = loop {
            let engine = self.engine.clone().with(model.clone()).await;
            let engine = engine.map_err(|e| refused(StatusCode::SERVICE_UNAVAILABLE, "", format!("the engine did not start: {e}")))?;
            let running = engine.as_ref().expect("whoever has a share has an engine");
            match TcpStream::connect(("127.0.0.1", running.port)).await {
                Ok(socket) => break (engine, socket),
                Err(_) if running.is_ending().await => continue, // it has just died: another one is started
                Err(e) => return Err(lost(&e)),
            }
        };
        let running = engine.as_ref().expect("whoever has a share has an engine");
        let _ = socket.set_nodelay(true);
        let (mut ask, connection) = http1::handshake(TokioIo::new(socket)).await.map_err(|e| lost(&e))?;
        tokio::task::spawn_local(connection);
        let request = Request::post("/v1/chat/completions")
            .header(HOST, "127.0.0.1")
            .header(CONTENT_TYPE, "application/json")
            .header(AUTHORIZATION, format!("Bearer {}", running.key))
            .body(Full::new(body))
            .expect("nothing in it can be wrong");
        let answer = ask.send_request(request).await.map_err(|e| lost(&e))?;
        let mut out = Response::builder().status(answer.status());
        if let Some(kind) = answer.headers().get(CONTENT_TYPE) {
            out = out.header(CONTENT_TYPE, kind).header("cache-control", "no-cache");
        }
        let body = PassedOn { body: answer.into_body(), _engine: engine, last: Last(self.engine.clone()) };
        Ok(out.body(Either::Right(body)).expect("nothing in it can be wrong"))
    }
}

/// The engine's answer on its way to the client. While it exists, the engine keeps its model. If the client leaves, it is dropped, which
/// closes the connection to the engine, and that stops writing.
pub struct PassedOn {
    body: Incoming,
    last: Last,
    _engine: Use,
}

/// The time without questions begins when an answer is over, not when it began.
struct Last(Rc<Engine>);

impl Drop for Last {
    fn drop(&mut self) {
        self.0.used();
    }
}

impl Body for PassedOn {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(mut self: Pin<&mut Self>, turn: &mut Context) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        self.last.0.used();
        Pin::new(&mut self.body).poll_frame(turn)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

fn whole(status: StatusCode, content: Value) -> Answer {
    let body = Either::Left(Full::new(Bytes::from(content.to_string())));
    Response::builder().status(status).header(CONTENT_TYPE, "application/json").body(body).expect("nothing in it can be wrong")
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
