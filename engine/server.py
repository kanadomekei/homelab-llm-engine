"""Lets programs made for OpenAI's API talk to the engine. Usage: SERVE=8090 ./run.sh engine/server.py MODEL [BITS]

    GET  /v1/models
    POST /v1/chat/completions    text only, one question at a time, in one piece or as a stream

With ENGINE_API_KEY in the environment, every request needs that key. There is one conversation in memory: requests wait
for each other, and only a conversation that goes on from the last request is spared the reading.
"""

import hmac
import json
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.models import open_model

PORT = 8000  # inside the container
LARGEST = 8 << 20  # bytes of a request


class Refused(Exception):
    """A request that cannot be answered, with the HTTP status."""

    def __init__(self, status, message, code=None):
        super().__init__(message)
        self.status, self.code = status, code


def number(body, name, low, high, default, kind=float):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise Refused(400, f"{name} must be a number from {low} to {high}")
    return kind(value)


def text_of(content):
    """A message's text, which may come in parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "".join(str(p.get("text", "")) for p in content)
    raise Refused(400, "only text can be read, no images or files")


def sampler(temperature, top_p, seed):
    """Picks a token by chance: the lower the temperature, the likelier the likeliest. None if there is no chance in it."""
    if temperature == 0 or top_p == 0:
        return None
    rng = np.random.default_rng(seed)

    def choose(logits):
        p = logits.astype(np.float64) / temperature
        p = np.exp(p - p.max())
        p /= p.sum()
        if top_p < 1:  # only the likeliest tokens that together reach top_p
            some = np.flatnonzero(p > (1 - top_p) / len(p))  # the others cannot be among them
            some = some[np.argsort(-p[some])]
            some = some[: np.searchsorted(np.cumsum(p[some]), top_p) + 1]
            return int(rng.choice(some, p=p[some] / p[some].sum()))
        return int(min(np.searchsorted(np.cumsum(p), rng.random()), len(p) - 1))

    return choose


class Job:
    """One question on its way to the engine. The engine's thread puts (kind, text) pieces into `pieces`, and at last (None, result)."""

    def __init__(self, body, e, tok):
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise Refused(400, "messages must be a list of messages")
        if body.get("tools") or body.get("functions"):
            raise Refused(400, "tools are not supported yet")
        if any(m.get("role") not in ("system", "developer", "user", "assistant") for m in messages):
            raise Refused(400, "a message's role must be system, developer, user or assistant")
        if number(body, "n", 1, 1000, 1) != 1:
            raise Refused(400, "only one answer at a time (n = 1)")
        messages = [{"role": m["role"], "content": text_of(m.get("content"))} for m in messages]
        try:
            self.ids = tok.chat(messages)
        except Exception as problem:  # a template refuses some orders of messages in its own words
            raise Refused(400, f"the model's chat template refuses these messages: {problem}") from None
        room = e.max_len - len(self.ids)
        if room < 1:
            raise Refused(
                400,
                f"the conversation has {len(self.ids)} tokens, and there is room for {e.max_len}",
                "context_length_exceeded",
            )
        asked = number(
            body, "max_completion_tokens", 1, 1e9, number(body, "max_tokens", 1, 1e9, room, int), int
        )
        self.new = min(asked, room)
        self.choose = sampler(
            number(body, "temperature", 0, 2, 0),
            number(body, "top_p", 0, 1, 1),
            number(body, "seed", 0, 2**63, None, int),
        )
        stop = body.get("stop") or []
        self.stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(self.stop, list) or not all(isinstance(s, str) and s for s in self.stop):
            raise Refused(400, "stop must be a text or a list of texts")
        self.pieces, self.cancelled = queue.Queue(), False

    def run(self, e, tok):
        """In the engine's thread: writes the answer into `pieces`."""
        start, reused = time.perf_counter(), e.in_memory(self.ids)
        tokens, sent, reason = [], {"thinking": 0, "answer": 0}, "length"
        first = start
        longest = max(map(len, self.stop), default=1) - 1
        for token in e.stream(self.ids, self.new, tok.ends, self.choose):
            if not tokens:
                first = time.perf_counter()
            tokens.append(token)
            done = token in tok.ends
            seen = tokens[:-1] if done else tokens
            last = done or len(tokens) == self.new
            for kind in sent:
                text = getattr(tok, kind)(seen)
                keep = len(text)
                if kind == "answer" and self.stop:
                    at = min((i for s in self.stop if (i := text.find(s)) >= 0), default=None)
                    if at is not None:
                        keep, done = at, True
                    elif not last:
                        keep -= longest  # a stop text may have begun
                # a character can take several tokens; until the last one comes it ends in this sign
                if keep > sent[kind] and (last or done or not text.endswith("\ufffd")):
                    self.pieces.put((kind, text[sent[kind] : keep]))
                    sent[kind] = keep
            if done:
                reason = "stop"
                break
            if self.cancelled:
                break
        read, wrote = first - start, time.perf_counter() - first
        print(
            f"{len(self.ids)} tokens, {len(self.ids) - reused} new ones read in {read:.2f} s; {len(tokens)} written, "
            f"{wrote * 1e3 / max(len(tokens) - 1, 1):.1f} ms each{'; the client left' if self.cancelled else ''}",
            flush=True,
        )
        usage = {
            "prompt_tokens": len(self.ids),
            "completion_tokens": len(tokens),
            "total_tokens": len(self.ids) + len(tokens),
            "prompt_tokens_details": {"cached_tokens": reused},
        }
        self.pieces.put((None, (reason, usage)))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60  # seconds to wait for a slow client's request
    e = tok = name = key = jobs = None  # set by `main`

    def log_message(self, *_):
        pass

    def send(self, status, content):
        data = json.dumps(content, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def refuse(self, problem):
        kind = "server_error" if problem.status >= 500 else "invalid_request_error"
        self.close_connection = True  # the rest of the request may not have been read
        self.send(problem.status, {"error": {"message": str(problem), "type": kind, "code": problem.code}})

    def allowed(self):
        given = self.headers.get("Authorization", "").encode()
        if self.key and not hmac.compare_digest(given, f"Bearer {self.key}".encode()):
            raise Refused(401, "wrong or missing API key", "invalid_api_key")

    def do_GET(self):
        try:
            if self.path == "/health":
                return self.send(200, {"status": "ok"})
            self.allowed()
            if self.path != "/v1/models":
                raise Refused(404, "there is nothing here")
            model = {"id": self.name, "object": "model", "created": 0, "owned_by": "homelab-llm-engine"}
            self.send(200, {"object": "list", "data": [model | {"max_model_len": self.e.max_len}]})
        except Refused as problem:
            self.refuse(problem)

    def do_POST(self):
        try:
            self.allowed()
            if self.path != "/v1/chat/completions":
                raise Refused(404, "there is nothing here")
            # a web page may send other types to this PC without the browser asking first
            if self.headers.get_content_type() != "application/json":
                raise Refused(415, "the request must be application/json")
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise Refused(411, "the request must say how long it is") from None
            if not 0 <= size <= LARGEST:
                raise Refused(413, f"a request can have {LARGEST} bytes")
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError:
                raise Refused(400, "the request is not JSON") from None
            if not isinstance(body, dict):
                raise Refused(400, "the request must be a JSON object")
            job = Job(body, self.e, self.tok)
        except Refused as problem:
            return self.refuse(problem)
        self.about = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": self.name}
        self.jobs.put(job)
        try:
            (self.stream if body.get("stream") else self.whole)(job, body)
        except OSError:  # the client has gone
            job.cancelled = self.close_connection = True

    def whole(self, job, _):
        texts = {"thinking": "", "answer": ""}
        while (piece := job.pieces.get())[0]:
            texts[piece[0]] += piece[1]
        if isinstance(piece[1], Refused):
            return self.refuse(piece[1])
        reason, usage = piece[1]
        message = {"role": "assistant", "content": texts["answer"]}
        if texts["thinking"]:
            message["reasoning_content"] = texts["thinking"]
        choice = {"index": 0, "message": message, "finish_reason": reason}
        self.send(200, self.about | {"object": "chat.completion", "choices": [choice], "usage": usage})

    def stream(self, job, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def event(content):
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            self.wfile.write(f"data: {text}\n\n".encode())

        def chunk(delta, reason=None):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            event(self.about | {"object": "chat.completion.chunk", "choices": [choice]})

        chunk({"role": "assistant", "content": ""})
        while (piece := job.pieces.get())[0]:
            chunk({"content" if piece[0] == "answer" else "reasoning_content": piece[1]})
        if isinstance(piece[1], Refused):
            event({"error": {"message": str(piece[1]), "type": "server_error", "code": None}})
            return
        reason, usage = piece[1]
        chunk({}, reason)
        if (body.get("stream_options") or {}).get("include_usage"):
            event(self.about | {"object": "chat.completion.chunk", "choices": [], "usage": usage})
        event("[DONE]")


def main(model, bits=None):
    e, tok = open_model(model, bits and int(bits), lambda *a: print(*a, flush=True), chat=True)
    Handler.e, Handler.tok, Handler.name = e, tok, Path(model).stem
    Handler.key, Handler.jobs = os.environ.get("ENGINE_API_KEY"), queue.Queue()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        f"ready: {Handler.name}, {e.max_len} tokens, {'with' if Handler.key else 'without'} a key", flush=True
    )
    while True:  # all work for the GPU stays in this thread
        job = Handler.jobs.get()
        if job.cancelled:
            continue
        try:
            job.run(e, tok)
        except Exception as problem:
            print(f"failed: {problem!r}", flush=True)
            e.held.clear()  # unknown how far it got
            job.pieces.put((None, Refused(500, "the engine failed; its output says why")))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except KeyboardInterrupt:
        pass
