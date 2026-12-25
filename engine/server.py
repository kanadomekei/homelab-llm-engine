"""Lets programs made for OpenAI's API talk to the engine. Usage: SERVE=8090 ./run.sh engine/server.py MODEL [BITS]

    GET  /v1/models
    POST /v1/chat/completions    text only, one question at a time, in one piece or as a stream

With ENGINE_API_KEY in the environment, every request needs that key. Requests wait for each other. What a conversation has in common
with an earlier one is not read again, as long as the earlier one is still in VRAM or RAM (conversations.py).
"""

import hmac
import json
import os
import queue
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])

from engine.forms import OBJECT, Form, Formed, Schema
from engine.models import open_model, settings
from engine.sampling import sampler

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


def parsed(arguments):
    """A call's arguments as an object, which OpenAI's API sends as a text."""
    try:
        return json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return arguments


def message_of(m, thoughts):
    """A message of the request, checked, in the form of `Tokenizer.chat`. `thoughts`: what the model thought before its calls, by their ids."""
    if m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
        raise Refused(400, "a message's role must be system, developer, user, assistant or tool")
    out = {"role": m["role"], "content": text_of(m.get("content"))}
    if m["role"] == "tool":
        return out | {"tool_call_id": m.get("tool_call_id")}
    if m["role"] == "assistant" and m.get("tool_calls"):
        try:
            out["tool_calls"] = [
                {
                    "id": t.get("id"),
                    "function": {"name": f["name"], "arguments": parsed(f.get("arguments") or "{}")},
                }
                for t in m["tool_calls"]
                for f in [t["function"]]
            ]
        except (TypeError, KeyError, AttributeError):
            raise Refused(400, "a tool call needs a function with a name and arguments") from None
        first = out["tool_calls"][0]["id"]
        out["reasoning_content"] = str(
            m.get("reasoning_content") or m.get("reasoning") or thoughts.get(first, "")
        )
    return out


def tools_of(body):
    """The tools' descriptions, and the names of those the answer must begin with, if it must."""
    tools, choice = body.get("tools") or None, body.get("tool_choice") or "auto"
    if body.get("functions"):
        raise Refused(400, "functions are the old form: use tools")
    if not tools or choice == "none":
        return None, []
    try:
        tools = [
            {
                "type": "function",
                "function": {"description": "", "parameters": {}}
                | {k: v for k, v in t["function"].items() if v},
            }
            for t in tools
        ]
        names = [t["function"]["name"] for t in tools]
        if isinstance(choice, dict):
            choice = choice["function"]["name"]
            if choice not in names:
                raise Refused(400, f"tool_choice names {choice!r}, which is not among the tools")
            return tools, [choice]
    except (TypeError, KeyError, AttributeError):
        raise Refused(400, "tools must be a list of functions with names") from None
    if choice not in ("auto", "required"):
        raise Refused(400, "tool_choice must be none, auto, required or a function")
    return tools, [] if choice == "auto" else names


def beginning_with(openings, choose):
    """Like `choose`, but the answer must begin with one of these lists of tokens: the likeliest at each step."""
    written = []

    def first(logits):
        left = [o for o in openings if len(o) > len(written) and o[: len(written)] == written]
        if not left or any(o == written for o in openings):
            return choose(logits) if choose else int(logits.argmax())
        written.append(max({o[len(written)] for o in left}, key=lambda t: logits[t]))
        return written[-1]

    return first


def form_of(body, tok):
    """The form that the answer must have, if any, and what to tell the model about it."""
    wanted = body.get("response_format") or {}
    kind = wanted.get("type", "text") if isinstance(wanted, dict) else None
    if kind == "text":
        return None, ""
    if kind not in ("json_object", "json_schema"):
        raise Refused(400, "response_format must be text, json_object or json_schema")
    if not hasattr(tok, "bytes_of"):
        raise Refused(400, "this model can only write text")
    if kind == "json_object":
        return Form(OBJECT), ""
    about = wanted.get("json_schema")
    if not isinstance(about, dict) or not isinstance(about.get("schema"), dict):
        raise Refused(400, "response_format needs a json_schema with a schema")
    try:
        form = Form(Schema(about["schema"]).form)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as problem:
        raise Refused(400, f"response_format: {problem}") from None
    name, purpose = about.get("name") or "answer", about.get("description")
    told = [
        f"## {name}",
        *([f"// {purpose}"] if purpose else []),
        json.dumps(about["schema"], ensure_ascii=False),
    ]
    return form, "# Response Formats\n\n" + "\n\n".join(told)  # the form in which gpt-oss has learned it


class StopText:
    """Hands an answer on until one of the texts `stops` appears in it."""

    def __init__(self, stops):
        self.stops, self.kept, self.found = stops, "", False
        self.longest = max(map(len, stops), default=1) - 1

    def add(self, text, last=False):
        text = self.kept + text
        at = min((i for s in self.stops if (i := text.find(s)) >= 0), default=None)
        self.found = at is not None
        if at is None:  # a stop text may have begun at the end
            at = len(text) if last else max(len(text) - self.longest, 0)
        self.kept = "" if self.found else text[at:]
        return text[:at]


class Job:
    """One question on its way to the engine. The engine's thread puts (kind, text) pieces into `pieces`, and at last (None, result)."""

    thoughts = {}  # before the last calls of tools, by the calls' ids: few programs send them back, and the model needs them

    def __init__(self, body, e, tok):
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise Refused(400, "messages must be a list of messages")
        if number(body, "n", 1, 1000, 1) != 1:
            raise Refused(400, "only one answer at a time (n = 1)")
        messages = [message_of(m, self.thoughts) for m in messages]
        tools, must = tools_of(body)
        self.form, told = form_of(body, tok)
        if told and messages[0]["role"] in ("system", "developer"):
            messages[0]["content"] += "\n\n" + told
        elif told:
            messages.insert(0, {"role": "system", "content": told})
        effort = body.get("reasoning_effort")
        if effort is None and "enable_thinking" in (body.get("chat_template_kwargs") or {}):
            effort = "medium" if body["chat_template_kwargs"]["enable_thinking"] else "none"
        if effort not in (None, "none", "minimal", "low", "medium", "high", "xhigh"):
            raise Refused(400, "reasoning_effort must be none, low, medium or high")
        effort = {"minimal": "low", "xhigh": "high"}.get(effort, effort)
        try:
            self.ids = tok.chat(messages, tools, effort)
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
            number(body, "temperature", 0, 2, tok.usual["temperature"]),
            number(body, "top_k", 0, 1e6, tok.usual["top_k"], int),
            number(body, "top_p", 0, 1, tok.usual["top_p"]),
            number(body, "min_p", 0, 1, tok.usual["min_p"]),
            number(body, "seed", 0, 2**63, None, int),
        )
        if must:
            self.choose, self.form = (
                beginning_with([tok.begin_call(name, self.ids) for name in must], self.choose),
                None,
            )
        self.tools = tools
        stop = body.get("stop") or []
        self.stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(self.stop, list) or not all(isinstance(s, str) and s for s in self.stop):
            raise Refused(400, "stop must be a text or a list of texts")
        self.pieces, self.cancelled = queue.Queue(), False

    def run(self, e, tok):
        """In the engine's thread: writes the answer into `pieces`."""
        start, reused = time.perf_counter(), e.in_memory(self.ids)
        first, count, reason, calls, thought = start, 0, "length", [], []
        reader, stop, choose = tok.reader(self.ids, self.tools), StopText(self.stop), self.choose
        if self.form:
            choose = Formed(self.form, tok, reader, choose, *tok.instead_of_answer(bool(self.tools)))

        def hand_on(pieces, last=False):
            for kind, text in pieces:
                if kind == "answer":
                    text = stop.add(text)
                elif kind == "thinking":
                    thought.append(text)
                elif kind == "call":
                    calls.append(f"call_{uuid.uuid4().hex[:24]}")
                    text = calls[-1], text
                if text:
                    self.pieces.put((kind, text))
                if stop.found:
                    return
            if last and (text := stop.add("", last=True)):
                self.pieces.put(("answer", text))

        for token in e.stream(self.ids, self.new, tok.ends, choose):
            first, count = first if count else time.perf_counter(), count + 1
            hand_on(reader.add(token))
            if token in tok.ends or stop.found:
                reason = "stop"
                break
            if self.cancelled:
                break
        if not stop.found:
            hand_on(reader.end(), last=True)
        if calls:
            reason = "tool_calls" if reason == "stop" else reason
            self.thoughts[calls[0]] = "".join(thought)
            for old in list(self.thoughts)[:-500]:
                del self.thoughts[old]
        read, wrote = first - start, time.perf_counter() - first
        print(
            f"{len(self.ids)} tokens, {len(self.ids) - reused} new ones read in {read:.2f} s; {count} written, "
            f"{wrote * 1e3 / max(count - 1, 1):.1f} ms each{'; the client left' if self.cancelled else ''}",
            flush=True,
        )
        usage = {
            "prompt_tokens": len(self.ids),
            "completion_tokens": count,
            "total_tokens": len(self.ids) + count,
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

    def left(self):
        """Whether the client has closed the connection, although its answer is not finished."""
        return select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK)

    def whole(self, job, _):
        texts, calls, look = {"thinking": "", "answer": ""}, [], 0
        while (piece := job.pieces.get())[0]:
            kind, text = piece
            if time.time() > look:  # a stream notices by itself, as it cannot write any more
                look = time.time() + 0.5
                if self.left():
                    raise ConnectionAbortedError
            if kind == "call":
                calls.append(
                    {"id": text[0], "type": "function", "function": {"name": text[1], "arguments": ""}}
                )
            elif kind == "arguments":
                calls[-1]["function"]["arguments"] += text
            else:
                texts[kind] += text
        if isinstance(piece[1], Refused):
            return self.refuse(piece[1])
        reason, usage = piece[1]
        message = {"role": "assistant", "content": texts["answer"] or (None if calls else "")}
        if calls:
            message["tool_calls"] = calls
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
        calls = 0
        while (piece := job.pieces.get())[0]:
            kind, text = piece
            if kind == "call":
                call = {"id": text[0], "type": "function", "function": {"name": text[1], "arguments": ""}}
                chunk({"tool_calls": [{"index": calls} | call]})
                calls += 1
            elif kind == "arguments":
                chunk({"tool_calls": [{"index": calls - 1, "function": {"arguments": text}}]})
            else:
                chunk({"content" if kind == "answer" else "reasoning_content": text})
        if isinstance(piece[1], Refused):
            event({"error": {"message": str(piece[1]), "type": "server_error", "code": None}})
            return
        reason, usage = piece[1]
        chunk({}, reason)
        if (body.get("stream_options") or {}).get("include_usage"):
            event(self.about | {"object": "chat.completion.chunk", "choices": [], "usage": usage})
        event("[DONE]")


def main(model, bits, length, vram, keep):
    e, tok = open_model(model, bits, lambda *a: print(*a, flush=True), chat=(length, vram, keep))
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
            e.forget()  # unknown how far it got
            job.pieces.put((None, Refused(500, "the engine failed; its output says why")))


if __name__ == "__main__":
    try:
        main(**vars(settings("Answers OpenAI-compatible requests.").parse_args()))
    except KeyboardInterrupt:
        pass
