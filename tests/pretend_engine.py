#!/usr/bin/env python
"""Behaves like `scripts/llm.sh serve FILE --port N`, but has no model: always the same answer, and a long one for long questions."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.headers["Authorization"] == "Bearer " + os.environ["ENGINE_API_KEY"]
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = asked["messages"][0]["content"]
        steps = 300 if "story" in text else 60 if "Count" in text else 1
        self.send_response(200)
        if asked.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(steps):
                time.sleep(0.02)
                self.wfile.write(b'data: {"n": %d}\n\n' % i)
            self.wfile.write(b"data: [DONE]\n\n")
            return
        time.sleep(0.02 * steps)
        body = json.dumps({"choices": [{"message": {"content": "東京"}}]}).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


print("pretending with", sys.argv[2], flush=True)
time.sleep(1.5)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
