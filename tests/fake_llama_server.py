"""A stand-in for llama-server used by the process tests: it accepts the same
flags, serves /v1/models, and answers every chat with a fixed streamed reply."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument("--port", type=int)
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--alias", default="model")
args, _ = p.parse_known_args()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send(200, "application/json", json.dumps({"data": [{"id": args.alias}]}))

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        chunks = [{"choices": [{"delta": {"reasoning_content": "thinking..."}}]},
                  {"choices": [{"delta": {"content": f"hello from {args.alias}"}}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self._send(200, "text/event-stream", body)

    def _send(self, code, ctype, body):
        data = body.encode()
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


ThreadingHTTPServer((args.host, args.port), H).serve_forever()
