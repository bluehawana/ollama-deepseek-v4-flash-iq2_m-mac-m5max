#!/usr/bin/env python3
"""Shim between Claude Code and Ollama's Anthropic-compatible endpoint.

Claude Code injects system-role messages mid-conversation (agent roster,
context updates). Ollama's /v1/messages rejects those with
"500 system message must be at the beginning". This proxy rewrites any
non-leading system-role message into a user-role message wrapped in
<system-context> tags and forwards everything else untouched (streaming
included). Python stdlib only.

Usage:
    python3 claude-ollama-shim.py [listen_port] [ollama_host:port]
    # defaults: 8901 -> localhost:11434
Then:
    ANTHROPIC_BASE_URL=http://localhost:8901 ANTHROPIC_AUTH_TOKEN=ollama \
        claude --model <your-ollama-model>
"""
import http.client
import http.server
import json
import sys

LISTEN_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8901
UPSTREAM = sys.argv[2] if len(sys.argv) > 2 else "localhost:11434"


def fix_messages(body: bytes) -> bytes:
    try:
        d = json.loads(body)
    except Exception:
        return body
    msgs = d.get("messages")
    if not isinstance(msgs, list):
        return body
    changed = False
    for i, m in enumerate(msgs):
        if i > 0 and isinstance(m, dict) and m.get("role") == "system":
            m["role"] = "user"
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = f"<system-context>\n{c}\n</system-context>"
            elif isinstance(c, list):
                for block in c:
                    if isinstance(block, dict) and block.get("type") == "text":
                        block["text"] = f"<system-context>\n{block['text']}\n</system-context>"
            changed = True
    return json.dumps(d).encode() if changed else body


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _forward(self, body=None):
        conn = http.client.HTTPConnection(UPSTREAM, timeout=600)
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "content-length", "connection")}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(self.command, self.path, body, headers)
        resp = conn.getresponse()
        self.send_response(resp.status)
        is_chunked = resp.headers.get("Transfer-Encoding", "").lower() == "chunked"
        for k, v in resp.headers.items():
            if k.lower() not in ("transfer-encoding", "connection"):
                self.send_header(k, v)
        if is_chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            if is_chunked:
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            else:
                self.wfile.write(chunk)
            self.wfile.flush()
        if is_chunked:
            self.wfile.write(b"0\r\n\r\n")
        conn.close()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.startswith("/v1/messages"):
            body = fix_messages(body)
        self._forward(body)

    def do_GET(self):
        self._forward()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"claude-ollama-shim: listening on :{LISTEN_PORT} -> {UPSTREAM}")
    http.server.ThreadingHTTPServer(("127.0.0.1", LISTEN_PORT), Handler).serve_forever()
