"""A stand-in for the model server in tests: an OpenAI-compatible /v1/chat/completions that answers like PEAR
(reasoning, then one json block) without a model. It picks key frames when asked to, writes a lesson when asked to,
and otherwise moves the arm a little at random.

    python tests/mock_server.py 8765
"""

from __future__ import annotations

import json
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message["content"]
        if isinstance(content, str):
            return content
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return ""


def answer_for(messages: list[dict], rng: random.Random) -> tuple[str, str]:
    text = last_user_text(messages)
    if "Choose the frames" in text:
        ids = sorted(set(re.findall(r"D\d-\d\d", text))) or ["D1-03", "D1-09", "D2-14"]
        picks = ids[:3] if ids else []
        if not picks:  # the ids are drawn into the sheets; the prompt names the pattern only
            picks = ["D1-03", "D1-09", "D2-14"]
        body = {"frames": [{"id": p, "note": f"mock note for {p}: check the gripper and the bowl"} for p in picks],
                "success_criteria": "the bowl is inside the bottom drawer and the drawer is closed"}
        return "mock reasoning about the demonstrations", "Chosen.\n```json\n" + json.dumps(body) + "\n```"
    if "This attempt has ended" in text:
        return "mock reflection", "Approach the bowl rim from directly above and lift higher before moving."
    action = {"arm": {k: round(rng.uniform(-2, 2), 1) if k in "xyz" else 0.0
                      for k in ("x", "y", "z", "roll", "pitch", "yaw")},
              "gripper": {"width": rng.choice([-8.0, 0.0, 8.0])}}
    return "mock reasoning about the scene", "Moving a little.\n```json\n" + json.dumps(action) + "\n```"


class Handler(BaseHTTPRequestHandler):
    rng = random.Random(0)
    lock = threading.Lock()

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "mock-pear", "object": "model"}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.lock:
            reasoning, answer = answer_for(request["messages"], self.rng)
        self._send({"id": "mock", "object": "chat.completion", "model": request["model"], "choices": [
            {"index": 0, "finish_reason": "stop",
             "message": {"role": "assistant", "content": answer, "reasoning_content": reasoning}}],
            "usage": {"prompt_tokens": 1000 + 10 * len(request["messages"]), "completion_tokens": 120,
                      "total_tokens": 1120}})

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    threading.Event().wait()
