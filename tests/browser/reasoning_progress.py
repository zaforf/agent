"""Run with `uv run --no-project --with playwright python tests/browser/reasoning_progress.py`.

Uses installed Chrome and a loopback SSE server. Each assertion runs before
the next frame is sent, while the response is still open.
"""

import json
import unittest
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from threading import Thread
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


HTML = Path(__file__).resolve().parents[2] / "static/index.html"


@contextmanager
def mock_chat(history):
    events = Queue()
    requests = Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, content_type, body):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply("text/html; charset=utf-8", HTML.read_bytes())
            elif path.endswith("/history"):
                self.reply("application/json", json.dumps(history).encode())
            elif path.startswith("/tokens/"):
                self.reply("application/json", b'{"tokens":0}')
            else:
                self.send_error(404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.put((self.path, payload))
            if self.path == "/chat/stream/cancel":
                self.reply("application/json", b'{"cancelled":true}')
            elif self.path in ("/chat/stream", "/chat/stream/recover"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                with suppress(BrokenPipeError, ConnectionResetError):
                    for event in iter(events.get, None):
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        self.wfile.flush()
            else:
                self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", events, requests
        finally:
            events.put(None)
            server.shutdown()
            thread.join()


def status(stage, **fields):
    return {"type": "status", "stage": stage, **fields}


class ReasoningProgressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = cls.enterClassContext(sync_playwright())
        cls.browser = playwright.chromium.launch(channel="chrome")
        cls.addClassCleanup(cls.browser.close)

    def open_chat(self, **history_fields):
        origin, events, requests = self.enterContext(mock_chat({"messages": [], **history_fields}))
        page = self.browser.new_page()
        self.addCleanup(page.close)

        def route_request(route):
            url = route.request.url
            if url.startswith(origin + "/"):
                route.continue_()
            elif urlsplit(url).path.endswith("/marked.min.js"):
                route.fulfill(
                    content_type="application/javascript",
                    body="window.marked = {setOptions() {}, use() {}, parse(text) { return text; }};",
                )
            else:
                route.abort()

        page.route("**/*", route_request)
        page.goto(origin)
        return page, events, requests

    def start_chat(self):
        page, events, _ = self.open_chat()
        page.get_by_role("textbox").fill("Show progress for this reply")
        page.get_by_role("button", name="Send", exact=True).click()
        return page, events

    def expect_progress(self, page, events, event, label):
        events.put(event)
        expect(page.locator("#thinking-lbl")).to_have_text(label)
        expect(page.locator("#thinking-ind")).to_be_visible()

    def expect_first_text(self, page, events):
        expect(page.locator("#messages .row.agent")).to_have_count(0)
        events.put({"type": "text_chunk", "text": "Visible answer."})
        expect(page.get_by_text("Visible answer.", exact=True)).to_be_visible()
        expect(page.locator("#thinking-ind")).to_be_hidden()
        # EOF would also hide the indicator, so keep the stream open for the check.
        expect(page.get_by_role("button", name="Stop", exact=True)).to_be_visible()
        events.put({"type": "done", "provider": "fixture-model"})
        events.put(None)
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()

    def test_reasoning_progress_and_fallback(self):
        page, events = self.start_chat()
        self.expect_progress(page, events, status("waiting", elapsed_ms=2000), "waiting · 2s")
        self.expect_progress(page, events, status("reasoning"), "thinking")
        self.expect_progress(page, events, status("reasoning", elapsed_ms=1000), "thinking · 1s")
        self.expect_progress(page, events, status("reasoning", elapsed_ms=3000), "thinking · 3s")
        self.expect_progress(page, events, status("fallback"), "switching provider")
        self.expect_first_text(page, events)

    def test_inline_thinking_then_preparing_answer(self):
        page, events = self.start_chat()
        self.expect_progress(page, events, {"type": "thinking_chars", "count": 18}, "received 18 chars")
        self.expect_progress(page, events, {"type": "thinking_done"}, "preparing answer")
        self.expect_progress(page, events, status("answering", elapsed_ms=4000), "preparing answer · 4s")
        self.expect_first_text(page, events)

    def test_stop_clears_progress_and_restores_recovery_action(self):
        page, events, requests = self.open_chat(recoverable_turn_id=42)
        recover = page.get_by_role("button", name="Finish from tool results", exact=True)
        recover.click()
        self.expect_progress(page, events, status("waiting", elapsed_ms=2000), "waiting · 2s")
        expect(recover).to_be_hidden()
        path, recovery = requests.get(timeout=2)
        self.assertEqual(path, "/chat/stream/recover")
        self.assertEqual(recovery["failed_turn_id"], 42)

        page.get_by_role("button", name="Stop", exact=True).click()
        expect(page.get_by_role("status")).to_have_text("Recovery stopped.")
        expect(page.locator("#thinking-ind")).to_be_hidden()
        expect(recover).to_be_visible()
        self.assertEqual(requests.get(timeout=2), ("/chat/stream/cancel", {
            "session_id": recovery["session_id"],
        }))


if __name__ == "__main__":
    unittest.main()
