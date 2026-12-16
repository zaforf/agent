"""Run with `uv run --no-project --with playwright python tests/browser/reasoning_progress.py`.

Uses installed Chrome and a loopback SSE server with test-controlled frames and EOF.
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
def mock_chat(history, *, truncate_body=False):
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
            elif self.path in ("/chat/stream", "/chat/stream/recover", "/chat/stream/review"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if truncate_body:
                    # Closing before this many bytes makes Chrome reject reader.read().
                    self.send_header("Content-Length", "1000000")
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

    def open_chat(self, *, truncate_body=False, **history_fields):
        origin, events, requests = self.enterContext(
            mock_chat({"messages": [], **history_fields}, truncate_body=truncate_body)
        )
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

    def start_chat(self, *, truncate_body=False, loop=False):
        page, events, _ = self.open_chat(truncate_body=truncate_body)
        prompt = "Show progress for this reply"
        page.get_by_role("textbox").fill(f"/loop {prompt}" if loop else prompt)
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

    def test_tool_results_follow_their_calls_during_streaming(self):
        page, events = self.start_chat()
        steps = page.locator("#messages .tool-call .step-meta, #messages .tool-result .step-body")
        for call_id, city in [("call-a", "Chicago"), ("call-b", "Boston")]:
            events.put({
                "type": "tool_call", "name": "forecast", "args": {"city": city},
                "tool_call_id": call_id,
            })
        events.put({
            "type": "tool_result", "name": "forecast", "result": "Rainy", "tool_call_id": "call-b",
        })
        expect(steps).to_have_text(["Chicago", "Boston", "Rainy"])

        events.put({
            "type": "tool_result", "name": "forecast", "result": "Sunny", "tool_call_id": "call-a",
        })
        expect(steps).to_have_text(["Chicago", "Sunny", "Boston", "Rainy"])

        events.put({"type": "tool_call", "name": "forecast", "args": {"city": "Seattle"}})
        events.put({"type": "tool_result", "name": "forecast", "result": "Cloudy"})
        expect(steps).to_have_text(["Chicago", "Sunny", "Boston", "Rainy", "Seattle", "Cloudy"])
        self.expect_first_text(page, events)

    def test_rejoin_after_early_eof(self):
        self.check_rejoin(truncate_body=False)

    def test_rejoin_after_body_read_failure(self):
        self.check_rejoin(truncate_body=True)

    def check_rejoin(self, *, truncate_body):
        page, events, requests = self.open_chat(truncate_body=truncate_body)
        navigations = []
        page.on("framenavigated", lambda frame: navigations.append(frame.url))
        composer = page.get_by_role("textbox")
        prompt = "Check the forecast"
        composer.fill(prompt)
        page.get_by_role("button", name="Send", exact=True).click()
        steps = [
            {"type": "tool_call", "name": "forecast", "args": {"city": "Chicago"}},
            {"type": "tool_result", "name": "forecast", "result": "Sunny"},
        ]
        for step in steps:
            events.put(step)
        events.put({"type": "text_chunk", "text": "Chicago is"})
        call = page.locator("#messages .row.tool-call")
        result = page.locator("#messages .row.tool-result")
        reply = page.locator("#messages .row.agent")
        expect(call).to_be_visible()
        expect(result).to_be_visible()
        expect(reply).to_have_text("Chicago is")
        expect(reply).to_be_visible()
        composer.fill("What about tomorrow?")

        # Let the prefix's last drain finish, then hold the next chunk in the queue.
        page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() => {
            window.savedRAF = window.requestAnimationFrame;
            window.requestAnimationFrame = () => 0;
            resolve();
        }))""")
        events.put({"type": "text_chunk", "text": " sunny"})
        self.expect_progress(page, events, status("answering"), "preparing answer")
        expect(reply).to_have_text("Chicago is")

        path, payload = requests.get(timeout=2)
        self.assertEqual(path, "/chat/stream")
        history = f"**/sessions/{payload['session_id']}/history"
        answer = "Chicago is sunny today."
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer, "steps": steps},
        ]
        # Playwright handles the newest route first, then falls through on later polls.
        page.route(history, lambda route: route.fulfill(json={"active": False, "messages": messages}))
        page.route(history, lambda route: route.fulfill(json={"active": True, "messages": []}), times=1)
        events.put(None)

        expect(page.locator("#thinking-lbl")).to_have_text("reconnecting to reply")
        expect(reply).to_have_text("Chicago is sunny")
        page.evaluate("() => { window.requestAnimationFrame = window.savedRAF; }")
        expect(reply).to_have_text([answer], timeout=8000)
        expect(reply).to_be_visible()
        expect(page.locator("#messages .row.user")).to_have_text([prompt])
        expect(call).to_have_count(1)
        expect(result).to_have_count(1)
        expect(composer).to_have_text("What about tomorrow?")
        self.assertEqual(navigations, [])
        self.assertTrue(requests.empty(), "Unexpected additional POST")

    def test_old_poll_cannot_replace_new_session_or_draft(self):
        page, events = self.start_chat()
        self.expect_progress(page, events, status("waiting"), "waiting")
        old_sid = page.evaluate("localStorage.sid")
        history = f"**/sessions/{old_sid}/history"
        page.clock.install()
        page.evaluate("""oldSid => {
            const fetch = window.fetch.bind(window);
            window.oldPollRequests = 0;
            window.fetch = async (url, options) => {
                const oldPoll = url === `/sessions/${oldSid}/history`;
                if (oldPoll) window.oldPollRequests++;
                const response = await fetch(url, options);
                if (oldPoll) setTimeout(() => window.oldPollResolved = true, 0);
                return response;
            };
        }""", old_sid)
        pending = []
        page.route(history, pending.append)
        events.put(None)
        expect(page.locator("#thinking-lbl")).to_have_text("reconnecting to reply")
        with page.expect_request(history):
            page.clock.fast_forward(2000)
        page.clock.fast_forward(2000)
        self.assertEqual(page.evaluate("window.oldPollRequests"), 1)

        page.keyboard.press("Alt+n")
        expect(page.locator("#messages .empty-hint")).to_be_visible()
        new_sid = page.evaluate("localStorage.sid")
        self.assertNotEqual(new_sid, old_sid)
        composer = page.get_by_role("textbox")
        composer.fill("Draft for the new session")

        pending[0].fulfill(json={
            "active": False,
            "messages": [{"role": "assistant", "content": "Old answer"}],
        })
        page.wait_for_function("window.oldPollResolved", timeout=5000)
        self.assertEqual(page.evaluate("localStorage.sid"), new_sid)
        expect(page.locator("#messages .empty-hint")).to_be_visible()
        expect(composer).to_have_text("Draft for the new session")

    def test_stop_waits_for_acknowledgement_and_keeps_tool_results(self):
        page, events, requests = self.open_chat()
        composer = page.get_by_role("textbox")
        composer.fill("Check the forecast")
        page.get_by_role("button", name="Send", exact=True).click()
        events.put({"type": "tool_call", "name": "forecast", "args": {"city": "Chicago"}})
        events.put({"type": "tool_result", "name": "forecast", "result": "Sunny"})
        self.expect_progress(page, events, status("waiting"), "waiting")
        result = page.locator("#messages .tool-result")
        result.locator(".bubble").click()
        expect(result.locator(".step-body")).to_have_text("Sunny")
        path, payload = requests.get(timeout=2)
        self.assertEqual(path, "/chat/stream")
        sid = payload["session_id"]
        composer.fill("What about tomorrow?")
        history_requests = []
        page.on("request", lambda request: history_requests.append(request.url)
                if urlsplit(request.url).path.endswith("/history") else None)

        with page.expect_response("**/chat/stream/cancel") as cancel:
            page.get_by_role("button", name="Stop", exact=True).click()
        self.assertEqual(cancel.value.json(), {"cancelled": True})
        expect(page.get_by_role("button", name="Stopping…", exact=True)).to_be_disabled(timeout=1000)
        expect(page.locator(".generation-note")).to_have_count(0)

        # Deliver the terminal acknowledgement independently of EOF.
        events.put({"type": "cancelled", "retained": True})
        expect(page.locator(".generation-note")).to_have_text("generation stopped · work saved")
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        expect(page.locator("#thinking-ind")).to_be_hidden()
        expect(result.locator(".step-body")).to_be_visible()
        expect(composer).to_have_text("What about tomorrow?")
        self.assertEqual(page.evaluate("localStorage.sid"), sid)
        self.assertEqual(requests.get(timeout=2), ("/chat/stream/cancel", {"session_id": sid}))
        self.assertTrue(requests.empty(), "Unexpected additional POST")
        self.assertEqual(history_requests, [])
        self.assertIsNone(page.evaluate("_rejoinPollTimer"))

    def test_stop_times_out_when_cancel_response_or_acknowledgement_is_missing(self):
        cancel_url = "**/chat/stream/cancel"
        for stall_cancel_request in (False, True):
            with self.subTest(stall_cancel_request=stall_cancel_request):
                page, events = self.start_chat(loop=True)
                self.expect_progress(page, events, status("waiting"), "waiting")
                expect(page.locator("#btn-loop.loop-active")).to_be_visible()
                page.clock.install()
                pending_cancel = []
                if stall_cancel_request:
                    page.route(cancel_url, pending_cancel.append)
                expect_cancel = page.expect_request if stall_cancel_request else page.expect_response
                with expect_cancel(cancel_url):
                    page.get_by_role("button", name="Stop", exact=True).click()
                expect(page.get_by_role("button", name="Stopping…", exact=True)).to_be_disabled(timeout=1000)
                page.clock.fast_forward(2000)
                self.expect_unconfirmed_stop(page)
                if stall_cancel_request:
                    self.assertEqual(len(pending_cancel), 1)
                    pending_cancel[0].abort()

    def test_stop_keeps_completed_reply_when_cancel_returns_false(self):
        page, events = self.start_chat()
        self.expect_progress(page, events, status("waiting"), "waiting")
        page.route("**/chat/stream/cancel", lambda route: route.fulfill(json={"cancelled": False}))
        # Hold SSE until the application has processed the negative cancel response.
        page.evaluate("""() => {
            const fetch = window.fetch.bind(window);
            window.fetch = async (url, options) => {
                const response = await fetch(url, options);
                if (url === '/chat/stream/cancel') {
                    const json = response.json.bind(response);
                    response.json = async () => {
                        const body = await json();
                        setTimeout(() => window.cancelResponseParsed = true, 0);
                        return body;
                    };
                }
                return response;
            };
        }""")
        page.get_by_role("button", name="Stop", exact=True).click()
        page.wait_for_function("window.cancelResponseParsed")
        events.put({"type": "text_chunk", "text": "Complete answer."})
        events.put({"type": "done", "provider": "fixture-model"})
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled(timeout=1000)
        expect(page.locator("#messages .row.agent")).to_have_text(["Complete answer."], timeout=1000)
        expect(page.get_by_role("status")).to_be_empty()
        expect(page.locator(".generation-note")).to_have_count(0)
        self.assertIsNone(page.evaluate("_rejoinPollTimer"))

    def test_stop_falls_back_on_cancel_network_failure(self):
        page, events = self.start_chat(loop=True)
        self.expect_progress(page, events, status("waiting"), "waiting")
        expect(page.locator("#btn-loop.loop-active")).to_be_visible()
        page.route("**/chat/stream/cancel", lambda route: route.abort())
        page.get_by_role("button", name="Stop", exact=True).click()
        self.expect_unconfirmed_stop(page)

    def expect_unconfirmed_stop(self, page):
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled(timeout=1000)
        expect(page.get_by_role("status")).to_have_text("Could not confirm that generation stopped.")
        expect(page.locator("#thinking-ind")).to_be_hidden()
        expect(page.locator(".generation-note")).to_have_count(0)
        expect(page.locator("#btn-loop.loop-active")).to_have_count(0)
        self.assertIsNone(page.evaluate("_loopTimer"))
        self.assertIsNone(page.evaluate("_rejoinPollTimer"))

    def test_body_read_failure_after_done_keeps_only_answer(self):
        page, events = self.start_chat(truncate_body=True)
        events.put({"type": "text_chunk", "text": "Complete answer."})
        with page.expect_console_message(lambda msg: msg.text.startswith("[agent] done")):
            events.put({"type": "done", "provider": "fixture-model"})
        events.put(None)
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        expect(page.locator("#messages .row.agent")).to_have_text(["Complete answer."])

    def test_stop_clears_progress_and_restores_recovery_action(self):
        page, events, requests = self.open_chat(recoverable_turn_id=42)
        recover = page.get_by_role("button", name="Finish from tool results", exact=True)
        recover.click()
        self.expect_progress(page, events, status("waiting", elapsed_ms=2000), "waiting · 2s")
        expect(recover).to_be_hidden()
        path, recovery = requests.get(timeout=2)
        self.assertEqual(path, "/chat/stream/recover")
        self.assertEqual(recovery["failed_turn_id"], 42)

        with page.expect_response("**/chat/stream/cancel"):
            page.get_by_role("button", name="Stop", exact=True).click()
        events.put({"type": "cancelled"})
        expect(page.get_by_role("status")).to_have_text("Recovery stopped.")
        expect(page.locator("#thinking-ind")).to_be_hidden()
        expect(recover).to_be_visible()
        self.assertEqual(requests.get(timeout=2), ("/chat/stream/cancel", {
            "session_id": recovery["session_id"],
        }))

    def test_recheck_latest_reply_after_done_keeps_evidence_and_draft(self):
        page, events, requests = self.open_chat(
            messages=[
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
            reviewable_turn_id=41,
        )
        recheck = page.get_by_role("button", name="Recheck with stronger model", exact=True)
        expect(recheck).to_have_count(1)
        history_loads = []
        page.on("request", lambda request: history_loads.append(request.url) if request.url.endswith("/history") else None)
        composer = page.get_by_role("textbox")
        composer.fill("Latest question")
        page.get_by_role("button", name="Send", exact=True).click()
        path, ordinary = requests.get(timeout=2)
        self.assertEqual(path, "/chat/stream")
        expect(recheck).to_be_hidden()
        events.put({"type": "tool_call", "tool_call_id": "lookup", "name": "search", "args": {}})
        events.put({"type": "tool_result", "tool_call_id": "lookup", "name": "search", "result": "Saved evidence"})
        events.put({"type": "text_chunk", "text": "Original answer"})
        events.put({"type": "done", "provider": "ordinary", "reviewable_turn_id": 42})
        events.put(None)
        expect(recheck).to_have_count(1)
        composer.fill("Unsubmitted follow-up")
        page.locator("#file-input").set_input_files({
            "name": "draft.txt", "mimeType": "text/plain", "buffer": b"Draft attachment",
        })
        expect(composer.locator(".file-chip")).to_have_text("draft.txt")
        draft = composer.inner_html()

        recheck.press("Enter")
        self.assertEqual(requests.get(timeout=2), ("/chat/stream/review", {
            "session_id": ordinary["session_id"], "turn_id": 42,
        }))
        self.expect_progress(page, events, status("fallback"), "switching provider")
        events.put({"type": "text_chunk", "text": "Rechecked answer"})
        events.put({"type": "done", "provider": "fallback-model"})
        events.put(None)
        expect(page.get_by_role("button", name="Send", exact=True)).to_be_enabled()
        expect(page.locator("#messages .row.user")).to_have_text([
            "Earlier question", "Latest question", "Recheck with stronger model",
        ])
        expect(page.locator("#messages .row.agent")).to_have_text([
            "Earlier answer", "Original answer", "Rechecked answer",
        ])
        expect(page.locator("#messages .row.tool-result")).to_have_count(1)
        expect(recheck).to_have_count(0)
        self.assertEqual(composer.inner_html(), draft)
        self.assertEqual(history_loads, [])

    def test_stop_recheck_discards_only_review_rows(self):
        page, events, requests = self.open_chat(
            messages=[
                {"role": "user", "content": "Latest question"},
                {"role": "assistant", "content": "Original answer"},
            ],
            reviewable_turn_id=42,
        )
        composer = page.get_by_role("textbox")
        composer.fill("Unsubmitted follow-up")
        recheck = page.get_by_role("button", name="Recheck with stronger model", exact=True)
        recheck.click()
        _, review = requests.get(timeout=2)
        events.put({"type": "text_chunk", "text": "Partial review"})
        expect(page.get_by_text("Partial review", exact=True)).to_be_visible()
        page.get_by_role("button", name="Stop", exact=True).click()
        self.assertEqual(requests.get(timeout=2), ("/chat/stream/cancel", {
            "session_id": review["session_id"],
        }))
        events.put({"type": "cancelled"})
        expect(page.get_by_role("status")).to_have_text("Recheck stopped.")
        expect(recheck).to_be_visible()
        expect(page.locator("#messages .row.user")).to_have_text(["Latest question"])
        expect(page.locator("#messages .row.agent")).to_have_text(["Original answer"])
        expect(composer).to_have_text("Unsubmitted follow-up")

    def test_stale_recheck_refreshes_history_and_reports_unavailability(self):
        page, _, _ = self.open_chat(
            messages=[
                {"role": "user", "content": "Latest question"},
                {"role": "assistant", "content": "Original answer"},
            ],
            reviewable_turn_id=42,
        )
        composer = page.get_by_role("textbox")
        composer.fill("Unsubmitted follow-up")
        recheck = page.get_by_role("button", name="Recheck with stronger model", exact=True)
        expect(recheck).to_be_visible()
        page.route("**/chat/stream/review", lambda route: route.fulfill(status=409, json={}))
        page.route("**/history", lambda route: route.fulfill(json={"messages": [
            {"role": "user", "content": "Latest question"},
            {"role": "assistant", "content": "Original answer"},
        ]}))

        recheck.click()
        expect(page.get_by_role("status")).to_have_text("This reply is no longer available to recheck.")
        expect(recheck).to_have_count(0)
        expect(page.locator("#messages .row.agent")).to_have_text(["Original answer"])
        expect(composer).to_have_text("Unsubmitted follow-up")


if __name__ == "__main__":
    unittest.main()
