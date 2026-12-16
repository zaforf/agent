"""Run with `uv run --no-project --with playwright python tests/browser/send_stronger_once.py`.

Pass `--channel chrome` to use an installed Chrome, or install Chromium with
`uvx playwright install chromium`.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


HTML = Path(__file__).resolve().parents[2] / "static/index.html"
STREAM = "**/chat/stream"


def check_composer(page):
    history_requests = []

    def reply(route, *events):
        route.fulfill(
            content_type="text/event-stream",
            body="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        )

    done = {"type": "done", "provider": "fixture-model"}
    stream_requests = []

    def route_request(route):
        url = urlsplit(route.request.url)
        if url.path == "/":
            route.fulfill(path=HTML)
        elif url.path.endswith("/marked.min.js"):
            route.fulfill(
                content_type="application/javascript",
                body="window.marked = {setOptions() {}, use() {}, parse(text) { return text; }};",
            )
        elif url.path.endswith("/history"):
            history_requests.append(route)
        elif url.path == "/chat/stream":
            payload = route.request.post_data_json
            stream_requests.append(payload)
            if len(stream_requests) == 1:
                route.fulfill(status=409)
            elif len(stream_requests) == 2:
                # Hold the response until Stop aborts the client request.
                return
            elif payload["message"] == "continue":
                reply(route, {"type": "text_chunk", "text": "[NEEDS_INPUT]"}, done)
            else:
                reply(route, done)
        elif url.path == "/chat/stream/cancel":
            route.fulfill(json={"cancelled": True})
        elif url.path.startswith("/tokens/"):
            route.fulfill(json={"tokens": 0})
        else:
            route.fulfill(status=404)

    page.route("**/*", route_request)
    with page.expect_request("**/history"):
        page.goto("http://agent.test/")

    composer = page.get_by_role("textbox")
    stronger = page.get_by_role("button", name="Send with stronger model", exact=True)
    send = page.get_by_role("button", name="Send", exact=True)
    stop = page.get_by_role("button", name="Stop", exact=True)
    expect(stronger).to_be_visible(timeout=2000)
    expect(stronger).to_be_disabled()
    composer.fill("Review this attachment")
    stronger.evaluate("button => button.click()")
    expect(composer).to_have_text("Review this attachment")
    assert not stream_requests
    history_requests.pop().fulfill(json={"messages": []})
    expect(stronger).to_be_enabled()

    page.locator("#file-input").set_input_files(
        {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"Example notes"}
    )
    expect(composer.locator(".file-chip")).to_have_text("notes.txt")
    draft = composer.inner_html()
    with page.expect_request(STREAM) as request:
        stronger.click()
    payload = request.value.post_data_json
    assert payload["stronger"] is True
    assert payload["message"] == "Review this attachment"
    assert payload["attachments"] == [
        {"type": "text", "filename": "notes.txt", "content": "Example notes"}
    ]
    expect(page.get_by_role("status")).to_contain_text("send your draft again")
    assert composer.inner_html() == draft

    composer.press("Tab")
    expect(stronger).to_be_focused()
    with page.expect_request(STREAM) as request:
        stronger.press("Enter")
    assert request.value.post_data_json == payload
    expect(stronger).to_be_disabled()
    expect(stop).to_be_enabled()
    stronger.evaluate("button => button.click()")
    with page.expect_request("**/chat/stream/cancel") as cancellation:
        stop.click()
    assert cancellation.value.post_data_json == {"session_id": payload["session_id"]}
    expect(send).to_be_enabled()
    assert composer.inner_html() == draft

    with page.expect_request(STREAM) as request:
        composer.press("Enter")
    assert request.value.post_data_json.get("stronger", False) is False
    expect(composer).to_be_empty()
    expect(send).to_be_enabled()

    composer.fill("Standard follow-up")
    with page.expect_request(STREAM) as request:
        send.click()
    assert request.value.post_data_json.get("stronger", False) is False
    expect(send).to_be_enabled()

    composer.fill("/loop First loop turn")
    with page.expect_request(lambda request: request.url.endswith("/chat/stream")
                             and request.post_data_json["message"] == "continue") as continuation:
        with page.expect_request(STREAM) as request:
            stronger.click()
    assert request.value.post_data_json["message"] == "First loop turn"
    assert request.value.post_data_json["stronger"] is True
    assert continuation.value.post_data_json.get("stronger", False) is False
    expect(stronger).to_be_enabled()
    expect(page.locator("#messages")).not_to_contain_text("fixture-model")
    assert len(stream_requests) == 6

    page.evaluate("_startLoop()")
    loop = page.get_by_title("Loop mode")
    expect(loop).to_be_visible()
    composer.press("Tab")
    expect(loop).to_be_focused()
    loop.press("Tab")
    expect(stronger).to_be_focused()
    assert page.locator("#bar").evaluate("""bar => {
        const row = bar.querySelector('#send-btn').getBoundingClientRect();
        const bounds = bar.getBoundingClientRect();
        return [...bar.querySelectorAll('button')].every(button => {
            const rect = button.getBoundingClientRect();
            return rect.top === row.top && rect.left >= bounds.left && rect.right <= bounds.right;
        });
    }""")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--channel")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        try:
            for width in (320, 1280):
                page = browser.new_page(viewport={"width": width, "height": 720})
                check_composer(page)
                page.close()
        finally:
            browser.close()
    print("Stronger composer browser test passed")
