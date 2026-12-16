"""Run with `uv run --no-project --with playwright python tests/browser/pin_core_memories.py --channel chrome`."""

from argparse import ArgumentParser
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


HTML = Path(__file__).resolve().parents[2] / "static/index.html"


def check_memories_panel(page):
    school = {"id": "school", "memory": "I attend Central High."}
    tutoring = {
        "id": "tutoring",
        "memory": "I prefer hints before solutions.",
        "metadata": {"ambient_pinned": False},
    }
    memories = [school, tutoring]
    pin_requests = []

    def route_request(route):
        request = route.request
        path = urlsplit(request.url).path
        if path == "/":
            route.fulfill(path=HTML)
        elif path.endswith("/marked.min.js"):
            route.fulfill(
                content_type="application/javascript",
                body="window.marked = {setOptions() {}, use() {}, parse(text) { return text; }};",
            )
        elif path.endswith("/history"):
            route.fulfill(json={"messages": []})
        elif path.startswith("/tokens/"):
            route.fulfill(json={"tokens": 0})
        elif path == "/memories" and request.method == "GET":
            route.fulfill(json={"memories": memories})
        elif path.startswith("/memories/") and request.method == "PATCH":
            pin_requests.append(route)
        elif path == "/memories/tutoring" and request.method == "DELETE":
            memories.remove(tutoring)
            route.fulfill(json={"deleted": tutoring["id"]})
        else:
            route.fulfill(status=404)

    page.route("**/*", route_request)
    page.goto("http://agent.test/")
    trigger = page.get_by_title("Memories", exact=True)
    trigger.click()
    panel = page.locator("#mem-panel")
    school_row = panel.locator(".mem-entry").filter(has_text=school["memory"])
    tutoring_row = panel.locator(".mem-entry").filter(has_text=tutoring["memory"])
    school_pin = school_row.get_by_role("button", name="Pin memory", exact=True)
    tutoring_pin = tutoring_row.get_by_role("button", name="Pin memory", exact=True)
    refresh = panel.get_by_role("button", name="Refresh")
    close = panel.get_by_role("button", name="Close memories")
    alert = panel.get_by_role("alert")

    expect(school_row).to_be_visible()
    expect(school_pin).to_have_attribute("aria-pressed", "false")
    expect(tutoring_pin).to_have_attribute("aria-pressed", "false")

    expect(refresh).to_be_focused()
    refresh.press("Tab")
    expect(close).to_be_focused()
    close.press("Tab")
    expect(school_pin).to_be_focused()
    with page.expect_request("**/memories/school") as request:
        school_pin.press("Space")
    assert request.value.method == "PATCH"
    assert request.value.headers["content-type"] == "application/json"
    assert request.value.post_data_json == {"pinned": True}
    expect(school_pin).to_have_attribute("aria-pressed", "false")
    expect(school_pin).to_be_disabled()
    school["metadata"] = {"ambient_pinned": True}
    pin_requests.pop().fulfill(json={"pinned": True})
    expect(school_pin).to_have_attribute("aria-pressed", "true")
    expect(school_pin).to_have_text("Pinned")
    expect(school_pin).to_be_enabled()
    expect(school_pin).to_be_focused()

    with page.expect_response("**/memories"):
        refresh.click()
    expect(school_pin).to_have_attribute("aria-pressed", "true")
    expect(tutoring_pin).to_have_attribute("aria-pressed", "false")

    with page.expect_request("**/memories/tutoring") as request:
        tutoring_pin.click()
    assert request.value.post_data_json == {"pinned": True}
    refresh.click()
    expect(tutoring_pin).to_be_disabled()
    detail = "At most 4 memories can be pinned."
    with page.expect_response("**/memories"):
        pin_requests.pop().fulfill(status=409, json={"detail": detail})
    expect(alert).to_contain_text(detail)
    expect(alert).to_contain_text("Unpin another memory and try again.")
    expect(tutoring_pin).to_have_attribute("aria-pressed", "false")
    expect(tutoring_pin).to_be_enabled()
    expect(tutoring_row).to_be_visible()
    expect(school_pin).to_have_attribute("aria-pressed", "true")

    with page.expect_request("**/memories/school") as request:
        school_pin.click()
    assert request.value.post_data_json == {"pinned": False}
    pin_requests.pop().abort()
    expect(alert).to_contain_text("Try again")
    expect(school_pin).to_have_attribute("aria-pressed", "true")
    expect(school_pin).to_be_enabled()

    with page.expect_request("**/memories/school") as request:
        school_pin.click()
    assert request.value.post_data_json == {"pinned": False}
    expect(school_pin).to_have_attribute("aria-pressed", "true")
    school["metadata"].pop("ambient_pinned")
    pin_requests.pop().fulfill(json={"pinned": False})
    expect(school_pin).to_have_attribute("aria-pressed", "false")
    expect(alert).to_have_text("")

    with page.expect_request("**/memories/tutoring") as request:
        tutoring_row.get_by_role("button", name="Delete memory", exact=True).click()
    assert request.value.method == "DELETE"
    expect(tutoring_row).to_have_count(0)
    with page.expect_response("**/memories"):
        refresh.click()
    expect(school_pin).to_have_attribute("aria-pressed", "false")
    expect(tutoring_row).to_have_count(0)
    close.click()
    expect(trigger).to_be_focused()
    expect(trigger).to_have_attribute("aria-expanded", "false")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--channel")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        try:
            for width in (320, 1280):
                page = browser.new_page(viewport={"width": width, "height": 720})
                check_memories_panel(page)
                page.close()
        finally:
            browser.close()
    print("Memories pin browser test passed")
