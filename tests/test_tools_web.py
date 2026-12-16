"""Unit tests for tools/web.py — HTML extraction, pagination math, summarizer
fallback, and web_search (Brave). HTTP is fully mocked via monkeypatch;
no network in default pytest.
"""
from __future__ import annotations

import re
from email.utils import formatdate

import httpx
import pytest

import summarizer
from tools import web as fetch  # historical alias keeps fetch_url tests terse


# ── _TextExtractor ───────────────────────────────────────────────────────────

def test_text_extractor_strips_script_and_style():
    html = """
    <html><body>
      <script>var x = 1;</script>
      <style>body { color: red; }</style>
      <p>Visible paragraph.</p>
    </body></html>
    """
    ex = fetch._TextExtractor(httpx.URL("https://example.com"))
    ex.feed(html)
    text = ex.get_text()
    assert "var x" not in text
    assert "color: red" not in text
    assert "Visible paragraph." in text


def test_text_extractor_strips_nav_header_footer():
    html = """
    <nav>nav links</nav>
    <header>header bar</header>
    <footer>footer notice</footer>
    <p>Main content.</p>
    """
    ex = fetch._TextExtractor(httpx.URL("https://example.com"))
    ex.feed(html)
    text = ex.get_text()
    assert "nav links" not in text
    assert "header bar" not in text
    assert "footer notice" not in text
    assert "Main content." in text


def test_text_extractor_inserts_block_newlines():
    html = "<p>A</p><p>B</p>"
    ex = fetch._TextExtractor(httpx.URL("https://example.com"))
    ex.feed(html)
    text = ex.get_text()
    # There should be at least one newline between the two paragraphs.
    assert "A" in text and "B" in text
    assert "\n" in text


# ── Fetch retries ────────────────────────────────────────────────────────────

_FETCH_TEST_URL = "https://docs.example.com/guide"
_FETCH_TEST_NOW = 1_800_000_000


@pytest.fixture
def fetch_attempts(monkeypatch):
    def run(outcomes):
        pending = iter(outcomes)
        request_times = []
        sleeps = []
        elapsed = 0

        def respond(request):
            request_times.append(elapsed)
            outcome = next(pending)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def sleep(seconds):
            nonlocal elapsed
            sleeps.append(seconds)
            elapsed += seconds

        client_class = httpx.Client
        monkeypatch.setattr(
            fetch.httpx, "Client",
            lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
        )
        monkeypatch.setattr(fetch.time, "time", lambda: _FETCH_TEST_NOW + elapsed)
        monkeypatch.setattr(fetch.time, "sleep", sleep)
        result = fetch.fetch_url(_FETCH_TEST_URL, raw=True)
        return result, request_times, sleeps

    return run


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
def test_fetch_returns_nontransient_status_on_first_attempt(fetch_attempts, status):
    result, request_times, sleeps = fetch_attempts([httpx.Response(status) for _ in range(4)])

    assert request_times == [0]
    assert sleeps == []
    assert result == f"Error: HTTP {status} from {_FETCH_TEST_URL}"


@pytest.mark.parametrize("status", [408, 425, 500, 503, 504])
def test_fetch_recovers_from_transient_status_with_exponential_backoff(fetch_attempts, status):
    outcomes = [httpx.Response(status) for _ in range(3)]
    outcomes.append(httpx.Response(200, text="Recovered page"))
    result, request_times, sleeps = fetch_attempts(outcomes)

    assert request_times == [0, 1, 3, 7]
    assert sleeps == [1, 2, 4]
    assert result == "Recovered page"


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_fetch_recovers_from_transient_network_error(fetch_attempts, error_type):
    result, request_times, sleeps = fetch_attempts([
        error_type("Temporary network failure"), httpx.Response(200, text="Recovered page"),
    ])

    assert request_times == [0, 1]
    assert sleeps == [1]
    assert result == "Recovered page"


@pytest.mark.parametrize("error_type", [httpx.InvalidURL, httpx.UnsupportedProtocol, httpx.TooManyRedirects])
def test_fetch_returns_deterministic_request_error_on_first_attempt(fetch_attempts, error_type):
    result, request_times, sleeps = fetch_attempts([error_type("Permanent request failure") for _ in range(4)])

    assert request_times == [0]
    assert sleeps == []
    assert "Permanent request failure" in result


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize(("retry_after", "expected_sleeps"), [
    pytest.param("3", [3], id="short-seconds"),
    pytest.param(formatdate(_FETCH_TEST_NOW + 3, usegmt=True), [3], id="short-date"),
    pytest.param("20", [20], id="limit-seconds"),
    pytest.param(formatdate(_FETCH_TEST_NOW + 20, usegmt=True), [20], id="limit-date"),
    pytest.param("0", [], id="zero-seconds"),
    pytest.param(formatdate(_FETCH_TEST_NOW - 2, usegmt=True), [], id="elapsed-date"),
])
def test_fetch_retries_after_short_retry_after(fetch_attempts, status, retry_after, expected_sleeps):
    result, request_times, sleeps = fetch_attempts([
        httpx.Response(status, headers={"Retry-After": retry_after}),
        httpx.Response(200, text="Recovered page"),
    ])

    assert request_times == [0, sum(expected_sleeps)]
    assert sleeps == expected_sleeps
    assert result == "Recovered page"


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("retry_after", [
    pytest.param("21", id="seconds"),
    pytest.param(formatdate(_FETCH_TEST_NOW + 21, usegmt=True), id="date"),
])
def test_fetch_returns_status_when_retry_after_exceeds_wait_limit(fetch_attempts, status, retry_after):
    result, request_times, sleeps = fetch_attempts([
        httpx.Response(status, headers={"Retry-After": retry_after}),
        httpx.Response(200, text="Recovered page"),
    ])

    assert request_times == [0]
    assert sleeps == []
    assert result == f"Error: HTTP {status} from {_FETCH_TEST_URL}"


def test_fetch_caps_total_backoff_when_origin_keeps_throttling(fetch_attempts):
    result, request_times, sleeps = fetch_attempts([
        httpx.Response(429, headers={"Retry-After": "12"}),
        httpx.Response(429, headers={"Retry-After": "12"}),
        httpx.Response(200, text="Recovered page"),
    ])

    assert request_times == [0, 12]
    assert sleeps == [12]
    assert result == f"Error: HTTP 429 from {_FETCH_TEST_URL}"


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("headers", [
    pytest.param({}, id="missing"),
    pytest.param({"Retry-After": "not a date or a number"}, id="malformed"),
])
def test_fetch_caps_attempts_with_exponential_backoff_without_valid_retry_after(fetch_attempts, status, headers):
    result, request_times, sleeps = fetch_attempts([httpx.Response(status, headers=headers) for _ in range(4)])

    assert request_times == [0, 1, 3, 7]
    assert sleeps == [1, 2, 4]
    assert result == f"Error: HTTP {status} from {_FETCH_TEST_URL}"


# ── Fetch modes ──────────────────────────────────────────────────────────────

def _mock_fetch(monkeypatch, text, content_type="text/html"):
    def _fake(url, headers):
        return httpx.Response(
            200, request=httpx.Request("GET", url), text=text, headers={"Content-Type": content_type},
        )
    monkeypatch.setattr(fetch, "_fetch_with_retries", _fake)


def test_raw_mode_retains_content_links_relative_to_redirect(monkeypatch):
    html = """
    <header><a href="/header">Header link</a></header>
    <nav><a href="/navigation">Navigation link</a></nav>
    <main>
      <p><a href="../releases/v2#support"><strong>Release notes</strong></a></p>
      <p><a href="//files.example.com/notes">Files</a></p>
      <p><a href="http://docs.example.com/previous">Previous release</a></p>
      <p><a href="?lang=en&amp;format=full">Full version</a></p>
      <p><a href="#introduction">Introduction</a></p>
      <p><a href="/products/widget/index#details">Details</a></p>
      <p><a href="javascript:void(0)">Expand</a></p>
      <p><a href="mailto:team@example.com">Email</a></p>
      <p><a href="https://user@example.com/private">Account</a></p>
      <p><a href="https://[invalid/path">Invalid destination</a></p>
    </main>
    <footer><a href="/footer">Footer link</a></footer>
    """
    start_url = "https://example.com/latest"
    final_url = "https://docs.example.com/products/widget/index"
    requested = []

    def respond(request):
        requested.append(str(request.url))
        if str(request.url) == start_url:
            return httpx.Response(302, headers={"Location": final_url})
        assert str(request.url) == final_url
        return httpx.Response(200, text=html, headers={"Content-Type": "text/html"})

    client_class = httpx.Client
    monkeypatch.setattr(
        fetch.httpx, "Client",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )

    out = fetch.fetch_url(start_url, raw=True)

    assert requested == [start_url, final_url]
    assert "Release notes <https://docs.example.com/products/releases/v2#support>" in out
    assert "Files <https://files.example.com/notes>" in out
    assert "Previous release <http://docs.example.com/previous>" in out
    assert f"Full version <{final_url}?lang=en&format=full>" in out
    for label in ("Introduction", "Details", "Expand", "Email", "Account", "Invalid destination"):
        assert label in out
        assert f"{label} <" not in out
    for excluded in ("Header link", "Navigation link", "Footer link", "/header", "/navigation", "/footer"):
        assert excluded not in out


def test_prompt_mode_sends_resolved_link_with_its_label(monkeypatch):
    url = "https://example.com/docs/index"
    _mock_fetch(monkeypatch, '<p>See <a href="release-notes">Release notes</a>.</p>')
    sent = []

    def summarize(system, prompt):
        sent.append(prompt)
        return "mock summary"

    monkeypatch.setattr(fetch, "extract_with_gemma", summarize)

    assert fetch.fetch_url(url, prompt="Find the release notes URL.", offset=0) == "mock summary"
    assert sent == [
        "Find the release notes URL.\n\n---\n\n"
        "See Release notes <https://example.com/docs/release-notes>."
    ]


def test_raw_mode_bounds_link_annotations_without_dropping_text(monkeypatch):
    long_href = "/overlong/" + "x" * 1_024
    links = [f'<a href="{long_href}">Long link</a>']
    links.extend(f'<a href="/item/{i}?q={"x" * 240}">Item {i}</a>' for i in range(24))
    _mock_fetch(monkeypatch, " ".join(links) + " Final paragraph.")

    out = fetch.fetch_url("https://example.com", raw=True)

    assert out.startswith("Long link Item 0 <https://example.com/item/0?q=")
    assert out.endswith("Item 23 Final paragraph.")
    labels = ["Long link", *(f"Item {i}" for i in range(24)), "Final paragraph."]
    assert len(out) <= len(" ".join(labels)) + 4_000


def test_raw_mode_returns_chunk_with_pagination_note(monkeypatch):
    # Build 3× the raw limit of plain text (no HTML parsing side-effects)
    big = "A" * (fetch._RAW_CHAR_LIMIT * 3)
    _mock_fetch(monkeypatch, big, content_type="text/plain")
    out = fetch.fetch_url("https://example.com", raw=True)
    assert out.startswith("A" * 100)  # starts with raw text
    assert "call fetch_url with offset=" in out, f"no pagination note: {out[-200:]!r}"
    assert f"offset={fetch._RAW_CHAR_LIMIT}" in out


def test_raw_mode_offset_arithmetic(monkeypatch):
    big = "B" * (fetch._RAW_CHAR_LIMIT * 3)
    _mock_fetch(monkeypatch, big, content_type="text/plain")
    # Start mid-way through
    out = fetch.fetch_url("https://example.com", raw=True, offset=fetch._RAW_CHAR_LIMIT)
    assert f"offset={fetch._RAW_CHAR_LIMIT * 2}" in out, out[-200:]


def test_raw_mode_no_note_when_below_limit(monkeypatch):
    short = "hello world"
    _mock_fetch(monkeypatch, short, content_type="text/plain")
    out = fetch.fetch_url("https://example.com", raw=True)
    assert out == short
    assert "call fetch_url" not in out


def test_summarizer_failure_falls_back_to_raw(monkeypatch):
    """When the summarizer blows up, fetch_url labels the raw fallback."""
    html = '<a href="/notes">Notes</a> ' + "hello " * 1_400 + "End of page."
    _mock_fetch(monkeypatch, html)

    def _boom(text, prompt):
        raise RuntimeError("summarizer unavailable")
    monkeypatch.setattr(fetch, "_summarize_content", _boom)

    url = "https://example.com"
    out = fetch.fetch_url(url, prompt="extract something")
    assert "structured page summarization was unavailable" in out
    first_page = fetch.fetch_url(url, raw=True)
    assert first_page.startswith("Notes <https://example.com/notes> hello ")
    assert out.split("\n\n", 1)[1] == first_page
    assert "offset=8000" in first_page
    assert fetch.fetch_url(url, raw=True, offset=8_000).endswith("End of page.")


@pytest.mark.parametrize("evidence", [True, False], ids=["evidence", "failed-extraction"])
def test_long_page_excerpts_keep_both_edges_on_complete_lines(monkeypatch, evidence):
    url = "https://example.test/latest"
    final_url = "https://docs.example.test/directory"
    prompt = "Find Quasar and Vesper."
    contact = (
        "For access requests, include the applicant's full name and reference number in your message, "
        "describe the issue and when it first appeared, and send the completed request to intake@example.invalid."
    )
    first = (
        "Quasar support hours are listed below.\n"
        + ("Outreach notice. " * 40).rstrip() + "\n" + contact
    )
    second = (
        "Start with the original application. " * 9
        + "Vesper follow-up requests go to the records desk."
    )
    separator = "\n" + "Background material.\n" * 420
    second_start = len(first) + len(separator)
    text = first + separator + second
    extracted = []

    def get_page(requested_url, headers):
        assert requested_url == url
        return httpx.Response(200, text=text, request=httpx.Request("GET", final_url))

    def fail_extraction(system, request):
        extracted.append(request)
        raise httpx.ReadTimeout("synthetic extraction timeout")

    monkeypatch.setattr(fetch, "_fetch_with_retries", get_page)
    monkeypatch.setattr(fetch, "extract_with_gemma", fail_extraction)

    out = fetch.fetch_url(url, prompt=prompt, evidence=evidence)

    assert len(out) <= 4_000
    header, *parts = re.split(r"\n\n\[Excerpt chars (\d+):(\d+)\]\n", out)
    assert header.endswith(f"\nSource: {final_url}")
    assert ("Structured page summarization was unavailable." in header) is (not evidence)
    assert list(zip(map(int, parts[0::3]), map(int, parts[1::3]))) == [
        (0, len(first)), (second_start, len(text)),
    ]
    assert parts[2::3] == [first, second]

    assert fetch.fetch_url(url, prompt=prompt, raw=True, evidence=evidence) == (
        text[:8_000] + f"\n\n[… {len(text) - 8_000:,} more chars — "
        "call fetch_url with offset=8000 to continue in raw mode]"
    )
    assert fetch.fetch_url(url, prompt=prompt, offset=8_000, evidence=evidence) == text[8_000:]
    assert fetch.fetch_url(url, prompt=prompt, offset=second_start, evidence=evidence) == second
    assert extracted == ([] if evidence else [f"{prompt}\n\n---\n\n{text}"])


def test_evidence_keeps_word_boundaries_when_match_line_exceeds_budget(monkeypatch):
    url = "https://example.test/directory"
    fact = "Quasar intake requests go to intake@example.invalid."
    prefix = "Background information. " * 380
    text = prefix + fact + " Archived material." * 300
    _mock_fetch(monkeypatch, text, content_type="text/plain")

    def unexpected_extraction(*args):
        pytest.fail("Evidence mode must not call the summarizer.")

    monkeypatch.setattr(fetch, "extract_with_gemma", unexpected_extraction)

    out = fetch.fetch_url(url, prompt="Find Quasar.", evidence=True)

    assert len(out) <= 4_000
    assert f"\nSource: {url}\n\n" in out
    [excerpt] = list(re.finditer(r"\[Excerpt chars (\d+):(\d+)\]\n", out))
    start, end = map(int, excerpt.groups())
    assert 0 < start <= len(prefix) < len(prefix) + len(fact) <= end < len(text)
    assert text[start - 1] == text[end] == " "
    assert out[excerpt.end():] == text[start:end]


@pytest.mark.parametrize("extraction", ["timeout", " ", "<thinking>Internal notes</thinking>"])
def test_failed_extraction_returns_deep_verbatim_excerpts(monkeypatch, extraction):
    url = "https://example.com/latest"
    final_url = "https://docs.example.com/handbook/index"
    prompt = "Find the Quasar escalation window and routing address. Include the exact reference link."
    filler = "<p>Background material appears in every handbook edition. Café.</p>"
    fact = "The Quasar escalation window is 15 minutes."
    qualifier = (
        "The clock starts only after the responder acknowledges the incident, and it "
        "pauses during any scheduled maintenance declared before the incident began, "
        "including maintenance that runs overnight or extends into the next shift. "
        "If the primary responder is unavailable, the backup responder must confirm "
        "receipt before the clock starts, even when the incident was reported earlier."
    )
    routing = "Send Quasar incident routing requests to quasar@example.com."
    html = (
        '<div><a href="/home">Quasar</a></div>'
        + filler * 290
        + f'<p>{fact} See the <a href="response#policy">runbook</a>.</p>'
        + f"<p>{qualifier}</p>"
        + filler * 35
        + f"<p>{routing}</p>"
    )
    requested = []
    extracted = []

    def get_page(requested_url, headers):
        requested.append(requested_url)
        return httpx.Response(200, text=html, headers={"Content-Type": "text/html"},
                              request=httpx.Request("GET", final_url))

    def summarize(system, request):
        extracted.append(request)
        if extraction == "timeout":
            raise httpx.ReadTimeout("synthetic read timeout")
        return extraction

    monkeypatch.setattr(fetch, "_fetch_with_retries", get_page)
    monkeypatch.setattr(fetch, "extract_with_gemma", summarize)

    out = fetch.fetch_url(url, prompt=prompt)

    assert requested == [url]
    assert len(extracted) == 1
    assert "excerpts" in out.lower()
    assert final_url in out
    assert "Quasar <https://docs.example.com/home>" not in out
    assert fact in out and qualifier in out and routing in out
    assert "runbook <https://docs.example.com/handbook/response#policy>" in out
    assert len(out) <= 4_000

    parser = fetch._TextExtractor(httpx.URL(final_url))
    parser.feed(html)
    text = parser.get_text()
    assert text.index(fact) > 2 * fetch._RAW_CHAR_LIMIT
    ranges = list(re.finditer(r"\[Excerpt chars (\d+):(\d+)\]\n", out))
    assert 2 <= len(ranges) <= 3
    for match in ranges:
        start, end = map(int, match.groups())
        assert 0 <= start < end <= len(text)
        assert out.startswith(text[start:end], match.end())

    start = int(ranges[0][1])
    assert fetch.fetch_url(url, prompt=prompt, offset=start) == text[start:start + 8_000]
    raw = fetch.fetch_url(url, prompt=prompt, raw=True)
    assert raw.startswith(text[:8_000] + "\n\n[…")
    assert "call fetch_url with offset=8000 to continue in raw mode" in raw
    assert requested == [url, url, url]
    assert len(extracted) == 1


def test_failed_extraction_ignores_url_terms_and_partial_word_matches(monkeypatch):
    url = "https://example.com"
    html = (
        '<div><a href="/quasar/routing">Details</a></div>'
        + "<p>Quasars are observed routinely in this region.</p>" * 210
        + '<div><a href="/quasar">Quasar</a></div>'
    )
    _mock_fetch(monkeypatch, html)
    monkeypatch.setattr(fetch, "extract_with_gemma", lambda *_: " ")

    out = fetch.fetch_url(url, prompt="Find the exact routing links and details for the Quasar.")

    assert "raw paginated text" in out
    assert out.split("\n\n", 1)[1] == fetch.fetch_url(url, raw=True)


def test_positive_offset_continues_raw_after_failed_extraction(monkeypatch):
    url = "https://example.com"
    prompt = "Find the fact at the end."
    offset = fetch._RAW_CHAR_LIMIT
    first_chunk = "A" * offset
    second_chunk = "The requested fact is on page two."
    _mock_fetch(monkeypatch, first_chunk + second_chunk, content_type="text/plain")
    extraction_prompts = []

    def fail_extraction(system, prompt):
        extraction_prompts.append(prompt)
        raise RuntimeError("summarizer unavailable")

    monkeypatch.setattr(fetch, "extract_with_gemma", fail_extraction)

    first_page = fetch.fetch_url(url, prompt=prompt)
    assert "structured page summarization was unavailable" in first_page
    assert f"\n\n{first_chunk}\n\n" in first_page
    assert first_page.endswith(f"call fetch_url with offset={offset} to continue in raw mode]")

    second_page = fetch.fetch_url(url, prompt=prompt, offset=offset)
    assert len(extraction_prompts) == 1
    assert second_page == second_chunk


def test_empty_page_returns_no_content_marker(monkeypatch):
    _mock_fetch(monkeypatch, "   \n  ", content_type="text/plain")
    out = fetch.fetch_url("https://example.com", raw=True)
    assert out == "(no readable content)"


@pytest.mark.parametrize("failure", ["quota", "read_timeout", "empty"])
def test_summarizer_failure_returns_raw_page_after_one_attempt(monkeypatch, failure):
    _mock_fetch(monkeypatch, "<p>Read this source.</p>")
    timeouts = []
    requests = []

    def respond(request):
        requests.append(request.url.host)
        if failure == "quota":
            return httpx.Response(429)
        if failure == "read_timeout":
            raise httpx.ReadTimeout("synthetic read timeout", request=request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": " "}]}}]})

    client_class = httpx.Client

    def client(*, timeout):
        timeouts.append(timeout)
        return client_class(transport=httpx.MockTransport(respond), timeout=timeout)

    monkeypatch.setattr(summarizer.httpx, "Client", client)
    monkeypatch.setattr(summarizer.time, "sleep", lambda _: None)
    result = fetch.fetch_url("https://example.com", prompt="extract facts")

    assert "Read this source." in result
    assert "structured page summarization was unavailable" in result
    assert requests == ["generativelanguage.googleapis.com"]
    assert timeouts == [8]


def test_schema_raw_param_uses_constant():
    """The tool schema should advertise the same raw-char limit as the code."""
    (schema,) = [s for s in fetch.SCHEMAS if s["function"]["name"] == "fetch_url"]
    raw_desc = schema["function"]["parameters"]["properties"]["raw"]["description"]
    assert f"{fetch._RAW_CHAR_LIMIT:,}" in raw_desc


# ── web_search (Brave) ───────────────────────────────────────────────────────

class _FakeSearchResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            req = httpx.Request("GET", fetch._BRAVE_URL)
            raise httpx.HTTPStatusError(
                "boom", request=req,
                response=httpx.Response(self.status_code, request=req),
            )

    def json(self):
        return self._payload


class _FakeSearchClient:
    def __init__(self, captured: dict, payload: dict, status: int = 200):
        self._captured = captured
        self._payload = payload
        self._status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def get(self, url, headers=None, params=None):
        self._captured["url"] = url
        self._captured["headers"] = dict(headers or {})
        self._captured["params"] = dict(params or {})
        return _FakeSearchResp(self._payload, status=self._status)


def _patch_search(monkeypatch, payload, status=200, key="k-brave"):
    captured: dict = {}
    monkeypatch.setattr(fetch, "BRAVE_SEARCH_API_KEY", key)
    monkeypatch.setattr(
        httpx, "Client",
        lambda *a, **k: _FakeSearchClient(captured, payload, status),
    )
    return captured


def test_web_search_returns_numbered_markdown_results(monkeypatch):
    _patch_search(monkeypatch, {"web": {"results": [
        {"title": "Python", "url": "https://python.org",
         "description": "<strong>Python</strong> language"},
        {"title": "PyPI", "url": "https://pypi.org",
         "description": "Package index"},
    ]}})
    out = fetch.web_search("python", max_results=2)
    assert out.startswith("1. Python - https://python.org"), out
    assert "2. PyPI - https://pypi.org" in out
    assert "<strong>" not in out, "html highlight tags must be stripped"




def test_web_search_strips_control_characters(monkeypatch):
    _patch_search(monkeypatch, {"web": {"results": [
        {"title": "A\u0000B", "url": "https://e\u0007xample.com", "description": "line\u000bbreak"},
    ]}})
    out = fetch.web_search("q")
    assert "\x00" not in out and "\x07" not in out and "\x0b" not in out


def test_web_search_total_output_truncated(monkeypatch):
    monkeypatch.setattr(fetch, "_SEARCH_TOTAL_CHARS", 80)
    _patch_search(monkeypatch, {"web": {"results": [
        {"title": "Long title", "url": "https://example.com", "description": "x" * 500},
    ]}})
    out = fetch.web_search("q")
    assert out.endswith("… [truncated]")

def test_web_search_clamps_max_results(monkeypatch):
    captured = _patch_search(monkeypatch, {"web": {"results": []}})
    fetch.web_search("q", max_results=fetch._SEARCH_MAX_RESULTS * 100)
    assert captured["params"]["count"] == fetch._SEARCH_MAX_RESULTS


def test_web_search_no_key_returns_stable_error(monkeypatch):
    monkeypatch.setattr(fetch, "BRAVE_SEARCH_API_KEY", "")
    out = fetch.web_search("anything")
    assert out.startswith("Error: web_search disabled")


def test_web_search_empty_query_returns_error(monkeypatch):
    monkeypatch.setattr(fetch, "BRAVE_SEARCH_API_KEY", "k")
    assert fetch.web_search("   ").startswith("Error: web_search needs")


def test_web_search_no_results_message(monkeypatch):
    _patch_search(monkeypatch, {"web": {"results": []}})
    assert "No results" in fetch.web_search("zzz")


def test_web_search_http_error_returns_string(monkeypatch):
    _patch_search(monkeypatch, {}, status=429)
    out = fetch.web_search("q")
    assert out.startswith("Error: web_search HTTP 429"), out


def test_web_search_quota_error_is_actionable(monkeypatch):
    _patch_search(monkeypatch, {}, status=402)
    out = fetch.web_search("q")
    assert "quota exhausted" in out
    assert "new Brave Search plan or API key" in out


def test_web_search_quota_error_is_cached(monkeypatch):
    monkeypatch.setattr(fetch, "BRAVE_SEARCH_API_KEY", "k")
    monkeypatch.setattr(fetch, "_search_quota_until", 10**12)
    monkeypatch.setattr(fetch, "_search_quota_key", "k")
    out = fetch.web_search("q")
    assert "cached" in out


def test_web_search_sends_subscription_token(monkeypatch):
    captured = _patch_search(monkeypatch, {"web": {"results": []}}, key="brave-secret")
    fetch.web_search("q")
    assert captured["headers"].get("X-Subscription-Token") == "brave-secret"
