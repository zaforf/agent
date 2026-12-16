"""Tests for reading source text with explicit fetch_url evidence mode."""

import re
from unittest.mock import ANY, Mock

import httpx
import pytest

from tools import web


START_URL = "https://example.com/latest"
SOURCE_URL = "https://docs.example.com/handbook/index"
PROMPT = "Find the Quasar escalation window."


@pytest.fixture
def serve_page(monkeypatch):
    client_class = httpx.Client

    def install(body, *, content_type="text/plain"):
        def respond(request):
            if str(request.url) == START_URL:
                return httpx.Response(302, headers={"Location": SOURCE_URL})
            assert str(request.url) == SOURCE_URL
            return httpx.Response(200, text=body, headers={"Content-Type": content_type})

        def client(**kwargs):
            return client_class(transport=httpx.MockTransport(respond), **kwargs)

        monkeypatch.setattr(web.httpx, "Client", client)

    return install


@pytest.fixture
def gemma(monkeypatch):
    extract = Mock(return_value="Structured extraction result.")
    monkeypatch.setattr(web, "extract_with_gemma", extract)
    return extract


def test_evidence_returns_complete_source_at_raw_limit(serve_page, gemma):
    ending = "\nEnd of source."
    text = "x" * (8_000 - len(ending)) + ending
    serve_page(text)

    result = web.fetch_url(START_URL, prompt=PROMPT, evidence=True)

    gemma.assert_not_called()
    assert SOURCE_URL in result
    assert text in result
    assert "offset=" not in result


def test_evidence_returns_verbatim_excerpts_and_yields_to_raw_modes(serve_page, gemma):
    filler = "Background material from the café archive."
    facts = [
        f"The Quasar escalation window for shift {shift} is {10 + shift} minutes."
        for shift in range(1, 5)
    ]
    html = f"<p>{filler}</p>" * 200
    lines = [filler] * 200
    link = "runbook <https://docs.example.com/handbook/response#policy>"
    for fact in facts:
        html += f'<p>{fact} See the <a href="response#policy">runbook</a>.</p>'
        html += f"<p>{filler}</p>" * 35
        lines.extend([f"{fact} See the {link}.", *([filler] * 35)])
    text = "\n".join(lines)
    serve_page(html, content_type="text/html")

    result = web.fetch_url(START_URL, prompt=PROMPT, evidence=True)

    assert SOURCE_URL in result
    assert len(result) <= 4_000
    excerpts = re.findall(
        r"\[Excerpt chars (\d+):(\d+)\]\n(.*?)(?=\n\n\[Excerpt chars |\Z)",
        result,
        re.DOTALL,
    )
    assert 2 <= len(excerpts) <= 3
    for start, end, excerpt in excerpts:
        start, end = int(start), int(end)
        assert 8_000 < start < end <= len(text)
        assert excerpt == text[start:end]
        assert any(fact in excerpt for fact in facts)
        assert link in excerpt

    for raw_args in ({"raw": True}, {"offset": int(excerpts[0][0])}):
        expected = web.fetch_url(START_URL, **raw_args)
        assert web.fetch_url(START_URL, prompt=PROMPT, evidence=True, **raw_args) == expected
    gemma.assert_not_called()


def test_evidence_without_matches_paginates_and_allows_explicit_extraction(serve_page, gemma):
    text = "Background material from the café archive.\n" * 210 + "End of source."
    serve_page(text)

    result = web.fetch_url(START_URL, prompt=PROMPT, evidence=True)

    gemma.assert_not_called()
    raw_page = web.fetch_url(START_URL, raw=True)
    assert raw_page.startswith(text[:8_000])
    assert "call fetch_url with offset=8000 to continue in raw mode" in raw_page
    assert result.endswith(raw_page)
    header = result.removesuffix(raw_page)
    assert "[fetch_url note:" in header
    assert SOURCE_URL in header

    assert web.fetch_url(START_URL, prompt=PROMPT, evidence=False) == gemma.return_value
    gemma.assert_called_once_with(ANY, f"{PROMPT}\n\n---\n\n{text}")
