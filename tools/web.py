"""Web tools — `fetch_url` (retrieve and summarize a URL) and `web_search`
(Brave Search API for ranked links + snippets when the model has no URL yet).

`fetch_url` passes extracted page text and a caller-supplied prompt to the
Gemma 4 26B summarizer. Set evidence=True to find verbatim passages locally.
Pass raw=True or a positive offset for raw text. All modes use the same extracted
text, including a bounded set of HTML link annotations.

`web_search` is additive — it produces URLs + short snippets the model can
then `fetch_url` for depth. Free tier of the Brave Search API; key optional.
"""
import logging
import re
import time
from collections import Counter
from datetime import UTC
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

import config
from config import BRAVE_SEARCH_API_KEY
from summarizer import extract_with_gemma

log = logging.getLogger(__name__)

_SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript"}
_BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr", "article"}
_INVALID_LINK_CHARS = re.compile(r"[\s\x00-\x1f\x7f<>\\]")
_LINK_URL_LIMIT = 1_024
_LINK_ANNOTATION_BUDGET = 4_000

_SUMMARIZER_CHAR_LIMIT = 256_000   # chars fed to summarizer (well within model limit)
_RAW_CHAR_LIMIT        = 8_000     # chars returned in raw/paginated mode
_FETCH_RETRIES         = 4
_FETCH_TIMEOUT_S       = 15
_FETCH_BACKOFF_BUDGET_S = 20
_EXCERPT_SCAN_LIMIT    = 512_000
_EXCERPT_TOTAL_LIMIT   = 4_000
_EXCERPT_MAX_COUNT     = 3
_EXCERPT_LINE_SLACK    = 120
_EXCERPT_URL = re.compile(r"<?https?://[^\s<>]+>?", re.IGNORECASE)
_EXCERPT_TERM = re.compile(r"\b(?:\d{1,4}/\d{1,4}|\w{3,})\b")
_EXCERPT_STOP_WORDS = set("""
    about across after all also and answer any are before can could details detail
    does each end exact exhaustive explain extract extraction fact facts find for
    from get give has have how include information into link links list locate
    mention need omit only out over page pages provide quote rather read reference
    report request requested return section sections should show source specific
    summarize summary than that the their them then there these they this those
    through use url urls very was were what when where which who why will with
    without would you your
""".split())
_EXTRACTION_THOUGHT = re.compile(
    r"<(thought|think|thinking|redacted_reasoning|redacted_thinking)\b[^>]*>"
    r".*?(?:</\1\s*>|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# ── Brave Search ─────────────────────────────────────────────────────────────

_BRAVE_URL              = "https://api.search.brave.com/res/v1/web/search"
_BRAVE_TIMEOUT_S        = 10
_SEARCH_DEFAULT_RESULTS = 10
_SEARCH_MAX_RESULTS     = 20
_SEARCH_SNIPPET_CHARS   = 240
_SEARCH_TOTAL_CHARS     = 4000
_search_quota_until = 0.0
_search_quota_key = ""


class _TextExtractor(HTMLParser):
    def __init__(self, page_url: httpx.URL):
        super().__init__()
        self._page_url = page_url.copy_with(fragment=None)
        self._parts: list[str] = []
        self._depth = 0
        self._anchor_href: str | None = None
        self._link_budget = _LINK_ANNOTATION_BUDGET

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._depth += 1
        if self._depth:
            return
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")
        elif tag == "a":
            self._anchor_href = dict(attrs).get("href")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._depth:
            self._depth -= 1
        elif tag == "a" and not self._depth:
            if self._anchor_href:
                self._append_link(self._anchor_href)
            self._anchor_href = None

    def _append_link(self, href: str) -> None:
        href = href.strip()
        if not href or href.startswith("#") or len(href) > _LINK_URL_LIMIT:
            return
        if _INVALID_LINK_CHARS.search(href):
            return
        try:
            reference = urlsplit(href)
            if reference.scheme and (reference.scheme not in ("http", "https") or not reference.netloc):
                return
            if reference.username is not None or reference.port == 0:
                return
            destination = self._page_url.join(href)
        except (ValueError, httpx.InvalidURL):
            return
        if not destination.is_absolute_url:
            return
        if "#" in href and destination.copy_with(fragment=None) == self._page_url:
            return
        url = str(destination)
        annotation = f" <{url}>"
        if len(url) <= _LINK_URL_LIMIT and len(annotation) <= self._link_budget:
            self._parts.append(annotation)
            self._link_budget -= len(annotation)

    def handle_data(self, data):
        if not self._depth:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


_FETCH_SYSTEM_INSTRUCTION = (
    "You are a precise document analyst. "
    "Extract and summarize exactly what the user requests from the provided content. "
    "When asked for links, copy the provided destination URLs exactly. "
    "Be comprehensive, accurate, and well-structured."
)


def _summarize_content(text: str, prompt: str) -> str:
    """Send page text to Gemma 26B with the caller's extraction prompt."""
    if len(text) > _SUMMARIZER_CHAR_LIMIT:
        text = (
            text[:_SUMMARIZER_CHAR_LIMIT]
            + f"\n[…content truncated at {_SUMMARIZER_CHAR_LIMIT:,} chars]"
        )
    log.info("fetch-summarize  %.80s", prompt)
    return extract_with_gemma(
        _FETCH_SYSTEM_INSTRUCTION,
        f"{prompt}\n\n---\n\n{text}",
    )


def _excerpt_span(text: str, anchor: int, match_end: int) -> tuple[int, int]:
    """Keep more context after the hit and complete lines within a little extra space."""
    start = max(0, anchor - 300)
    end = min(len(text), anchor + 850)
    slack = _EXCERPT_LINE_SLACK
    if start:
        line = text.rfind("\n", max(0, start - slack - 1), start)
        if line >= 0:
            start = line + 1
        elif start <= slack:
            start = 0
        else:
            line = text.find("\n", start, min(anchor, start + slack))
            if line < 0:
                line = max(text.find(" ", start, anchor), text.find("\n", start, anchor))
            start = line + 1 if line >= 0 else anchor
    if end < len(text):
        line = text.find("\n", end, end + slack + 1)
        if line >= 0:
            end = line
        elif len(text) <= end + slack:
            end = len(text)
        else:
            line = text.rfind("\n", max(match_end, end - slack), end)
            if line < 0:
                line = max(text.rfind(" ", match_end, end), text.rfind("\n", match_end, end))
            if line >= 0:
                end = line
            elif match_end < end:
                end = match_end
    return start, end


def _targeted_excerpts(text: str, prompt: str, source_url: str, *, extraction_failed: bool = False) -> str:
    """Find a few short, non-overlapping slices of the already extracted text."""
    if len(text) <= _RAW_CHAR_LIMIT:
        return ""

    prompt_words = _EXCERPT_TERM.findall(_EXCERPT_URL.sub(" ", prompt[:4_000]).lower())
    terms = list(dict.fromkeys(word for word in prompt_words if word not in _EXCERPT_STOP_WORDS))[:24]
    if not terms:
        return ""
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)

    # Mask destinations for scoring while preserving the original character offsets.
    visible = _EXCERPT_URL.sub(lambda match: " " * len(match[0]), text[:_EXCERPT_SCAN_LIMIT])
    frequencies = Counter()
    anchors = {}
    for hit in pattern.finditer(visible):
        frequencies[hit[0].lower()] += 1
        # Evaluate at most one candidate per 300 characters, even on repetitive pages.
        anchors.setdefault(hit.start() // 300, hit.span())

    candidates = []
    for anchor, match_end in anchors.values():
        start, end = _excerpt_span(text, anchor, match_end)
        matched = {hit[0].lower() for hit in pattern.finditer(visible, start, end)}
        if not matched:
            continue
        if len(matched) == 1:
            line_start = visible.rfind("\n", start, anchor) + 1
            line_end = visible.find("\n", match_end, end)
            line = visible[max(start, line_start):end if line_end < 0 else line_end]
            if frequencies[next(iter(matched))] > 24 or len(line.split()) < 5:
                continue
        rarity = sum(1 / frequencies[word] for word in sorted(matched))
        candidates.append((len(matched), rarity, start, end))

    note = "Structured page summarization was unavailable. " if extraction_failed else ""
    header = (
        f"[fetch_url note: {note}These verbatim excerpts may be incomplete. "
        "Use raw=true or pass an excerpt's start as offset to inspect the source.]\n"
        f"Source: {source_url}"
    )
    selected = []
    size = len(header)
    for _, _, start, end in sorted(candidates, key=lambda item: (-item[0], -item[1], item[2])):
        if any(start < other_end and end > other_start for other_start, other_end, _ in selected):
            continue
        excerpt = f"\n\n[Excerpt chars {start}:{end}]\n{text[start:end]}"
        if size + len(excerpt) <= _EXCERPT_TOTAL_LIMIT:
            selected.append((start, end, excerpt))
            size += len(excerpt)
            if len(selected) == _EXCERPT_MAX_COUNT:
                break
    return header + "".join(excerpt for _, _, excerpt in sorted(selected)) if selected else ""


def _fetch_retry_delay(response: httpx.Response, default: int) -> float:
    if response.status_code not in (429, 503):
        return default
    value = response.headers.get("retry-after", "").strip()
    if value.isascii() and value.isdecimal():
        # Bound conversion even when an origin sends an oversized integer.
        seconds = value.lstrip("0")
        return int(seconds or "0") if len(seconds) <= 2 else _FETCH_BACKOFF_BUDGET_S + 1
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return max(0.0, date.timestamp() - time.time())
    except (ValueError, TypeError, OverflowError, OSError):
        return default


def _fetch_with_retries(url: str, headers: dict) -> httpx.Response:
    backoff_left = _FETCH_BACKOFF_BUDGET_S
    with httpx.Client(timeout=_FETCH_TIMEOUT_S, follow_redirects=True) as client:
        for attempt in range(_FETCH_RETRIES):
            delay = 2 ** attempt
            try:
                resp = client.get(url, headers=headers)
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if attempt == _FETCH_RETRIES - 1 or not (status in (408, 425, 429) or 500 <= status < 600):
                    raise
                delay = _fetch_retry_delay(error.response, delay)
                if delay > backoff_left:
                    raise
                log.info("fetch_url returned HTTP %d; retry in %.2fs", status, delay)
            except httpx.TransportError as error:
                if attempt == _FETCH_RETRIES - 1 or delay > backoff_left or isinstance(
                    error, (httpx.UnsupportedProtocol, httpx.LocalProtocolError)
                ):
                    raise
            if delay > 0:
                time.sleep(delay)
                backoff_left -= delay


def fetch_url(url: str, prompt: str = "", offset: int = 0, raw: bool = False, evidence: bool = False) -> str:
    """Fetch a URL and return its content.

    A positive offset or raw=True reads the page verbatim from that offset.
    Evidence mode returns a short source or locally matched passages.
    Otherwise a prompt requests structured extraction, and no prompt reads raw.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        resp = _fetch_with_retries(url, headers)

        ct = resp.headers.get("content-type", "")
        if "html" in ct:
            parser = _TextExtractor(resp.url)
            parser.feed(resp.text)
            text = parser.get_text()
        else:
            text = resp.text.strip()

        if not text:
            return "(no readable content)"

        note = ""
        if evidence and not raw and offset <= 0:
            source_url = str(resp.url)
            if len(text) <= _RAW_CHAR_LIMIT:
                return f"Source: {source_url}\n\n{text}"
            excerpts = _targeted_excerpts(text, prompt, source_url)
            if excerpts:
                return excerpts
            note = (
                "[fetch_url note: No matching evidence passage found. This is the first page of extracted text. "
                "Continue with offset or use prompt mode for a broader extraction.]\n"
                f"Source: {source_url}\n\n"
            )
        elif prompt and not raw and offset <= 0:
            try:
                extraction = _summarize_content(text, prompt)
                if isinstance(extraction, str) and _EXTRACTION_THOUGHT.sub("", extraction).strip():
                    return extraction
                raise RuntimeError("summarizer: no visible extraction")
            except Exception as e:
                log.warning("fetch_url: summarizer %s, falling back to source text", type(e).__name__)
                excerpts = _targeted_excerpts(text, prompt, str(resp.url), extraction_failed=True)
                if excerpts:
                    return excerpts
                note = (
                    "[fetch_url note: structured page summarization was unavailable; "
                    "this is raw paginated text and may not contain the requested fact yet. "
                    "Use offset pagination to inspect more of the source.]\n\n"
                )

        # ── Raw / paginated mode ─────────────────────────────────────────────
        total = len(text)
        chunk = text[offset:]
        if len(chunk) > _RAW_CHAR_LIMIT:
            remaining  = total - offset - _RAW_CHAR_LIMIT
            next_offset = offset + _RAW_CHAR_LIMIT
            chunk = (
                chunk[:_RAW_CHAR_LIMIT]
                + f"\n\n[… {remaining:,} more chars — call fetch_url with offset={next_offset} to continue in raw mode]"
            )
        return note + chunk

    except httpx.TimeoutException:
        return f"Error: request to {url} timed out ({_FETCH_TIMEOUT_S} s)"
    except httpx.HTTPStatusError as e:
        return f"Error: HTTP {e.response.status_code} from {url}"
    except Exception as e:
        return f"Error fetching {url}: {e}"


def _strip_html(s: str) -> str:
    """Brave snippets/titles often contain `<strong>` highlight tags — drop them."""
    return re.sub(r"<[^>]+>", "", s or "").strip()


def _clean_search_text(s: str) -> str:
    """Keep tool output API-safe for provider round-trips (strip controls/surrogates)."""
    s = _strip_html(s or "")
    s = s.encode("utf-8", "replace").decode("utf-8")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def web_search(query: str, max_results: int = _SEARCH_DEFAULT_RESULTS) -> str:
    """Brave Search — return a numbered markdown list of title, URL, snippet.

    Use to discover URLs for `fetch_url` when none is at hand. `max_results`
    is clamped to [1, _SEARCH_MAX_RESULTS]. Returns a stable error string when
    the API key is missing or the request fails (so the model can react).
    """
    global _search_quota_key, _search_quota_until

    if not BRAVE_SEARCH_API_KEY:
        return "Error: web_search disabled — set BRAVE_SEARCH_API_KEY in .env"

    if _search_quota_key == BRAVE_SEARCH_API_KEY and time.monotonic() < _search_quota_until:
        return "Error: web_search quota exhausted (cached until the Brave usage window resets). Configure a new Brave Search plan or API key."

    q = (query or "").strip()
    if not q:
        return "Error: web_search needs a non-empty query"

    n = max(1, min(int(max_results or _SEARCH_DEFAULT_RESULTS), _SEARCH_MAX_RESULTS))
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": BRAVE_SEARCH_API_KEY,
    }
    params = {"q": q, "count": n}

    try:
        with httpx.Client(timeout=_BRAVE_TIMEOUT_S) as client:
            resp = client.get(_BRAVE_URL, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 402:
            # Brave uses 402 for exhausted monthly credits, distinct from a
            # transient 429 rate limit. Keep this actionable for the model/UI.
            try:
                detail = e.response.json().get("error", {}).get("detail", "")
            except ValueError:
                detail = "monthly usage limit exceeded"
            detail = detail or "monthly usage limit exceeded"
            _search_quota_until = time.monotonic() + config.BRAVE_SEARCH_QUOTA_COOLDOWN_S
            _search_quota_key = BRAVE_SEARCH_API_KEY
            return f"Error: web_search quota exhausted ({detail}). Configure a new Brave Search plan or API key."
        return f"Error: web_search HTTP {e.response.status_code}"
    except httpx.TimeoutException:
        return f"Error: web_search timed out ({_BRAVE_TIMEOUT_S} s)"
    except Exception as e:
        return f"Error: web_search failed: {e}"

    results = (data.get("web") or {}).get("results") or []
    if not results:
        return f"No results for {q!r}."

    lines = []
    for i, r in enumerate(results[:n], 1):
        title = _clean_search_text(r.get("title", "")) or "(untitled)"
        url = _clean_search_text(r.get("url", ""))
        snippet = _clean_search_text(r.get("description", ""))
        if len(snippet) > _SEARCH_SNIPPET_CHARS:
            snippet = snippet[:_SEARCH_SNIPPET_CHARS].rstrip() + "…"
        lines.append(f"{i}. {title} - {url}\n   {snippet}" if snippet else f"{i}. {title} - {url}")

    out = "\n".join(lines)
    if len(out) > _SEARCH_TOTAL_CHARS:
        out = out[:_SEARCH_TOTAL_CHARS].rstrip() + "\n… [truncated]"
    return out


SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "Read one web page with its retained links. For specific facts or exact wording, "
                "set evidence=true and name what to locate in prompt. For broad or exhaustive extraction "
                "set prompt and leave evidence off. Use raw=true or a positive offset to read page text "
                "in order. Call again with a link's URL to read that page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL to fetch.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": (
                            "What to locate in evidence mode or extract in prompt mode. "
                            "Name the entity and fact or specify the full scope to extract."
                        ),
                    },
                    "evidence": {
                        "type": "boolean",
                        "description": (
                            "Find verbatim passages without a summarizer. Short pages return in full. "
                            "On longer pages, supply a specific prompt or use offset to read further."
                        ),
                    },
                    "raw": {
                        "type": "boolean",
                        "description": (
                            f"Return extracted text (up to {_RAW_CHAR_LIMIT:,} chars) with any retained links. "
                            "Set to true to skip structured extraction at offset=0. Default: false."
                        ),
                    },
                    "offset": {
                        "type": "integer",
                        "description": (
                            "Character offset in the extracted text (default 0). "
                            "A positive offset returns raw text even with a prompt or raw=false. "
                            "Use the offset shown in the pagination note to continue."
                        ),
                    },
                },
                "required": ["url"],
            },
        },
    }
]

SCHEMAS.append({
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web (Brave Search API) for ranked links + short snippets. "
            "Use when you need a URL but don't have one yet — then call fetch_url "
            "on the most promising result for depth. Returns a numbered markdown "
            "list of title / URL / snippet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": (
                        f"Number of results to return "
                        f"(default {_SEARCH_DEFAULT_RESULTS}, max {_SEARCH_MAX_RESULTS})."
                    ),
                },
            },
            "required": ["query"],
        },
    },
})

FUNCTIONS = {"fetch_url": fetch_url, "web_search": web_search}
