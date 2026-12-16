# Agent System — Design Document

> **Authority**: This document is the canonical source of truth for expected system behavior. Anything the running system does that contradicts a statement here is a bug unless this document is explicitly updated first.

---

## 1. Overview

This is a personal AI assistant for Zafir, exposed as a web application. It runs a multi-turn agentic loop backed by a cascade of LLM providers, a persistent SQLite conversation store, and a long-term vector memory system. The assistant can fetch web pages, remember facts across sessions, and surgically edit its own system prompt.

**Core design priorities**
- Fast streaming responses with visible tool call steps in the UI
- Correct and complete context for the model on every turn (no silent data loss)
- Cheap-to-run: primary models are free-tier Google AI Studio; fallbacks are rate-limited free tiers
- Self-contained: no paid managed backends beyond **Qdrant** (typically local or your own container) and **API usage** for models/embeddings

---

## 2. Tech Stack

| Layer | Technology |
|---|---|
| Server | FastAPI (Python), served via uvicorn (gunicorn in prod) |
| LLM providers | Google AI Studio (Gemma 4), Cerebras, Groq |
| Gemini keys | **Tier-1** (`GEMINI_API_KEY`) — agent loop / `_clients`. **Free tier** (`GEMINI_API_KEY_FREE`) — Gemma 26B only; resolved at import to `config.GEMINI_API_KEY_FREE_RESOLVED` (fallback: `GEMINI_API_KEY`, one warning if free unset). |
| API adapter | OpenAI Python SDK (`AsyncOpenAI`), using Responses for the dedicated OpenAI route and Chat Completions for other providers |
| Conversation storage | SQLite (`data/history.db`) |
| Long-term memory | Mem0 + Qdrant (localhost:6333) |
| Memory embeddings | Google **Gemini Embedding** (`models/gemini-embedding-001` via `google-genai`; same `GEMINI_API_KEY` as chat). Dimensions default **768** (`GEMINI_EMBEDDING_DIMS`). No local `sentence-transformers` — suitable for small VPS RAM. |
| Memory LLM | Gemini API via mem0 (`MEM0_LLM_MODEL`, default `gemma-4-26b-a4b-it` — same `GEMINI_API_KEY` as chat; avoids Groq TPM limits on large extraction prompts) |
| Web UI | Vanilla JS + Marked (markdown) + KaTeX (LaTeX) |
| Streaming protocol | Server-Sent Events (SSE) |

---

## 3. Provider Chain

Providers are tried in order. The agent owns retries for chat calls and disables SDK retries. A connection error, HTTP 408, HTTP 409, or HTTP 5xx from the SDK request advances immediately to the next provider. If no provider responds, the agent can retry the transient failures, up to three attempts per provider. The first and second retries become eligible 1s and 2s after the preceding failure, counting time already spent trying other providers. An SDK request timeout advances immediately to the next provider and uses the short cooldown configured by `PROVIDER_STREAM_INTERRUPT_COOLDOWN_S`. HTTP 429 also advances immediately. For later requests, a usable quota `Retry-After` sets when that route can next run. Gemini can also supply a structured `google.rpc.RetryInfo` delay when there is no usable header. Missing or invalid hints and insufficient-quota responses use `PROVIDER_RATE_LIMIT_COOLDOWN_S` (default 60s). Overlapping failures preserve the later active cooldown. Payment, permission, and missing-model responses (HTTP 402, 403, 404) advance immediately and use their configured cooldown.

After an HTTP 503 while starting a chat request, new ordinary responsive turns try that model after other models for `PROVIDER_OVERLOAD_DEFER_S` seconds (default 10, 0 disables it). The deferred model stays available for sequential fallback and its normal retries. The preference returns to normal on expiry or when a later request to that model succeeds at opening. Stronger turns, quality mode, saved-tool recovery, and tool follow-ups keep their existing order. The signal applies to the specific configured model entry.

`PROVIDER_IDLE_READ_TIMEOUT_S` (default 20s) limits how long a provider read may wait for network data, including response headers and streaming body reads. Incoming bytes allow the stream to continue, so a turn can run longer than this interval. The connection timeout is 5s.

`PROVIDER_FIRST_OUTPUT_TIMEOUT_S` (default 12s, 0 disables it) gives each streaming attempt one deadline from starting the request to its first model text, reasoning, or tool-call fragment. HTTP headers, keepalives, role-only frames, and usage metadata do not extend it. The browser continues to receive waiting updates until model output starts. On timeout the agent closes that attempt and tries the next available provider using the same tool results.

After first model activity, `PROVIDER_FIRST_VISIBLE_TIMEOUT_S` (default 15s) bounds the wait for nonblank visible text, a native function name or argument fragment, an explicit refusal, or a length limit. Stronger turns, quality mode, and saved-tool recovery use `PROVIDER_STRONGER_FIRST_VISIBLE_TIMEOUT_S` (default 60s). Set either budget to 0 to disable that deadline. Hidden reasoning, whitespace, tool metadata, and progress updates do not reset the budget. Each attempt, including each side of a startup hedge, has its own deadline. On timeout the existing stream fallback can use another provider without rerunning completed tools. After useful output, the read-idle timeout governs the stream.

`PROVIDER_STARTUP_HEDGE_DELAY_S` defaults to 0. To try overlapping startup, set it to a positive number below the first-output timeout, such as 8 with the default 12-second timeout. On the first model call of an ordinary responsive streaming turn, the agent can start one available hosted fallback in a different provider pool if the first provider is still waiting to produce visible text or a native tool-call fragment at that delay. If opening that backup returns a quota, payment, or access error while the first provider is still running, one other eligible backup can fill its slot. At most two requests run at once. Hidden reasoning still satisfies the first-output deadline for its attempt. It keeps the race open, as do blank text and tool metadata without a function name or arguments. Visible text, a function name or argument fragment, an explicit refusal, or an output-length limit can settle the race. A tie goes to the first provider. A clean inline thinking-only reply remains eligible for repair if no racing attempt reaches one of these outcomes. The agent closes the other attempt before forwarding model output or executing any tool, and sends waiting updates while it selects a provider. A discarded request can still use provider quota. Providers in the same pool as the first candidate, local models, stronger requests, quality mode, saved-tool recovery, and later calls in the turn use serial startup.

If tools have returned in the current turn, all normal fallbacks fail, and a quota-limited provider gives an explicit retry hint within `PROVIDER_TOOL_RETRY_MAX_WAIT_S` (default 10s, 0 disables), the agent can retry that model request once. It waits only for the remaining delay and reuses the same model payload with the completed tool results. It spends one extra provider request per turn and does not dispatch those tools again. Initial model calls, oversized requests, and quota errors without a short retry hint fall through as usual. The browser shows a quota-wait status during longer recovery waits, and stopping the turn cancels the wait.

After an explicit Groq token-per-minute throttle on a tool step, if the other providers are exhausted and no short quota retry is available, the same one-attempt allowance can be used to finish from the collected evidence. If Groq reports fewer remaining tokens than the rejected request needed, the agent can also send the smaller request immediately instead of waiting to resend the full payload. A full retry already due on another provider still takes priority. The smaller request omits tool definitions and older turns. It keeps the current request, attachments, prefetched memory, and verbatim tool outputs, and presents those outputs as data for synthesis. The model can answer from that evidence or identify what it still needs. A tool request during synthesis fails before dispatch. The stored conversation continues to use the original tool calls and results.

If a stream closes without an answer, disconnects, or reports an API error before visible text or tool dispatch, the agent cools down that provider and continues the remaining attempts for that model step with the same messages. This includes error events in streams that opened with HTTP 200 and interruptions during an unfinished tool batch. Hidden reasoning can satisfy the startup deadline and still allow failover if the stream then fails. Failover uses no additional tool iteration. A provider that times out during the SDK request or interrupts the stream is excluded from attempts for that model step even when the cooldown is zero. After visible text arrives, an interruption ends the stream with an error and preserves the partial answer and completed tool exchanges.

`AGENT_PROVIDER_MODE` defaults to **`responsive`**: every request tries Gemma 4 26B first, then Groq, Gemma 4 31B, and Cerebras. This is intentionally a simple, low-latency prototype policy with no prompt classification; provider fallback happens only on errors or cooldowns. Set it to **`quality`** to use the older conservative policy: deep/ambiguous requests retain the 31B-first chain, while only obvious fast/current/inspection requests use the explicit faster-first order. `AGENT_PROVIDER_ROUTING_ENABLED` controls that heuristic only in `quality` mode.

A request with `stronger: true` promotes the provider named by `AGENT_STRONGER_PROVIDER`. Set `AGENT_STRONGER_FALLBACK_PROVIDER` to try one other configured route next, such as `openrouter-stronger` after `gemini-stronger`. The setting is empty by default. The chain then tries Gemma 31B and the ordinary responsive order, skipping duplicate route names and unavailable providers. Stronger turns can reach only the dedicated routes named in the primary and fallback settings. The same order applies to the saved-answer recheck action. Provider continuity and cooldowns still apply. Ordinary messages use the normal server policy.

Set `GEMINI_STRONGER_MODEL` to reserve a Gemini model for explicit stronger turns. For example, set it to `gemini-4-hydrogen` to keep Hydrogen's quota available for those turns. The provider is named `gemini-stronger` and uses `GEMINI_STRONGER_API_KEY` when set, or `GEMINI_API_KEY` otherwise. Ordinary turns and their fallbacks exclude this entry.

Set `OPENAI_STRONGER_MODEL` and `OPENAI_API_KEY` to try an OpenAI model such as `gpt-6.3-astra` on explicit stronger turns. The default stronger provider is the first configured entry in this order: `openai-stronger`, `gemini-stronger`, `openrouter-stronger`, then `gemini-gemma4-31b`. Set `AGENT_STRONGER_PROVIDER` to override it. This uses the [OpenAI Responses API](https://developers.openai.com/api/docs/guides/reasoning) with `OPENAI_STRONGER_EFFORT` set to `low` by default. It sends the existing conversation, memory, attachments, and function tools through the agent's normal dispatch and fallback path. Ordinary turns and their fallbacks skip this entry.

OpenAI requests use `store: false`. Responses function-call exchanges can carry opaque encrypted reasoning between requests in the same turn as long as the request prefix matches. Stored chat history uses the existing message format. The adapter sends a tool batch to the agent only after the API confirms completion. Incomplete replies use the existing length-limit or stream-interruption behavior.

Set `OPENROUTER_API_KEY` and `OPENROUTER_STRONGER_MODEL` to opt into a separate OpenRouter provider for explicit stronger turns. Start an evaluation with `z-ai/glm-5.3:free` and `OPENROUTER_STRONGER_EFFORT=low`. The effort is optional and must be supported by the selected model. To select an upstream endpoint, set `OPENROUTER_STRONGER_UPSTREAM` to its slug, such as `decart/fp4` for that free GLM route. A paid model ID such as `openai/gpt-6.3-astra` uses the account's OpenRouter credits. Ordinary turns never use this route.

OpenRouter Chat Completions requests require eligible zero-data-retention endpoints with data collection denied and support for the request parameters. A configured upstream restricts OpenRouter to that selection. A rejected request falls through to the agent's other providers for that turn. OpenRouter reasoning details, or reasoning text when details are absent, stay in memory for the ongoing tool turn and travel back only to OpenRouter. The browser receives the usual thinking status and visible text. [OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection) · [Reasoning replay](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

Set `GEMINI_CHAT_MODEL` to try a specific model, such as `gemini-4-hydrogen`, first in either mode. It uses `GEMINI_API_KEY` and falls through to the existing chain. The setting defaults to empty and affects chat only.

Set `GEMINI_CHAT_FALLBACK_MODEL` to add a separate model, such as `gemini-3.8-flash`, as a fallback with the same Gemini chat key. It follows the Groq and Cloudflare entries when configured in responsive mode or the fast order under quality mode. In the conservative quality order it follows the four default providers. It can continue an in-progress tool turn using the current messages and completed results. The option is empty by default. It needs a Gemini chat key and a model ID distinct from the other Gemini chat entries. Each model has its own cooldown. Models that use the same key still share the Gemini project.

Set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` to add a provider with a separate Workers AI quota. It uses the [Workers AI Chat Completions endpoint](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/) and defaults to the text model `@cf/openai/gpt-oss-120b`. Set `CLOUDFLARE_MODEL` to override it. Cloudflare follows Groq in responsive and fast quality order. In the conservative quality order it follows the default providers and any Gemini fallback. It receives the original context and native tool messages. For its request only, the agent joins text-only content parts and uses an empty string on tool calls that carry no assistant text. Content parts containing images are passed through for the selected model to accept or reject. Existing local tool execution handles the calls and passes the results back to the model.

Set `KILO_FREE_MODEL` to a tool-capable model from the [Kilo Gateway catalog](https://ai-gateway.kilo.ai/api/v1/models) with a `:free` suffix, or use the rotating `kilo-auto/free` route. The setting is empty by default. It adds Kilo after the other hosted providers and before the optional local model in either mode. Set `AGENT_STRONGER_PROVIDER=kilo-free` to try it first on stronger turns. Kilo receives the same chat context and tool results as other hosted providers and every request is anonymous. Kilo documents a limit of 200 model requests per hour per IP. Each tool follow-up uses another request, and available free models can change. Use NVIDIA free and Auto Free routes only with synthetic or public data under [Kilo's free-model terms](https://kilo.ai/docs/gateway/models-and-providers#free-models). See [Kilo authentication](https://kilo.ai/docs/gateway/authentication) and [usage limits](https://kilo.ai/docs/gateway/usage-and-billing).

Kilo can put raw Nemotron tool syntax in the answer text. The agent treats the observed `<|open|>argument key="` opener outside backtick code as an invalid tool response. Before visible text, the next configured provider can continue the turn. After visible text, the stream saves the clean partial reply and reports the failure. Examples in backtick code remain readable. Only native tool calls can execute.

The configured order starts each new user turn. After a model produces a tool step, its client gets first chance to continue that turn. Cooldowns still apply, and the remaining clients keep their configured fallback order. A model also gets first chance to repair its own thinking-only response.

If a provider rejects a request because its input is too large, the adapter can retry that provider once with a compact system prompt and only the active user turn, including attachments, ambient memory, and verbatim tool results. An explicit size rejection can also arrive as HTTP 429. It follows the size recovery path without placing the provider in quota cooldown. After the provider accepts the smaller context, later model calls to that provider in the same turn use the same context policy with all newly completed tool results. Other providers and future user turns start with full context again. The model request changes without editing the stored transcript.

| Priority | Name | Model | Notes |
|---|---|---|---|
| 1 | `gemini-gemma4-26b` | `gemma-4-26b-a4b-it` | Responsive default — MoE, 3.8B active params, very fast |
| 2 | `groq` | `openai/gpt-oss-120b` | Fallback — free-tier limits apply; override with `GROQ_MODEL` |
| 3 | `gemini-gemma4-31b` | `gemma-4-31b-it` | Quality fallback — dense model, stronger reasoning and tool use |
| 4 | `cerebras` | `gpt-oss-120b` | Fallback — account quota dependent; override with `CEREBRAS_MODEL` |

Hosted providers that require credentials are silently skipped at startup when their API key is missing.

Set `GROQ_REASONING_EFFORT` to `low`, `medium`, or `high` to tune the configured Groq GPT-OSS 20B or 120B, Qwen 3.8 27B, or Muse Spark Open model. An unset or invalid value uses the provider default. When an effort is configured for Qwen, Groq returns reasoning separately from answer text so the model can continue using native tools and the browser can show thinking progress. The setting applies to every Groq completion call, including evaluation runs, retries, and tool follow-ups. Other providers and model IDs keep their existing request format. [Groq reasoning options](https://console.groq.com/docs/reasoning)

Set `GROQ_FALLBACK_MODEL=openai/gpt-oss-20b` to try a second Groq model after the primary Groq route is unavailable. The option defaults to empty and uses the existing `GROQ_API_KEY`. An identical model ID is ignored. The second route has its own model cooldown and can finish a tool turn with the completed results. It honors the same reasoning effort and keeps both Groq routes in the same startup hedge pool. This can help with model-specific throttling. An account-wide limit or outage can affect both. [Groq rate limits](https://console.groq.com/docs/rate-limits)

To use a local OpenAI-compatible Chat Completions server as a final fallback in either mode, set `AGENT_LOCAL_BASE_URL` (including `/v1` where the server requires it) and `AGENT_LOCAL_MODEL`. The server must be reachable from the agent process. Set `AGENT_LOCAL_API_KEY` if that server uses bearer authentication. The agent sends the normal messages and tool definitions. The runtime and model must support native tool calls and report `finish_reason="tool_calls"` before the agent dispatches that batch. The local model participates in the same turn affinity and request limits as the other providers. Memory embeddings and background summaries still use their existing services.

The **Gemma 26B summarizer** (`summarizer.summarize_gemma`) is not part of that chain: HTTP calls use `config.GEMINI_API_KEY_FREE_RESOLVED` (from `GEMINI_API_KEY_FREE` or fallback — see table above). That keeps summarization on a separate key/quota when configured.

If no provider can complete a model step, the report lists each provider's outcome and offers up to two suggestions. It distinguishes quota or rate limits, oversized input, billing issues, unavailable providers, and timeouts. It marks providers skipped during cooldown separately and says when the step sent no requests. With no configured providers, it explains how to set up an API key. The report uses short provider names and leaves raw API diagnostics in server logs.

Exhaustion during provider selection raises `ProviderExhausted`, a `RuntimeError` subclass. `POST /chat` returns HTTP 500 with the report in `detail`. Streaming sends the report in the existing `error` event and retains completed tool exchanges in history.

An explicit completion token limit is reported as an incomplete reply. Streaming retains any visible partial text and completed tool exchanges. A tool batch cut off by the limit stays unexecuted. The synchronous endpoint returns HTTP 500 with the length-limit detail.

**Provider used** is available in the API response, stream completion event, and latency samples. Chat bubbles omit the provider label.

### 3.1 Gemini Authentication

Gemini chat calls use Google's OpenAI-compatibility endpoint (`/v1beta/openai/`) via `AsyncOpenAI` and authenticate with a bearer token. The native Gemini summarizer and token-count requests send their keys in the `x-goog-api-key` header so URLs in request errors do not carry the key.

> Historical note: an earlier `gemini_client.py` translated to/from the native `/v1beta/models/` REST API (`?key=` param) when AI Studio's `AQ.`-prefix keys could not authenticate via Bearer. That adapter has been removed; if a future key format breaks compat again, reintroduce a thin native client behind a flag rather than silently regressing.

---

## 4. Agentic Loop

Both `/chat` (non-streaming) and `/chat/stream` (SSE streaming) share the same logical loop. The loop runs up to `MAX_TOOL_ITERATIONS = 30` iterations before giving up with a "Reached max tool iterations" error.

### 4.1 Per-iteration flow

```
1. Call LLM with current messages (system prompt + full history + user message + any tool results so far)
2. If the LLM response contains tool calls:
   a. Append the assistant message (with tool_calls)
   b. Execute tool calls: **in parallel** when every call is read-only and in the
      server's safe set (`workspace_read`, `workspace_grep`, `lsp_go_to_definition`,
      `lsp_find_references`, `lsp_outline`, `lsp_workspace_symbols`, `web_search`,
      `fetch_url`, `youtube_transcript`, `recall`, `list_memories`); otherwise
      **sequentially** in model order. (`AGENT_PARALLEL_TOOL_CALLS` gates both
      the API `parallel_tool_calls` hint and server-side concurrency.)
   c. Append tool results to messages (with full content)
   d. If a tool result exceeds 8,000 chars, start a background summarization task
       (does NOT block — runs concurrently during later LLM calls in this turn)
   e. Continue to next iteration (go to step 1)
3. If the LLM response has no tool calls:
   a. Strip thinking blocks / streaming finalize; repair if needed
   b. Resolve any finished history-summarization tasks (in-place swap to
      `[history summary of …]` for completed tasks only) — see §6.5
   c. Return/emit the final response
4. If max tool iterations exceeded: resolve finished summaries, then return error
```

**Streaming tool-call accumulation (`run_stream`):** Some OpenAI-compatible providers (notably Gemini) may reuse the same per-chunk `index` while streaming several different tools in parallel. The server **splits** consecutive distinct **registered** tool names into separate slots and routes `function.arguments` deltas to the matching `tool_call_id` when present, otherwise to the same-index slot whose accumulated arguments are not yet valid JSON — avoiding concatenated names like `workspace_readworkspace_grep` and merged argument blobs across tools.

Some Gemini models return an opaque thought signature alongside a native tool call. Both chat paths send it back with that call when the same model client continues the turn. The signature stays out of persisted history, tool arguments, and other providers' requests.

A streamed tool batch executes only after the provider sends a terminal `tool_calls` finish reason, or an explicit `stop` from a hosted provider. Gemini's OpenAI-compatible endpoint can use `stop` for a complete batch. Every call must have a name and JSON object arguments. An empty argument field is accepted as `{}` after an explicit finish. If a stream ends early or returns invalid arguments, the entire batch is discarded before tool events or execution. Before any visible answer text, the agent can retry that step with a fallback using the original context and all preceding completed tool results.

In non-streaming chat, decoded tool arguments that are valid JSON but are not an object receive a tool error under the original call ID. The agent can continue the turn and correct the call without dispatching the malformed arguments.

A validated `tool_calls` finish lets tools start immediately. While they run, the agent gives trailing usage and stream frames up to 100 ms to arrive, then closes the response before the next model request. A late disconnect does not undo the accepted batch. Hosted batches that report `stop` use the existing end-of-stream path.

Both chat paths reuse a successful `web_search` or `fetch_url` result when the same tool and arguments recur within the current user turn, including after a provider handoff. Parallel duplicates share one request. Each tool call still receives the verbatim result under its own call ID. A different query, prompt, pagination offset, or mode runs independently. Failed, empty, or degraded reads can be retried in later tool steps. Writes, shell commands, and other potentially mutating tools clear the cache, and new user turns start fresh.

Streaming publishes each tool result as it becomes available, including when a later read finishes first in a parallel batch. The model and stored transcript receive the completed batch in the original call order. A batch with a write or other stateful tool still runs sequentially.

**Critical invariant (precise):** For each tool-result message, **every** LLM call in the **same user turn** that runs **after** that message was appended sees the **full, unsummarized** text. In-place summary swaps run **only** when the turn is finishing (no more tool rounds in step 3, or step 4) — **not** between tool iterations. Therefore:

- **Same assistant `tool_calls` batch:** Unchanged — all results from that batch are full on the next `_call`.
- **Chained tools across iterations (A then B):** The `_call` after B is appended still sees **A and B both raw**. After the final text reply, finished summaries may replace large tool rows before persist; unfinished tasks stay pending for `main.py`'s finalizer.
- **Across user turns:** Replay may show `[history summary of …]` for prior turns as before.

The ordering guarantee that must never regress: `_apply_finished_summaries` must **not** run between step 1 and the next tool execution round — only at turn end (or from `main.py` after persist). The model must never receive a summary **instead of** raw text for a tool result on a `_call` that happens **before** the turn's final no-tools reply. Pinned by `test_raw_tool_content_preserved_even_when_summary_wins_race` and `test_multi_iteration_tools_prior_results_stay_raw_until_turn_end`.

### 4.1.1 Post-edit verification (`workspace_search_replace`)

When `workspace_search_replace` **succeeds** (result starts with `updated `) on a **`.py`** path under `WORKSPACE`, the harness **appends** extra text to the **same** tool result message (no extra model round):

- **`ruff check <file>`** — when `AGENT_POST_EDIT_VERIFY` is true (default). The harness runs Ruff with **`--output-format=json`** (falling back to plain text if JSON is unavailable). Invokes `ruff` on `PATH` when present, otherwise **`python -m ruff`**. If **11 or more** diagnostics are returned, a **summary** block is prepended (counts grouped by rule code + message, e.g. many identical `F821` lines collapse to one line with an occurrence count). Each detail line is prefixed with **`[*]`** when Ruff attached an automatic **fix**; for those, the harness adds **`old_string` / `new_string` snippets** derived from the fix edit range and replacement text so the model can often apply `workspace_search_replace` without re-reading the file. Output is capped (~8k chars) so history summarization behavior stays predictable.
- **Scoped `pytest`** — only when `AGENT_POST_EDIT_PYTEST` is true (default **false**). The server looks for `tests/test_<stem>.py` and `tests/<stem>_test.py` matching the edited file’s basename, **or** runs the touched file itself when it lives under `tests/`. Runs `python -m pytest -q --tb=line <paths…>` from the **repository root** (same cwd semantics as CI). This is intentionally conservative so routine edits do not launch the full suite unless opted in.

Timeouts are bounded by `AGENT_POST_EDIT_VERIFY_TIMEOUT` (seconds, default 120). This is a **harness-side** check (Cursor-like “see diagnostics after save”); the model should still fix issues before declaring the task done.

### 4.2 Thinking blocks

Models may emit reasoning inside `<thought>`, `<think>`, `<thinking>`, `<redacted_reasoning>`, or `<redacted_thinking>` blocks. These are stripped before the response is shown to the user or stored in history.

In **non-streaming mode**, `_visible_after_think()` strips all closed reasoning blocks via regex.

In **streaming mode**, `_ThinkStripper` processes chunks in real-time:
- State machine: `scanning → buffering → scanning` (loops — closing tag returns to `scanning` so multiple interleaved thinking/output/thinking cycles are all handled correctly)
- Buffers content inside thinking tags; passes through only visible content
- Emits `thinking_chars` events to the UI while buffering (drives the animated thinking indicator). The UI throttles DOM writes to at most one per 100ms via `performance.now()` so rapid events cannot starve the renderer.
- Emits `thinking_done` when the `buffering → scanning` transition fires (i.e., the closing tag is received). This is necessary because the model may not emit any visible text token immediately after closing its thinking block — without `thinking_done` the counter would freeze at its last value during the generation gap. The UI reacts by clearing the count label while keeping the animated dots visible, so the indicator remains accurate until the first `text_chunk` arrives and `_hideThinking()` is called.
- Note: `_ThinkStripper` handles `thought|think|thinking` tags only; `redacted_reasoning` and `redacted_thinking` are only handled post-stream by `_visible_after_think`. Streaming models that emit those longer forms may pass them through raw. (Known limitation.)

When a provider reports native reasoning separately from answer text, the agent surfaces a generic thinking status and keeps the reasoning hidden. After an inline thinking block closes, the UI shows that the answer is being prepared. The agent continues sending periodic progress while either phase waits for the first visible text or a tool call. These updates use the existing status interval and add no inference requests.

### 4.3 Repair call

If the model's response is non-empty in raw form but produces no visible text after thinking-block stripping (e.g., the entire response was inside a reasoning block), the system sends a follow-up prompt (`_REPAIR_USER`) asking the model to re-emit just the user-visible answer. The repair uses non-streaming and disables tools.

See §11 for the repaired streaming edge case and the summarizer model choice, pinned by `tests/test_agent_loop.py::test_streaming_repair_triggers_on_thinking_only` and `tests/test_agent_helpers.py::test_summarize_for_history_uses_gemma_26b`.

---

## 5. Tool System

Tools are registered in `tools/__init__.py`. Adding a new tool requires only creating a module with `SCHEMAS` and `FUNCTIONS` dicts and importing it there.

All tools are called synchronously. `fetch_url`, `web_search`, `youtube_transcript`, the Mem0 tools (`remember`, `recall`, `list_memories`, `delete_memory`), `shell_exec`, `workspace_search_replace`, and the Pyright LSP tools (`lsp_go_to_definition`, `lsp_find_references`, `lsp_outline`, `lsp_workspace_symbols`) are classified as blocking sync tools (`_BLOCKING_SYNC_TOOLS`) and are run in a thread via `asyncio.to_thread()` to avoid blocking the event loop.

The model is instructed to use native API `tool_calls` only — no XML or fenced-code tool invocations.

### 5.1 Memory tools (`tools/memory.py`)

Backed by Mem0 + Qdrant. Qdrant host/port are read from `QDRANT_HOST` / `QDRANT_PORT` env vars (defaulting to `localhost:6333`); prod typically sets `QDRANT_HOST=qdrant` inside docker-compose. `docker-compose.yml` is gitignored because dev/prod topologies differ. Embeddings use the **Gemini Embedding API** (`GEMINI_API_KEY`, model `GEMINI_EMBEDDING_MODEL` defaulting to `models/gemini-embedding-001`, `GEMINI_EMBEDDING_DIMS` default 768). Vectors are stored under collection `MEM0_QDRANT_COLLECTION` (default `agent_memories_gemini` — new name so a prior local 768-d HuggingFace index is not reused). Mem0 uses the **Gemini** LLM provider (`MEM0_LLM_MODEL`, default **Gemma 4 26B MoE** `gemma-4-26b-a4b-it`) for memory extraction/processing — same `GEMINI_API_KEY` as the agent. This avoids Groq free-tier **tokens-per-minute** failures when the extraction prompt is large. Override with `MEM0_LLM_MODEL` (e.g. `gemma-4-31b-it`) if needed. Memory tools run in a worker thread (`asyncio.to_thread`) like `fetch_url` / `web_search` so the async event loop is not blocked during embedding or Qdrant I/O.
Ambient memory prefetch is enabled by default. Before the first model call of a turn, the agent makes one semantic search. Its query starts with the current typed request, or attachment text when there is no typed text. The query keeps the beginning and end of long requests within 2,000 characters. When the current text is 400 characters or less, it also keeps up to 400 characters of typed text from the preceding user request so a short follow-up can reuse its topic. It includes up to 200 characters from the preceding assistant reply. Tool calls and tool output stay out of the query. The model receives the original request and attachments in full. Empty queries skip the lookup. The agent injects up to `MEMORY_PREFETCH_TOP_K` semantic results above `MEMORY_PREFETCH_THRESHOLD`. The outer lookup is bounded by `MEMORY_PREFETCH_TIMEOUT_S` (default 1.5 seconds). Set `MEMORY_PREFETCH_ENABLED=false` to skip both ambient reads. Explicit memory tools remain available regardless of this setting.

The user can pin up to four saved memories of up to 500 characters each in the Memories panel. A pin changes metadata on the existing Qdrant record. The text and embedding stay intact. Ambient prefetch reads pinned text directly from Qdrant in parallel with semantic recall and includes it first, deduplicated against matches. The pin read has a 250 ms deadline within the overall prefetch budget. Either read can contribute results when the other fails or times out. This keeps pinned facts available when Gemini embeddings fail and Qdrant is reachable. Unpinning stops automatic inclusion and the memory remains eligible for normal recall. Deleting a memory removes its pin with the record. Pins apply across sessions and the assistant follows current corrections in the conversation.

Mem0 can use an auxiliary Qdrant collection to boost memories that share a query entity. Before that optional work, the agent checks for a matching record in the current memory scope. A missing or empty entity index contributes no boost, so the agent skips its extra embedding calls. Populated indexes and failed checks use the regular Mem0 search. Semantic retrieval and any keyword scoring run as usual. The check reads Qdrant each time so entity records added later can affect the next search.

Explicit memory operations are bounded by `MEMORY_TOOL_TIMEOUT_S` and return a tool error on timeout; the underlying synchronous work may finish in its worker thread.

All memories are stored under the single user ID `"user"`.

The production image installs and checks Mem0's English spaCy pipeline during the build. This keeps the first memory lookup from triggering a model download in the running server. For local memory testing, install the pipeline with `python -m spacy download en_core_web_sm` if it is missing.

| Tool | Description |
|---|---|
| `remember(content, category)` | Store a durable fact. Categories: `user`, `preference`, `fact`, `project`. Prefer **atomic memories** (one distinct fact/preference per call) unless points are inseparable, to improve retrieval precision. Only for facts worth recalling in a future conversation. Implementation uses Mem0 **`infer=False`** so the exact string is embedded and written to Qdrant; Mem0’s default **`infer=True`** path uses an LLM to extract facts and can persist nothing if extraction fails, which made `recall` / `list_memories` look empty despite a “Stored” reply. |
| `recall(query)` | Semantic search over stored memories. Returns up to 5 results. |
| `list_memories()` | List all memories with IDs and categories. |
| `delete_memory(memory_id)` | Delete a specific memory by full ID. |

Prefetched memories appear as a labeled user-role context block immediately before the current user message. The assistant applies relevant preferences and learning context quietly. It uses targeted `recall` when the user asks for a memory lookup or before asking the user to repeat a needed detail they may have shared. If targeted recall leaves the detail unclear, the assistant asks a focused question. Recall queries name the specific missing fact.

The assistant uses `remember` for durable information grounded in what Zafir says, demonstrates, or asks to save. Each call stores one independently useful fact, preference, project decision, or learning-level note. Related tutoring progress can form one coherent note. The assistant can save demonstrated learning progress proactively and skips transient Q&A and trivia. When familiarity matters and the available evidence is thin, the assistant asks one focused question.

During a turn, `remember` acknowledges text already in prefetched memory, or an identical successful save in the same category, without contacting the store again. Leading and trailing whitespace are ignored for this comparison. The tool call and its acknowledgment still appear in the turn history. An unconfirmed save can be retried. A `delete_memory` call clears the turn's duplicate check because the tool identifies records by ID and the prefetched block contains only text.

If Qdrant is unreachable, memory tool calls fail with an exception caught by the tool executor, which returns the error string to the model.

**Dependency:** `mem0ai` is pinned to **2.x** (`requirements.txt`: `mem0ai[nlp]>=2.0.0,<3`). Version 2 uses `Memory.search(..., filters={"user_id": "..."}, top_k=...)` and `get_all(filters={...})`; version 1 used `user_id=` / `limit=` instead — mixing code written for one major with the other produces runtime errors. The `[nlp]` extra installs spaCy so mem0’s optional lemmatization path does not warn on every import.

### 5.2 Web tools (`tools/web.py`)

Two tools live here: **`fetch_url`** for retrieving and reading a known URL, and **`web_search`** for discovering URLs when the model has none.

#### 5.2.1 `fetch_url(url, prompt, offset, raw, evidence)`

Fetches a URL and returns its content. HTML extraction preserves usable HTTP(S) destinations alongside their link text. Relative links resolve against the final page URL after redirects. Extraction omits same-page fragment links, non-web links, and malformed or credential-bearing destinations. It skips destinations longer than 1,024 characters and adds at most 4,000 characters of link annotations per page. Reading a linked page requires a separate tool call.

**Structured extraction** applies when `prompt` is provided at `offset=0` with `raw=False` and `evidence=False`:
1. Fetch the URL with a browser-like User-Agent
2. Parse HTML using `_TextExtractor`, preserving body text, block-level newlines, and link annotations while excluding `script`, `style`, `nav`, `header`, `footer`, `aside`, and `noscript` sections
3. Truncate the extracted content to 256,000 characters if needed
4. Send the extracted text and the caller's prompt to the shared Gemma 4 26B summarizer used by `_summarize_for_history` (see §2 for key configuration)
5. Return the summarizer's extracted/structured response (up to 8,192 output tokens)

The summarizer gives the model exactly what it asked for rather than a raw HTML dump. The prompt should describe what to extract (e.g., "list all albums in chronological order").

**Evidence mode** applies with `evidence=True` at offset zero. Give it a focused prompt with the entity and fact to locate. It returns the complete extracted text if it fits in 8,000 characters. For longer pages it uses the same passage search described below, or returns the first raw chunk with an offset if no passage qualifies. It includes the final source URL and makes no summarizer call. Treat excerpts as partial coverage. Use raw pagination to check a qualification or structured extraction when a broad scan requires more of the page.

**Raw/paginated mode** applies when `raw=True`, `offset` is positive, or neither a prompt nor evidence mode is supplied. An explicit raw request or positive offset takes precedence over evidence mode.
- Returns up to 8,000 characters of extracted text, including any retained link annotations, starting from `offset`
- Appends `[… N more chars — call fetch_url with offset=M to continue in raw mode]` when more text remains
- After a raw result, including a fallback from failed extraction, pass the advertised offset to continue. The same prompt may be carried forward. Any positive offset skips Gemma extraction even when `raw=False`.

Prompt mode exposes the summarizer to up to 256,000 characters of extracted text. To run a separate structured extraction within that window, use a targeted prompt with `offset=0` and `raw=False`. Use raw pagination to read beyond the extraction window.

The model can always paginate regardless of whether a pagination note is visible. The note exists only as a convenience hint; it is preserved through history summarization specifically so the model doesn't lose track of where it left off.

Fetching allows up to four attempts for transient network errors, HTTP 408, 425, 429, and 5xx. Other HTTP errors return immediately, including access denials and missing pages. The default backoff is 1, 2, and 4 seconds. For HTTP 429 and 503, a valid `Retry-After` in seconds or HTTP-date sets the delay. Backoff has a total budget of 20 seconds per call. If another delay would exceed that budget, the tool returns the error so the agent can try another source.

Interactive extraction makes one Gemma request with an 8-second network timeout. If extraction raises or yields no visible text, `fetch_url` uses the page text it already fetched. For pages longer than 8,000 extracted characters, the excerpt search takes up to 24 distinct terms from the first 4,000 characters of the explicit prompt, dropping short and common words and generic extraction instructions. It looks for whole terms in the first 512,000 extracted characters.

Passages with more distinct matching terms rank first, with rarer terms breaking ties. URL destinations are ignored for scoring so link paths cannot create matches. A passage with just one distinct term needs a prose-like line containing that term and at most 24 occurrences of the term in the search window. This reduces false matches from isolated menu labels and repeated page vocabulary.

The tool returns up to three non-overlapping excerpts and caps the entire response at 4,000 characters. Each excerpt is a verbatim slice of the same text used for raw pagination, with any retained links in that slice. Excerpts leave room for a following paragraph that may qualify the match. Each edge can extend up to 120 characters to keep a line intact. Lines that extend farther can still be clipped. The result labels the excerpts, gives the final source URL, and reports zero-based, end-exclusive character ranges. Pass an excerpt's start as `offset` to inspect the surrounding source in raw mode.

This lexical search can miss synonyms, inflections, and evidence outside the search window. It evaluates at most one excerpt candidate per 300 characters, and nearby matches may cover the same passage. Short pages and long pages without a qualifying match use the raw fallback and its pagination note when needed. History and title summarization retain their separate background retry behavior.

#### 5.2.2 `web_search(query, max_results=5)`

Returns a numbered markdown list of `title — url` plus a short snippet (≤ 240 chars), backed by the **[Brave Search API](https://api.search.brave.com/)** (free tier; bring-your-own key via `BRAVE_SEARCH_API_KEY` in `.env`). Additive to `fetch_url` — the model uses search to find URLs and then `fetch_url` for depth.

- `max_results` is clamped to `[1, 10]` (default 5). Snippets and titles have HTML highlight tags stripped.
- If `BRAVE_SEARCH_API_KEY` is unset, the tool returns the stable error string `"Error: web_search disabled — set BRAVE_SEARCH_API_KEY in .env"` so the model can react. HTTP / timeout failures also return short `Error: …` strings.
- A Brave HTTP 402 quota error is cached for `BRAVE_SEARCH_QUOTA_COOLDOWN_S` so repeated calls during the same exhausted usage window do not waste requests; the returned error remains actionable.
- Single endpoint (`/res/v1/web/search`), 10 s timeout, no retry — Brave's free tier is rate-limited and one failure is enough signal for the model to switch strategies.

### 5.3 Shell tool (`tools/shell.py`)

| Tool | Description |
|---|---|
| `shell_exec(command, timeout)` | Execute a shell command in a persistent bash session; returns combined stdout+stderr |

**Architecture — single long-lived bash process:**

A single `subprocess.Popen(bash)` is started on first use and reused for all subsequent calls. All calls are serialized via `threading.Lock`. State — environment variables, working directory, installed packages — carries over between calls. stderr is merged into stdout so the model sees error messages inline.

**Workspace:**

The shell starts in `WORKSPACE` (resolved from the `AGENT_WORKSPACE` env var; default `<project-root>/workspace`). The directory is created automatically on first use. In production, bind-mount it to a host directory so files survive container rebuilds; the shell process itself may be lost on redeploy but files in the workspace are unaffected.

**Output and exit codes:**

- Non-zero exit codes are appended as `(exit code N)` after the output.
- Commands with no output return the string `"(no output)"`.
- Output exceeding 1 MB triggers a hard cap: the shell is restarted and a truncation notice is appended. Normal outputs that exceed 8 000 chars are summarized by the existing agent-loop history summarizer (§6.5) before storage, just like all other tools.

**Timeout:**

Default timeout is 30 seconds (overridable via `AGENT_SHELL_TIMEOUT` env var or per-call `timeout` parameter). On timeout the shell is killed and restarted for the next call. The system prompt instructs the model to increase `timeout` for long-running tasks (package installs, builds) and to use non-interactive flags for commands that would otherwise wait for user input.

**Shell restart:**

If the shell process dies unexpectedly (e.g., OOM kill), `_ensure_shell()` detects it on the next call (via `Popen.poll()`) and starts a fresh shell. The new shell always starts in `WORKSPACE`.

**Sentinel mechanism and CWD tracking:**

Every command is appended with `__rc=$?; echo "<sentinel>:$__rc:$(pwd)"` on a separate line. A background reader thread feeds stdout lines into a `queue.Queue`; `shell_exec` reads until it sees the sentinel, parses the exit code, and updates the module-level `_shell_cwd: Path` from the embedded `$(pwd)`. A new queue is created each time the shell is restarted so reader threads from prior processes cannot contaminate the new session.

The current shell CWD is exposed as `get_shell_cwd() -> Path` and consumed by the workspace edit tool (§5.4) so that path arguments resolve consistently with what the shell sees.

**Network:** Allowed (curl, pip, git, etc.). No allowlist — single trusted operator deployment.

**Env vars:**

| Var | Default | Purpose |
|---|---|---|
| `AGENT_WORKSPACE` | `<project-root>/workspace` | Workspace directory path |
| `AGENT_SHELL_TIMEOUT` | `30` | Default per-command timeout (seconds) |

### 5.4 Workspace edit tool (`tools/workspace_patch.py`)

| Tool | Description |
|---|---|
| `workspace_search_replace(path, old_string, new_string, replace_all?)` | Primary code-edit tool: exact substring replace in a workspace file |

**Path resolution:** `path` is resolved relative to the shell's current working directory (`get_shell_cwd()`, updated after every `shell_exec` call via the sentinel — see §5.3). If the shell has `cd myproject/`, passing `"main.py"` finds `workspace/myproject/main.py`. Passing `"src/util.py"` from the same cwd finds `workspace/myproject/src/util.py`. All resolved paths are security-checked to remain within `WORKSPACE`; absolute paths and `..`-escapes are rejected.

**Usage contract:** This is the exclusive way to edit workspace files. The system prompt prohibits `shell_exec` + echo/heredoc/cat as a substitute — the patch tool is escape-safe and explicit about what it's changing.

Read current file contents with `shell_exec` before editing and copy `old_string` verbatim (indentation/newlines must match). The tool rejects ambiguous matches unless `replace_all=true`. Writes are atomic (temp file + `os.replace`). Runs via `asyncio.to_thread` like other blocking sync tools.

### 5.5 YouTube transcript tool (`tools/youtube.py`)

| Tool | Description |
|---|---|
| `youtube_transcript(video_id, prompt, offset, raw)` | Fetch the plain-text transcript of a YouTube video via the Supadata API |

Requires `SUPADATA_API_KEY` in `.env`. When unset, returns the stable error string `"Error: youtube_transcript disabled — set SUPADATA_API_KEY in .env"`.

Accepts a bare video ID (e.g. `dQw4w9WgXcQ`) or any YouTube URL form (watch, youtu.be, shorts, embed); the helper `_to_url` extracts the 11-char ID and constructs a canonical watch URL for the Supadata client. Timestamps are not exposed — plain text only.

**Default (summarizer) mode** — when `prompt` is provided and `raw` is not set:
1. Fetch the full plain-text transcript via `supadata.Supadata.transcript(url, text=True)`
2. Truncate to 128,000 characters if needed
3. Pass the transcript + prompt to `summarizer.extract_with_gemma` (same single-attempt Gemma 4 26B helper as `fetch_url`)
4. Return the summarizer's focused response

If the summarizer fails, falls back to raw mode with an explicit note that the transcript may be incomplete (and logs a warning).

**Raw/paginated mode** — when `raw=True` or no prompt given:
- Returns up to 8,000 characters starting from `offset`
- Appends a pagination note: `[… N more chars — call youtube_transcript with offset=M to continue]`

Runs via `asyncio.to_thread` (`_BLOCKING_SYNC_TOOLS`) because the Supadata SDK uses `requests` synchronously.

### 5.6 Pyright LSP navigation (`tools/lsp_navigation.py`)

**Purpose:** Cursor-style **structured code navigation** for the agent workspace — go-to-definition, find references, file outline, and workspace symbol search — without reading whole files or chaining many blind greps.

**Server:** **Pyright** over JSON-RPC stdio (`pyright-langserver` binary from the npm **`pyright`** package). Default command is a JSON argv array:

`["npx","-y","--package=pyright","pyright-langserver","--stdio"]`

There is **no** standalone `pyright-langserver` package on npm; `npx -y pyright-langserver` 404s. Override with **`LSP_PYRIGHT_COMMAND`** (JSON array of strings) if Pyright is installed elsewhere (e.g. a global `pyright-langserver` on `PATH`).

**Workspace root:** The language server’s `rootUri` is the shell’s current working directory (`get_shell_cwd()`), same path basis as `workspace_read` / `workspace_grep`. If the user `cd`s into a subproject, Pyright indexes that tree. The process is **restarted** when `get_shell_cwd()` changes (one session per cwd).

**Security / output:** Definition and reference **targets outside** `WORKSPACE` (stdlib, site-packages) are not printed as raw host paths; the tools return a one-line note instead. Reference lists, workspace-symbol hits, and outline depth are **capped** in code (96 / 120 / 400 rows) so Pyright payloads stay predictable; very large tool rows still flow through the usual §6.5 summarization when persisted.

**Anchor column:** `lsp_go_to_definition` and `lsp_find_references` resolve the requested **1-based** `line` / `column` (same convention as `workspace_grep` / `workspace_read`) to an LSP position by **snapping**: on `def` / `async def` / `class` lines, `column=1` or any position **before** the defined name snaps to that name (so line-start does not land on `async` / `def`). Otherwise the cursor snaps to the containing identifier, skipping Python keywords when the position would otherwise hit a keyword token; then to the nearest non-keyword identifier. Optional `symbol` picks a specific identifier when several names appear on one line. Columns are converted to **UTF-16** code units for LSP `Position.character`, matching the protocol.

**Definition snippets:** For in-workspace definition targets, `lsp_go_to_definition` appends a short numbered source excerpt (up to a few dozen lines per hit, capped) so the model often avoids a follow-up `workspace_read`.

**Outline:** `lsp_outline` prints each node as `Kind: name @ path:line` with Pyright `detail` when present; for callables with empty `detail`, the tool falls back to the **source line** at the symbol’s start for a quick signature hint. **Local noise is dropped:** `Variable`, `Constant`, and literal symbol kinds (`String`, `Number`, `Boolean`, `Key`, `Null`) are omitted from the flattened outline so function bodies do not flood the output; nested callables and fields still appear.

**Workspace symbols:** Results are **grouped by `SymbolKind` label** (Class, Function, …) with stable section ordering, then sorted by path and start position inside each group.

**Python-first:** Pyright is strongest for `.py` / `.pyi`. Other extensions are opened as `plaintext` for `didOpen`; results may be empty.

Outline and workspace-symbol lines use **human-readable `SymbolKind` labels** (e.g. `Function`, `Class`) from the LSP enum, not raw integers — see the [LSP 3.17 `SymbolKind` specification](https://microsoft.github.io/language-server-protocol/specifications/lsp/3.17/specification/#symbolKind).

| Tool | Description |
|---|---|
| `lsp_go_to_definition(path, line, column=1, symbol=None)` | `textDocument/definition` at a **1-based** line/column; snaps to identifiers; optional `symbol`; includes short **snippets** for in-workspace definitions. |
| `lsp_find_references(path, line, column=1, include_declaration=True, symbol=None)` | `textDocument/references` within the workspace (capped); same snapping / optional `symbol`. |
| `lsp_outline(path)` | `textDocument/documentSymbol` — structured outline (`Kind: name`, `detail` or source-line hint, hierarchy) without reading the full file. |
| `lsp_workspace_symbols(query)` | `workspace/symbol` — fuzzy-ish name search across indexed workspace (min query length 2; capped), **grouped by kind**. |

**Concurrency:** These tools are in `_BLOCKING_SYNC_TOOLS` and `_PARALLEL_SAFE_TOOLS` — they may appear in the same parallel read-only batch as `workspace_read` / `workspace_grep` / web tools when `AGENT_PARALLEL_TOOL_CALLS` is true. The implementation serializes JSON-RPC on a **single** Pyright subprocess per cwd (parallel calls may queue on a lock — acceptable).

---

## 6. History & Context Management

### 6.1 Session model

Conversations are organized into sessions identified by a string `session_id`. The frontend generates a random session ID (stored in `localStorage`) on first visit. Sessions persist indefinitely until explicitly deleted.

### 6.2 In-memory cache

`main.py` maintains a per-process dict `_cache: dict[str, list[dict]]`. On first request for a session, history is loaded from SQLite into the cache. Subsequent requests read and write the cache directly. SQLite is the persistence layer; the cache is an optimization.

**On server restart**: cache is cleared. Next request reloads from SQLite. No data loss.

**Multi-instance note**: Each server process has its own cache. If multiple instances run behind a load balancer, their caches diverge. Not designed for multi-instance use.

### 6.3 What gets stored in history

After every completed turn, the full **turn messages** slice is stored. This includes:

1. The user message (`role: "user"`)
2. Any intermediate assistant messages with tool calls (`role: "assistant"`, `tool_calls: [...]`, `content: null`)
3. Tool result messages (`role: "tool"`, `name: <tool_name>`, `tool_call_id: <id>`, `content: <result or summary>`)
4. The final assistant message (`role: "assistant"`, `content: <visible response>`)

This full sequence is what gets fed back to the model on the next turn, giving it complete visibility into its own tool use history.

The **cache** is extended with `turn_messages` directly. SQLite stores `turn_messages` as a JSON blob on a single row per turn. The `content` column holds the user message text for session preview queries.

### 6.4 History sent to the model

By default, chat model calls receive:
```
[system prompt] + [sanitized history] + [user message] + [tool results so far this turn]
```

`_sanitize_history()` is whitelist-based — it keeps only API-safe keys (`role`, `content`, `tool_calls`, `name`, `tool_call_id`) and drops malformed messages. Anything else (stray UI fields, extensions) is silently discarded.

The provider-specific input-limit recovery in §3 can omit older replay history while retaining the active turn intact.

### 6.5 Tool result summarization

When a tool result exceeds **8,000 characters**, it is queued for background summarization. The summarizer:
- Receives: the last user message, the tool name, the tool arguments, and the full tool output (context for disambiguation only — the model is instructed not to echo these in its reply)
- Uses: **Gemma 4 26B** via `summarizer.summarize_gemma` — the same fast MoE model the `fetch_url` tool uses, authenticated with `GEMINI_API_KEY_FREE_RESOLVED` (see §2). Shared via the top-level `summarizer.py` module so there is exactly one summarizer implementation. The primary provider chain stays reserved for the agent loop.
- Returns: takeaways-only text (facts, numbers, names, errors, conclusions) — no restatement of the user request or tool args. The stored message is wrapped as `[history summary of <tool>]` + a one-line notice that the response was summarized for context efficiency + `Takeaways:` + that body (pagination notes for `fetch_url` are re-appended after the body when present)
- Is context-limited: the summarizer does NOT receive earlier conversation history, so summaries may be thin or generic if the goal was established several turns earlier (this is expected and noted in the system prompt)

**Non-blocking timing — DESIGN COMMITMENT.** Summarization MUST NEVER stall a turn. Concretely:

1. When a tool returns >8 000 chars, the agent starts the summary via `asyncio.create_task()` and keeps the **raw** content in the tool message for **all further LLM calls in that user turn**.
2. When the turn ends (final assistant reply with no tool calls, or max-iterations exit), `_apply_finished_summaries` runs once: a non-blocking poll (`await asyncio.sleep(0)`) swaps in the summary for tasks *already done*. It is **not** run between tool iterations — so chained tools always see prior raw results. In-flight tasks stay pending.
3. `agent.run()` returns `(response, provider, turn_messages, pending_summaries)`. `pending_summaries` is a list of `(message_dict, asyncio.Task)` pairs.
4. `main.py` appends the turn to SQLite with whatever content is currently in the dicts (raw, if the summary is still running) and then spawns `_finalize_summaries` as a fire-and-forget background task. When the summaries finish, that task mutates the in-memory `turn_messages` (the same dict objects cached per session) and calls `db.update_turn_messages(row_id, ...)` to overwrite the stored row.

The upshot: **the HTTP response returns the moment the model's final answer is ready**, regardless of how slow the summarizer is. The user never waits on history compaction. Subsequent turns see the summarized form as soon as the finalizer has run — typically within a second or two of the response, far before the user's next message.

**§4.1 ordering guard.** `_apply_finished_summaries` runs only at **turn end** (not between tool rounds), and the summary task never mutates the dict directly. Every in-turn `_call` therefore already sent the raw tool content to the API before any swap. Pinned by `test_raw_tool_content_preserved_even_when_summary_wins_race` and `test_multi_iteration_tools_prior_results_stay_raw_until_turn_end`.

**Pagination note preservation** applies to `fetch_url` notes containing `call fetch_url with offset=M`. The note is retained in the summary or truncated fallback so the model can resume pagination from history.

**Fallback**: If the summarizer raises or returns thinking-only (empty visible) output, the raw content is truncated to 8 000 characters instead. The DB row is never overwritten with an error — the raw-truncated form simply sticks.

### 6.6 Display history vs. LLM history

`db.get_history()` returns the full message sequence (including intermediate tool-call messages) for LLM context construction.

`db.get_display_history()` collapses each turn into a user message + an assistant message, with tool call/result pairs synthesized from the turn's `tool_calls` / `tool` messages and attached as a `steps` list on the assistant entry. This is the format the UI's `loadHistory()` expects and is served by `GET /sessions/{session_id}/history`.

Only `turn_messages` is stored; the UI-facing `steps` list is always derived on demand. This keeps one source of truth for what happened in a turn and means a future change to how a step is rendered never requires a schema migration.

---

## 7. SQLite Schema

Table: `messages` — one row per completed turn.

| Column | Type | Description |
|---|---|---|
| `id` | INTEGER PK | Auto-increment row ID |
| `session_id` | TEXT | Session identifier |
| `role` | TEXT | Always `"user"` (legacy column; preserved for the preview query) |
| `content` | TEXT | User message text (used for session preview) |
| `turn_messages` | TEXT (JSON) | Full message sequence for the turn (user + intermediates + final assistant) |
| `ts` | INTEGER | Unix timestamp |

`init()` runs `CREATE TABLE IF NOT EXISTS` on startup.

---

## 8. API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Non-streaming chat. Returns `{response, session_id, provider}`. Used by tests; the UI streams exclusively. |
| `POST` | `/chat/stream` | SSE streaming chat. Yields event objects (see §8.1). |
| `POST` | `/chat/stream/recover` | Given `{session_id, failed_turn_id}`, stream a synthesis from the latest failed turn's saved tool results. Returns 409 for a busy session or an ineligible turn. |
| `POST` | `/chat/stream/review` | Given `{session_id, turn_id}`, recheck the latest completed answer using the stronger route and saved context. Returns 409 for a busy session or an ineligible turn. |
| `POST` | `/chat/stream/cancel` | Cancel an active stream for `session_id`. Returns `{cancelled: bool}`. |
| `POST` | `/upload` | PDF text extraction (see §13). Returns `{filename, type, content}`. |
| `GET` | `/sessions` | List all sessions with preview text, turn count (stored turns), and last timestamp. |
| `GET` | `/sessions/{id}/history` | Display-friendly history for the UI (`get_display_history()`). |
| `DELETE` | `/sessions/{id}` | Delete a session from cache and SQLite. |
| `GET` | `/memories` | List saved memories, including `metadata.ambient_pinned` on pinned records. |
| `PATCH` | `/memories/{id}` | Set a memory's pin with `{"pinned": true}` or `{"pinned": false}`. Returns the pin state. |
| `DELETE` | `/memories/{id}` | Delete a memory by ID. |
| `GET` | `/health` | Returns status plus configured provider/model metadata and whether web search has a key. It does not perform live provider calls. |
| `GET` | `/latency` | Returns bounded stream timing samples for the first agent event, first observed model activity, first answer text, memory completion, tools, provider, and total time. Observed model activity can be hidden reasoning, a tool call, or text. Samples stay in process. |
| `GET` | `/*` | Static files from `static/` (serves the web UI). |

Both chat endpoints accept optional `stronger` (boolean, default `false`). The choice applies to the submitted turn.

### 8.1 Telegram bot transport (optional)

When `TELEGRAM_BOT_TOKEN` is set, `main.py` starts **long-polling** `getUpdates` in the FastAPI lifespan (`telegram_transport.py`). The bot shares the browser's SQLite history and streaming agent loop. The `/nuke` command uses `main.complete_chat_turn()`, the same non-streaming path as `POST /chat`. Production starts Gunicorn with a configurable `GUNICORN_TIMEOUT` (default 90 seconds), which exceeds Telegram's 60-second HTTP long-poll timeout and leaves headroom for slower reasoning/tool turns while retaining worker recycling for genuinely stuck processes.

**Access control**: Set `TELEGRAM_ALLOWED_USER_IDS` to a comma-separated list of Telegram **user** IDs (integers). When set, updates from anyone else are ignored (no reply, no LLM call). Uses `message.from.id`, so in groups only allowlisted senders can trigger the bot. When unset, any user who finds the bot can use it—set the allowlist in production.

**Session IDs**

- Default active session for a private/group chat: `tg:<chat_id>`.
- Forum topics / message threads: `tg:<chat_id>:<message_thread_id>`.
- `/new` creates `tg:<chat_id>:s-<slug>` (or the same with `:<thread>` before `:s-`) where **slug** is five **lowercase letters** (a–z) so you can `/switch` with just that slug when it is unique. The stored `session_id` still includes numeric `chat_id` for SQLite.

**Per-chat routing**: An in-memory map `(chat_id, thread_key) → active session_id` chooses which `session_id` receives plain text messages. It is **process-local** (lost on restart); sessions on disk remain, and `/sessions` + `/switch` recover them.

**Commands** (text starting with `/`): `/new`, `/sessions`, `/switch` (by **name**: short slug or `default`, or full internal `session_id` if needed), `/stronger <message>` (send that message on the stronger route), `/nuke` (instructs the model to call `nuke_chat`), `/help`, `/start`. Bot copy shows only the **slug** (or the label **default** for the base session), not the full `tg:…` id.

**Transport**: Bot messages use `sendMessage` with **`parse_mode: HTML`**. Incoming user text is still plain. No attachment forwarding from Telegram in this version.

**Live output**: normal chat messages are streamed to Telegram by creating one placeholder message and updating it with `editMessageText` as chunks arrive. On completion, the edited message becomes the final reply (or a short notice + follow-up full send if the final text exceeds Telegram edit size comfort). If the stream fails, the final Telegram reply includes the error after any partial answer.

**Formatting (model)**: `agent.run(..., output_channel="telegram")` appends a Telegram addendum: plain text style, no markdown emphasis (`**`), no HTML tags, no fenced code, no LaTeX. Server-side send/edit sanitization also strips leaked thought tags (`<thought>/<thinking>/<redacted_*>`) and removes literal `**` before escaping HTML.

### 8.2 SSE event types (`/chat/stream`)

The endpoint returns `text/event-stream` with `Cache-Control: no-cache, no-transform`
and `X-Accel-Buffering: no` so reverse proxies do not hold status or token events
until the response is complete.

| `type` | Fields | Description |
|---|---|---|
| `text_chunk` | `text: str` | Incremental visible text from the model |
| `status` | `stage: str`, optional `elapsed_ms: int` | `started` acknowledges the turn. `waiting` repeats while waiting for the provider to start generating. `reasoning` indicates hidden model work before visible output, and `answering` indicates that an inline thinking block closed and the answer is pending. `fallback` signals a provider switch after an interruption before visible text or tool fragments. `quota_wait` means the agent is waiting for a short quota reset before reusing completed tool results. |
| `memory_prefetch_started` | *(none)* | Ambient memory retrieval has started |
| `thinking_chars` | `count: int` | Number of thinking chars buffered so far (drives indicator) |
| `thinking_done` | *(none)* | An inline thinking block closed |
| `tool_call` | `tool_call_id: str`, `name: str`, `args: dict` | A tool is about to be called |
| `tool_result` | `tool_call_id: str`, `name: str`, `result: str` | Tool execution completed. Parallel results can arrive out of call order. |
| `cancelled` | optional `retained: true` | Stream was cancelled server-side. When present, `retained` confirms SQLite saved the interrupted turn. |
| `done` | `provider: str`, `turn_messages: list` | Turn complete; `turn_messages` is the full history slice |
| `error` | `detail: str` | Unrecoverable error |

After a successful turn, `main.py` extends the per-session in-memory cache and fills in the **pending** SQLite row via `update_turn_messages` (`_persist_stream_turn` runs in the stream producer’s `finally`, so this still happens if the browser disconnects mid-stream).

**Failed stream persistence:** On error, a normal stream persists the available tool trace, partial text, and a closing assistant error. The server adds a private failure marker to that closing message.

**Finish from tool results:** History includes `recoverable_turn_id` when the latest turn has the failure marker and completed tool exchanges. The web action reserves a new turn and streams an answer using the original question, saved tool results, conversation context, and the failed turn's stronger selection. It skips ambient recall, omits all tool schemas, and refuses unexpected tool calls before execution. If a provider rejects the input as too large, the retry reduces the prompt and removes older turns while retaining the original question, attachments and saved results. The completion event follows a successful SQLite write. If recovery fails, is stopped, or the reply cannot be saved, the server releases the reservation so the original failure can be retried. Older rows without the failure marker are displayed normally.

**Recheck with stronger model:** History and successful ordinary stream completions include `reviewable_turn_id` for an eligible answer. This action is available on the latest completed ordinary turn, with or without tool results. It uses the configured stronger route and its usual fallbacks. It reviews the saved answer against the original request, attachments and any stored tool evidence, which can include history summaries. It skips ambient recall and sends no tools. If more verification is needed, the reply says what remains open. SQLite saves the recheck as a separate turn before the server confirms completion. Failure, cancellation, or a failed write releases the recheck reservation and keeps the original answer available.

The UI renders from `turn_messages` on `done` for successful turns; canonical history is `GET /sessions/{id}/history`. After an SSE `error` event, the web client calls `loadHistory()` so the feed matches SQLite (partial streamed text + error line) without orphan optimistic-only bubbles.

The composer keeps its draft while history loads during a session switch. Submission becomes available after the history render, independently of the token-count request. A history response from an older session or stream cannot replace the current reply.

**Server-owned streaming (per session):**

- **Multiple chats**: Web sessions may run in parallel, with at most **one** active web producer per `session_id`.
- **Reattach while active**: A second `POST /chat/stream` with the same message, stronger selection, and ordered attachments (content, type, and filename) subscribes to the active turn. Each response replays events from the beginning, then follows new events in order through EOF. A different payload receives HTTP 409. The browser keeps the draft in the composer and asks the user to retry after the active turn ends.
- **Replay lifetime**: The producer removes its session from the active registry when it terminates, including when no responses are connected. Existing response iterators can finish draining the turn's events and release the replay buffer as they close. SQLite-backed history remains the source for completed turns.
- **Client disconnect**: Closing the tab or losing the SSE connection **cancels only the HTTP response handler** for that browser; the background producer keeps running until the turn finishes, errors, or is cancelled via `/chat/stream/cancel`.
- **Persistence**: A successful turn is written to SQLite even when no client was connected at completion time. Failed normal turns persist the available partial output as described above. Failed recovery attempts delete their pending row.

Cancellation semantics:

- `main.py` tracks one active streaming producer task per `session_id`.
- `POST /chat/stream/cancel` requests cancellation once and returns `{cancelled: true}` while a live stream is stopping.
- An explicit Stop on a normal chat retains the original input, any visible reply text, and complete tool exchanges that reached the server's stream producer. History ends with **Stopped by user.** and provides the saved work to the next turn. Tools are never replayed on Stop. A call without a result is omitted from the saved trace. Large results use the 8,000-character history limit with a truncation notice and any fetch pagination note. Stopping requires no model request to summarize the saved output.
- If the chat produced neither visible text nor a completed exchange, Stop deletes its pending row. If Stop interrupted a recovery, the original failed turn stays in history.
- Attached SSE readers receive `{"type":"cancelled"}` after the producer settles history. Successful retention adds `"retained":true` to that event.

---

## 9. Web UI

Single-page app (`static/index.html`). All state is managed client-side except conversation history (server-side in `_cache` / SQLite).

### 9.1 Layout

- **Left sidebar** (sessions panel): session list with preview text and timestamp; switch, create, delete sessions
- **Center** (chat): message feed + input bar (see §13 for file attach)
- **Right sidebar** (memories panel): list saved memories with per-entry pin, unpin, and delete controls

The composer can send the current draft and attachments with the stronger model first. This applies to one submission. Enter and ordinary Send use the server's normal route.

### 9.2 Message rendering

**User messages**: plain text, pre-wrap, dark bubble.

**Agent messages**: markdown rendered via Marked.js with `breaks: true, gfm: true`. Before `marked.parse`, `escapeBracketMathDelimitersForMarked()` in `static/index.html` (1) doubles backslashes on `\(` `\)` `\[` `\]` outside fenced code so CommonMark does not strip them to plain brackets, and (2) inside those math segments normalizes broken row breaks: a lone `\` before optional spaces and a newline (Markdown hard break) becomes `\\`, and `\` + spaces before a digit, `(`, or `&` (common mistaken matrix row separator) becomes `\\`. During streaming, KaTeX runs on each repaint so previously-closed math stays rendered while later text is still arriving. LaTeX is rendered via KaTeX `auto-render` with bracket delimiters as the primary style (`\(...\)` inline, `\[...\]` display), with `$...$` tolerated as a compatibility fallback for occasional model slip-ups. Each text segment between tool calls gets its own bubble. Fenced code blocks are syntax-highlighted via **highlight.js** (GitHub theme) and include a per-block **Copy** button (hover-to-reveal on desktop; always visible on mobile) that writes the raw code text to the clipboard.

**Tool steps**: collapsible rows between bubbles. Collapsed: shows direction tag (`>`/`<`), tool name, and a short meta hint (first arg value or result character count). Expanded: shows full args/result (capped at 600 chars display). Live tool results appear beneath their matching call using `tool_call_id`.

**Thinking indicator**: animated dots above the bottom bar. Displays waiting time, thinking progress, and provider switches. Shows "received N chars" while buffering an inline thinking block, then "preparing answer" until visible text or a tool call arrives.

### 9.3 Streaming rendering

During streaming, text chunks are rendered with `renderStreamingMarkdown()` which tolerates incomplete code fences (closes unclosed ` ``` ` and `` ` `` blocks so the DOM stays well-formed mid-stream). On `done`, the final text is re-rendered with `renderMarkdown()` (standard Marked).

When a `tool_call` event arrives mid-stream:
1. The current text bubble is finalized (rendered with full markdown)
2. A new tool-call step row is appended
3. `agentMd` is reset to `null` so the next `text_chunk` creates a fresh bubble

This guarantees text → tool → text ordering is reflected in the DOM regardless of what arrives when.

If an accepted regular chat stream ends or its body read fails before `done`, `error`, or `cancelled`, the browser shows all received reply text and polls `GET /sessions/{id}/history`. When the turn finishes, it replaces the feed with the saved history, including tool steps. The original submission runs once. The composer remains editable, keeps its draft, and resumes sending after the history renders. An explicit Stop waits briefly for a terminal event, keeps the draft, and skips reconnecting. Switching sessions discards the old poll. A connection failure after a terminal event leaves the terminal result in place. The **Finish from tool results** action uses its own recovery status and history refresh.

### 9.4 History loading on page load / session switch

Calls `GET /sessions/{id}/history` which returns the display-friendly format (`get_display_history()`). For each message:
- `role: "user"` → user bubble
- `role: "assistant"` → tool step rows (from `msg.steps`, synthesized server-side from the turn's tool_calls/tool messages) followed by agent bubble

### 9.5 Session ID persistence

Session ID is stored in `localStorage` as `"sid"`. Survives page reloads and browser restarts. Cleared only by `newSession()` or explicit deletion.

### 9.6 Keyboard shortcuts

Web shortcuts are implemented in `static/index.html`:

- `Enter` — send from the input.
- `Shift + Enter` — insert a newline.
- `Tab` — focus the input from outside the composer and Memories panel. Inside either area, Tab moves between its controls.
- `Alt/Option + N` — new session (`newSession()`), then focus input.
- `Alt/Option + M` — delete the current session after confirmation.
- `Alt/Option + H` — toggle the sessions panel.
- `Alt/Option + L` — toggle the memories panel.
- `Alt/Option + O` — open the file picker.
- `Alt/Option + K` — scroll to the previous user message.
- `Alt/Option + J` — scroll to the next user message.
- `Alt/Option + 1..9` — switch to sessions index 1..9 from latest `/sessions` list.
- `Alt/Option + 0` — switch to sessions index 10.

Guardrails:
- Browser-native `Cmd/Ctrl` shortcuts are untouched (`Cmd+N`, `Cmd+1`, etc.).
- Option shortcuts work in the input and ignore key presses with `Ctrl` or `Cmd`. They intercept handled keys before the browser inserts text in the input.
- Session switches (`switchSession`) await history load and then focus the input.

---

## 10. System Prompt

The system prompt is stored in `data/system_prompt.md` and read at the start of each turn via `_build_system_prompt()`. Edits take effect on the next turn. The build step assembles three pieces:

1. `Today's date: {weekday} YYYY-MM-DD` anchors current claims across providers.
2. The contents of `data/system_prompt.md` — the editable behavioral spec.
3. A compact **Tool usage** block from `agent._tool_docs()` (native `tool_calls`, **parallel read-only batches** when every call is discovery, one-at-a-time for writes/shell/memory mutations, narrow `workspace_search_replace`, empty-args discipline). Tool **schemas** are still passed separately via `TOOL_SCHEMAS` on the API; the markdown file does not duplicate full schema text.

### 10.1 Current behavioral directives

Every model step resends the instructions and tool schemas. The shipped prompt concentrates on judgment, evidence, memory and tutoring, workspace workflow, and reply format. Detailed tool parameters belong in their schemas and runtime behavior belongs in this design document.

The assistant asks for clarification when the answer would change, verifies claims and actions, and teaches at the user's level. On follow-ups, it reuses previously verified evidence and source links when they still answer the question. It rechecks a source when prior evidence lacks a needed detail or the request calls for fresh data, exact wording, or stronger evidence. It applies relevant prefetched memory as described in §5.1. The workspace workflow remains locate, read, edit narrowly, and verify. Math uses bracket delimiters, and the Telegram format addendum remains channel-specific.

The default tests enforce a size budget for the shipped instructions and schemas as a proxy for repeated provider input. The budget does not truncate any prompt, tool definition, history, attachment, or tool result at runtime.

---

## 11. Known Limitations

This section lists remaining accepted trade-offs for this single-user deployment. Previously-flagged behavioral bugs (original §11.1 streaming repair and the summarizer model choice) have been fixed and are covered by regular green tests.

### 11.1 Streaming repair (resolved)

The streaming repair gate now keys on visible content (`visible_parts`), not raw content, so a stream consisting entirely of `<thinking>...</thinking>` correctly triggers the repair pass. The repair call runs against a scratch message list so the scaffold (`_REPAIR_USER` + the empty-visible assistant placeholder) does NOT leak into stored `turn_messages`. Verified by `tests/test_agent_loop.py::test_streaming_repair_triggers_on_thinking_only`.

### 11.2 Summarizer uses Gemma 26B (resolved)

`_summarize_for_history()` now uses Gemma 4 26B via the shared `summarizer.summarize_gemma` helper (~10× faster than the dense primary, fine for compact structured summaries). See §6.5. Verified by `tests/test_agent_helpers.py::test_summarize_for_history_uses_gemma_26b`.

---

## 13. File Uploads

Users can upload local files through the attachment button or by dragging them into chat. To include an existing server workspace file, use **Attach workspace file** and supply its path relative to the workspace root.

### 13.1 Supported types

| Type | Handling | Server round-trip? |
|---|---|---|
| Images (`image/*`) | `FileReader.readAsDataURL` in browser | No — base64 data URL held in JS state |
| Text / code files (`text/*` or known extensions) | `FileReader.readAsText` in browser | No — UTF-8 text held in JS state |
| PDFs (`application/pdf`) | `POST /upload` → `pypdf` extraction → text returned | Yes — pypdf runs server-side |
| Workspace text | Server reads the selected path on Send | Read during the chat request |

Local uploads have a 5 MB per-file limit. Workspace attachments require UTF-8 text within the workspace and allow up to 64 KiB per file and 128 KiB per request. A missing or invalid path, a non-text file, or a file over these limits returns HTTP 422 before the model is called.

### 13.2 API contract

`POST /chat` and `POST /chat/stream` accept an optional `attachments` list:

```json
{
  "message": "explain this",
  "session_id": "...",
  "attachments": [
    {"type": "text",  "filename": "foo.py",    "content": "def f(): pass"},
    {"type": "image", "filename": "shot.png",  "content": "data:image/png;base64,..."},
    {"type": "workspace", "filename": "src/handler.py", "content": ""}
  ]
}
```

`main._build_user_content()` converts this to an OpenAI vision-format content list:
- Text attachments → `{"type": "text", "text": "[File: <name>]\n<content>"}` (prepended before the message)
- Workspace paths → the same text-part format with a snapshot read by the server. Requests use the workspace root regardless of the persistent shell's current directory. Reconnecting to an active stream with the same request replays that snapshot.
- Image attachments → `{"type": "image_url", "image_url": {"url": "<data-url>"}}`
- User's text message → `{"type": "text", "text": "<message>"}` (appended last)

When there are no attachments, `user_content` is a plain string — the API contract is unchanged for existing callers.

### 13.3 Agent integration

`agent.run()` and `agent.run_stream()` accept `user_content: str | list` instead of the former `user_message: str`. The internal `_user_content_as_text()` helper extracts a plain-string representation for use in history summarization prompts. `_sanitize_message()` already passes list content through for the user role.

### 13.4 History storage

The raw multimodal content list is stored in `turn_messages` (JSON-serialized in SQLite) and replayed to the LLM on subsequent turns. `db.get_display_history()` flattens list content to a plain string for the UI — image parts become `[image]`, text parts are joined.

The `content` column (used for session preview) always stores the text portion of the message (`req.message`), not the full multimodal content.

### 13.5 UI

The input is a `contenteditable` div instead of a `<textarea>`. File chips (`contenteditable="false"` inline `<span>` elements) sit inline with text — the browser treats them as characters, so cursor navigation, Backspace, and Delete remove them natively. Chips show a type symbol (`📄`/`🖼`/`📑`) and a truncated filename. Sent user messages show read-only chip indicators in the bubble.

---

## 12. Test suite as source of truth

Tests live in `tests/` and are the operational form of this document. Any discrepancy between the test assertions and the running code is a bug.

- **`pytest`** (default): ~100 fast, hermetic tests. No network, no Qdrant, no real DB. Mocks the provider chain via scripted `_FakeCompletions` on `agent._clients` and the tool registry via `monkeypatch` on `agent.TOOL_FUNCTIONS`.
- **`pytest -m live`**: end-to-end tests against the real provider chain (simple response, history round-trip, multi-chunk streaming, tool-call trace, fetch+summarize integration). Kept small to respect free-tier rate limits.
- **Markers**: `live` (real LLM), `net` (real HTTP). Both deselected by default via `pyproject.toml`.

The most important invariant tests — the ones that answer "is the agent doing what the design document says?" — live in `test_agent_loop.py`: tool results flowing back into the next LLM call, the summarization-timing invariant (§4.1), the non-blocking summarization contract (§6.5), repair-on-empty-visible (§4.3), provider fallback, and the streaming event contract. The suite currently has **zero `xfail` tests** — every known behavioral commitment is pinned by a green assertion.

### 12.1 Fall-through coverage

Graceful degradation is tested explicitly — the agent must never crash when an external dependency misbehaves:

| Failure mode | Expected behavior | Test |
|---|---|---|
| Provider returns HTTP 429 | Advance after one HTTP request and skip the provider during its cooldown | `test_rate_limit_falls_through_without_sdk_retry` |
| Provider fails during request setup with a transient error | Advance immediately and keep up to two retries with backoff if needed | `test_chat_tries_fallback_before_transient_retries` |
| SDK request times out | Advance after one attempt and skip the provider during its cooldown | `test_chat_request_timeout_falls_through_and_cools_down` |
| Provider raises a non-retryable `APIError` | Advance immediately | `test_api_error_skips_provider_immediately` |
| Provider stream goes idle | Fall back before model output or surface a timeout and preserve any partial text | `test_stream_idle_timeout_recovers_or_preserves_partial` |
| Every provider fails or is skipped | A readable report includes each outcome and preserves completed streaming tool results | `test_provider_exhaustion_reports_each_cause`, `test_provider_exhaustion_all_cooldown` |
| Tool callable raises an exception | Catch and inject `"Error in {tool}: {msg}"` as the tool message; loop continues so the model can react | `test_tool_exception_returned_as_error_string` |
| Model hallucinates an unknown tool name | Inject `"Unknown tool: {name}"` as the tool message; loop continues | `test_unknown_tool_name_returns_error_string` |
| `fetch_url` summarizer LLM fails or produces no visible text | Return verbatim excerpts when a long page has a qualifying match, otherwise raw paginated text (DESIGN §5.2) | `test_failed_extraction_returns_deep_verbatim_excerpts`, `test_summarizer_failure_falls_back_to_raw` |
| `youtube_transcript` summarizer LLM fails | Fall back to raw paginated text (DESIGN §5.5) | `test_summarizer_failure_falls_back_to_raw` (youtube) |
| History summarizer LLM fails | Truncate raw output to 8 000 chars and store that (DESIGN §6.5) | `test_summarize_for_history_truncates_when_llm_raises` |
| History summarizer returns thinking-only (empty visible) | Same fallback — truncate raw to 8 000 chars | `test_summarize_for_history_truncates_when_summary_is_empty` |
| Model produces only thinking tags (empty visible) | Repair call with `tools=None` re-asks for a user-facing answer (DESIGN §4.3) | `test_repair_call_on_empty_visible` |
| Model produces only thinking tags during streaming | Same — repair fires (§11.1 fix); scaffold stays out of history | `test_streaming_repair_triggers_on_thinking_only` |
| History summarizer still running when turn ends | `agent.run()` returns immediately; `main.py` drains the task in the background and patches the stored row (DESIGN §6.5) | `test_history_summarization_is_non_blocking`, `test_chat_non_blocking_summary_patches_db_row` |
| Summarizer finishes *before* the next in-turn LLM call | Summary is NOT swapped in until **turn end** — every in-turn `_call` sees full prior tool output; mid-turn swap would regress §4.1 | `test_raw_tool_content_preserved_even_when_summary_wins_race`, `test_multi_iteration_tools_prior_results_stay_raw_until_turn_end` |
