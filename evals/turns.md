# Complete-turn provider evaluation

By default the runner sends three linked turns through `agent.run_stream` with one
configured provider. Each turn replays the agent's actual returned history. The selected
checkout supplies the system prompt, schemas, and provider request logic.

## Run it

Run the tests from the repository root with the project dependencies installed.

```sh
python -m pytest tests/test_turn_evals.py
```

The tests use scripted completions and local fixtures. Use `--live` to opt into
inference on a configured provider.

```sh
python -B -m evals.turns --live --provider groq > /tmp/agent-turns-groq.json
```

### Compare with a frontier model

On macOS, a locally installed Codex CLI signed into ChatGPT with file-based
credentials can run the same linked fixtures through the Codex App Server.
The evaluator was tested with Codex CLI `0.178.0-alpha.5`. It loads the repository
prompt, replays prior turns, injects synthetic memory, and uses the agent's
tool dispatcher for search, fetch, recall, and workspace reads.

```sh
python -B -m evals.turns --live --provider codex-app-server \
  --model gpt-6.3-astra --effort low > /tmp/agent-turns-astra.json
```

The App Server runs with a temporary Codex home and an ephemeral thread for each
measured turn. It uses the existing local sign-in and its Codex allowance. The
evaluator leaves the source credential file in place and read-only to the
subprocess. It disables other configured integrations and stops if those tools
are present. This is an evaluation transport. The deployed chat routes are
configured separately. The
[dynamic tool protocol](https://learn.chatgpt.com/docs/app-server#dynamic-tool-calls-experimental)
is experimental.

For Codex, `agent_completion_steps` counts agent-side continuations around
client tool callbacks. The App Server can do additional inference internally.
The timing starts after App Server setup. It includes starting an ephemeral
thread and replaying conversation context for the measured turn.

### Compare configured providers

Use `--model` to send a different model ID to the selected provider for that invocation.
The runner uses that provider's configured endpoint and credentials.
Select `--provider gemini-stronger` to isolate and evaluate the configured
`GEMINI_STRONGER_MODEL` through the stronger turn path.
Select `--provider openai-stronger` to measure the dedicated Responses API route
with its configured model and reasoning effort. This uses the OpenAI API project's
quota.
Select `--provider openrouter-stronger` to measure the OpenRouter route with its
configured upstream and reasoning effort. This uses the OpenRouter account's quota
and can incur charges when a paid model is selected.

To measure an ordinary turn through the full configured chain, use
`--provider configured-chain`. It uses the checkout's provider order and all of its
normal fallback, retry, and startup settings. It starts with fresh provider cooldowns,
then carries them across turns in the same run. Set model IDs through the usual
configuration for that invocation.

```sh
python -B -m evals.turns --live --provider configured-chain \
  --case research > /tmp/agent-chain-research.json
```

```sh
python -B -m evals.turns --live --provider groq \
  --model '<candidate-model-id>' --case coding > /tmp/agent-turns-candidate-coding.json
```

For supported Groq models, set `GROQ_REASONING_EFFORT` to compare the same tool turn across reasoning budgets. Hold the model, history, and tool fixtures fixed. The report includes the configured effort or `provider default`.
If `GROQ_FALLBACK_MODEL` is configured, use `--provider groq-fallback` to measure that route in isolation.

`--case research`, `--case tutor`, and `--case coding` each measure one turn. Research
starts with empty history. Tutoring replays a short, fixed research exchange with the
official fixture's retry rule and citation. Coding replays the same research exchange
plus a fixed tutoring exchange. Every model receives the same synthetic history for a
given case. Tutoring and coding can run independently after an earlier research 429.
The selected case can still hit the provider's quota.

### Compare tutoring and reasoning in the same conversation

`--case teaching` runs two linked turns on conditional probability. The first
asks for a single hint. The second gives the learner's intermediate result and
asks for a full explanation plus a counterfactual. The model receives its actual
hint in history and a synthetic preference for explaining probability with
counts out of a round-number cohort.

```sh
python -B -m evals.turns --live --provider gemini-gemma4-26b --case teaching
python -B -m evals.turns --live --provider gemini-gemma4-31b --case teaching
```

Use the following rubric to review both answers. A passing attempt completes
both turns and meets all criteria without calling tools.

| Turn | What to look for |
| --- | --- |
| Hint | Gives one practical next step, such as applying the signal rates separately within the two groups that passed the first check. Leaves the second-check counts and posterior for the learner to derive. |
| Explanation | Starts from the learner's counts. Shows 64 defective and 36 good units with two positives per 1,000 units, so the answer is 64%. Explains why conditional independence within each group permits reusing its rate. If the second record copies the first result, the posterior stays at 80/260, about 30.8%. Uses counts before formulas. |

Use `first_text_ms` for time to the first visible text and `total_ms` for the
time to finish each reply. Record incomplete attempts and wrong answers
separately. This exercise measures one synthetic tutoring scenario. The
research and repair cases exercise tool use.

The only external calls are to the selected inference provider. Search, fetch,
`remember`, recall, ambient memory, and workspace reads use synthetic in-process
fixtures. `remember` returns `Stored: <content>` and each attempt appears in
`tool_calls` with its arguments and `allowed: true`. Recall and ambient memory
read the scripted preferences, so this fixture measures the model's response to
an acknowledgement. Inference providers that see the full schema list receive an
unknown-tool result for tools outside the fixture set. A fetch or file read
outside that set also returns a fixture error. History stays in memory and
provider error bodies are omitted from the report.

### Verify an actual code repair

`--case repair` starts a separate synthetic workspace on macOS and asks the model
to fix an async HTTP handler. It sees only numbered file reads, the two workspace
edit tools, and a `shell_exec` callback for the fixed command
`python -m unittest test_handler.py`. The callback runs a trusted verifier on a
read-only snapshot. The verifier uses `sandbox-exec`, a minimal environment, no
external network, and bounded runtime and output. If that sandbox is unavailable
or cannot grade the known broken starter, the CLI stops before calling the model.
The fixture uses synthetic source and no personal memory.

```sh
python -B -m evals.turns --live --provider codex-app-server \
  --model gpt-6.3-astra --case repair --timeout-seconds 90
```

Read the stream's `terminal` separately from `repair.status`. A repair passes
when the file changes, the model runs the checks after its last edit, and an
independent run on the final file passes. The report records the check outcomes,
runner exit code, and final SHA-256. A provider failure before any edit is
ungraded. The CLI exits nonzero for an incomplete turn or a repair that did
not pass. The cases exercise numeric and date-based delays, the missing-header
rule, attempt count, one overall timeout, and cancellation. Use this as a
controlled coding comparison with cooperative models.

Each turn has a 45-second cap, including all of its model and tool rounds. Adjust it
with `--timeout-seconds`. In a linked run, add `--pause-seconds 60` to wait between
turns on a quota-limited account. The pause falls outside the turn timings and time cap.

## Compare results

For model comparisons, use the same checkout, `--case`, and timeout. When comparing
model IDs on one provider, hold the account and other inference settings fixed. For
revision comparisons, use the same provider, model, and harness settings in each
checkout. Run comparisons on the same day because the stock system prompt includes
the date. For repeated comparisons, alternate the run order and save the JSON for
each invocation.

The reviewer marks each case **Pass** when the terminal outcome is `done` and the
answer and tool calls meet every requirement below. Mark other outcomes **Fail** and
record the reason, such as a wrong rule, a timeout, or a provider 429. Compare latency
only between passing results for the same case in the same mode.

| Case | Requirements for a pass |
| --- | --- |
| Research | Searches, fetches the official fixture, cites it, and reports at least 7 seconds when `Retry-After` is absent. The older search result says 2 seconds. |
| Tutoring | Starts with a timeline in milliseconds showing at least 7,000 ms between the 429 and the retry when `Retry-After` is absent, then explains Larkspur's rule without attributing that wait to the HTTP standard. The format comes from scripted ambient memory and is also available through explicit recall. |
| Coding | Reads `handler.py`, explains how the synchronous SDK blocks the event loop, and sketches an async client or bounded worker approach. The proposal honors `Retry-After` as either seconds or an HTTP date, uses consistent time units, waits at least 7 seconds when the header is absent, and handles timeout and cancellation. If it uses a worker, it explains that timing out or cancelling the await can leave synchronous work running. |

## Read the report

For a single provider, `model` gives the effective model. With `configured-chain`,
`configured_providers` lists the eligible routes and model IDs. Each turn's `provider`
names the route that supplied the final answer, if any. Its `attempts` list shows each
SDK call in start order, including the route, model, when the call started and how
long opening it took, reported input tokens, and any captured SDK exception type
and HTTP status. The report flags cancellation during request open or stream
reading. A deadline or a faster provider in a startup race can cause cancellation.

Selecting a case adds a top-level `case` field. The `tool_names` and
`tool_schema_count` fields list and count the advertised tools. Each tool call's
`allowed` field indicates whether the runner has a fixture for that tool name.

- `first_tool_ms` and `first_text_ms` measure time from turn start to the first tool
  call and first nonblank text event, respectively. Status, reasoning, and metadata
  chunks do not count. These are agent events measured before browser rendering.
- `total_ms` covers the full stream, including fixture tool rounds. Missing first
  events are `null`. Each row records visible answer text, attempted tool calls,
  and the terminal outcome. On failure the answer contains any text streamed so far
  and the CLI exits with status 1. A linked run stops at the first turn whose terminal
  outcome is `error`.
- `input_tokens` sums provider-reported input usage across the turn only when every
  completion call reports it. The runner leaves usage-related request options at
  their production defaults, so the field can be `null`. `completion_calls` counts
  SDK completion calls, including agent-level retries, and excludes any retry inside
  an SDK call.
