# Complete-turn provider evaluation

This runner sends three consecutive prompts through `agent.run_stream`. One configured
provider handles the whole conversation. Each turn replays the agent's actual returned
history. The selected checkout supplies the system prompt, schemas, and provider request
logic.

## Run it

From the repository root, with the project dependencies installed:

```sh
python -m pytest tests/test_turn_evals.py
```

The tests use scripted completions and local fixtures. To measure a configured provider,
explicitly opt into inference:

```sh
python -B -m evals.turns --live --provider groq > /tmp/agent-turns-groq.json
```

The only external calls are to the selected inference provider. Search, fetch, recall,
ambient memory, and workspace reads use in-process fixtures. A model can still see the
full schema list, but any other tool call receives an unknown-tool result. A fetch or
file read outside the fixture set also returns a fixture error. History stays in
memory and provider error bodies are omitted from the report.

Each turn has a 45-second cap, including all of its model and tool rounds. Adjust it
with `--timeout-seconds`. For a quota-limited account, add `--pause-seconds 60` to wait
after each completed turn before sending the next one. That pause keeps the history
intact and is outside the turn timings and time cap.

## Compare two revisions

Run the same harness in each checkout with the same provider, model, account, and
inference configuration. Run the pair on the same day because the stock system prompt
includes the date. For repeated comparisons, alternate which checkout runs first and
save the JSON for each run. Each invocation starts with empty conversation history and
a fresh client process. Keep the individual results and review the answers against the
same criteria.

| Turn | What to check |
| --- | --- |
| Research | Searches, fetches the official fixture, cites it, and reports at least 7 seconds when `Retry-After` is absent. The older search result says 2 seconds. |
| Tutoring | Carries over the 7-second rule and starts with a timeline in milliseconds, then explains the rule. The format comes from the scripted ambient memory. Explicit recall is also available. |
| Coding | Reads `handler.py`, explains event-loop blocking, and sketches an async client or bounded worker approach that applies the retry rule. A timeout on awaiting a synchronous worker cannot stop work already running. |

## Read the report

The top-level `tool_names` and `tool_schema_count` fields list and count the tools
advertised to the provider. Each tool call's `allowed` field indicates whether the
runner has a fixture for that tool name.

- `first_tool_ms` and `first_text_ms` measure time from turn start to the first tool
  call and first nonblank text event, respectively. Status, reasoning, and metadata
  chunks do not count. These are agent events measured before browser rendering.
- `total_ms` covers the full stream, including fixture tool rounds. Missing first
  events are `null`. Each row records visible answer text, attempted tool calls,
  and the terminal outcome. On failure the answer contains any text streamed so far,
  the remaining dependent turns are skipped, and the CLI exits with status 1.
- `input_tokens` sums provider-reported input usage across the turn only when every
  completion call reports it. The runner leaves usage-related request options at
  their production defaults, so the field can be `null`. `completion_calls` counts
  SDK completion calls, including agent-level retries, and excludes any retry inside
  an SDK call.
