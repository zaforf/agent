# Capability evaluations

These cases compare providers on the work this assistant actually needs: difficult explanations, tutoring, coding, tool selection, clarification, and memory personalization.

The runner preserves raw model text, including thought tags, and unmerged tool-call fragments for manual review. It does not use an automatic judge, mutate the workspace, execute model-selected tools, or commit API results.

- `ttft_ms` measures time to the first raw SDK chunk, which may contain only metadata. It is `null` if no chunk arrives.
- `first_visible_ms` measures time to the first text the live agent would forward from this stream. It uses the agent's streaming thought filter and excludes text from the point a tool call begins. It is `null` if the stream produces no visible text.
- `total_ms` measures elapsed time through stream completion or failure.

Run one provider or one case at a time:

```bash
python evals/run.py --provider groq --output /tmp/groq-eval.json
python evals/run.py --provider gemini-gemma4-31b --case reasoning_tradeoff
```

Review the output against the rubric in `cases.json`. Use the results to decide routing; do not infer that the fastest model is the best model.
