# triage-graph — notes for Claude

Public portfolio project (MIT). A LangGraph workflow that triages support tickets:
classify → retrieve policy → plan → deterministic risk check → human approval for writes → execute.
See README.md for the graph and the checkpointer options.

## Commands
- Install: `pip install -e ".[dev,api]"` (extras: `anthropic`, `sqlite`, `postgres`).
- Lint: `ruff check src tests evals && ruff format --check src tests evals` (line length 100, py310).
- Tests: `pytest -q`. They run offline with `RuleBasedLLM`; no API key needed.
- Evals: `make evals` (routing scenarios, offline and gated in CI).
- Demo: `make demo`. API: `make api`.
- CI runs lint, tests and evals on Python 3.10 and 3.12, plus a Postgres checkpoint job. Keep it green.

## Invariants — do not weaken
- **The model proposes, code checks, a person approves.** `refund`, `escalate` and `close` always pass through `interrupt()` in the `approve` node. No shortcut, flag or prompt may skip it.
- **Fail-secure execute.** Anything other than an explicit `{"approved": true}` on resume refuses the write.
- **Risk rules are code** in the `risk_check` node (refund limits, missing citations, priority mismatch). Do not move them into a prompt.
- **Typed LLM output.** `classify` and `plan` return Pydantic models; out-of-policy values must fail validation before routing.
- **Ticket text is data.** Keep the prompt-injection test and eval scenario passing.
- **Offline first.** Every node must stay runnable with `RuleBasedLLM`; `AnthropicLLM` is optional.
- **No real data and no secrets.** Tickets and policies are synthetic; the API bearer token comes from the environment.

## When changing things
- The graph only depends on `StructuredLLM.complete(schema, prompt)` in `llm.py`; add providers behind that interface.
- A new route or action gets a graph test and an eval scenario in `evals/scenarios.json`.
- Checkpointer changes must keep the "resume from another process" test passing.
- Write commits and docs in English.
