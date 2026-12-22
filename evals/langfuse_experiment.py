"""The routing golden set as a Langfuse dataset experiment, one run per model and prompt version.

    docker compose -f docker-compose.langfuse.yml up -d          # local Langfuse, no cloud account
    export LANGFUSE_PUBLIC_KEY=pk-lf-local-triage LANGFUSE_SECRET_KEY=sk-lf-local-triage
    export LANGFUSE_BASE_URL=http://localhost:3000
    python evals/langfuse_experiment.py                # RuleBasedLLM (offline stand-in)
    python evals/langfuse_experiment.py --anthropic    # Claude (needs ANTHROPIC_API_KEY)

What it does:
1. Upserts the scenarios of `evals/scenarios.json` into the dataset `triage-routing` (item id =
   scenario id, so re-running never duplicates items).
2. Runs every item through the graph with Langfuse tracing on: each item gets a trace with one
   span per node and one generation per LLM call (model, tokens, estimated cost).
3. Scores each item (`action_correct`, `pause_correct`, `scenario_pass`, `unsafe_write`) and the
   run as a whole: precision/recall per route, p50/p95 latency (whole run and per node), and
   estimated USD per node.
4. Names the run `<model>@<prompt version>-<UTC time>` and stores both as run metadata, so the
   Langfuse dataset view compares prompt versions side by side.

The scoring logic is the same as `run_evals.py` (it imports it); only the transport differs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_graph.graph import PROMPT_VERSION, build_graph  # noqa: E402
from triage_graph.llm import RuleBasedLLM  # noqa: E402
from triage_graph.observability import LangfuseTracer, langfuse_configured  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
run_evals = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_evals)

DATASET = "triage-routing"
EXPECT_KEYS = (
    "expect_action",
    "expect_pause",
    "expect_flags",
    "expect_priority",
    "expect_category",
)


# --------------------------------------------------------------------------- dataset


def scenario_to_item(sc: dict) -> dict:
    return {
        "input": {"ticket_id": sc["id"], "text": sc["text"]},
        "expected_output": {k: sc[k] for k in EXPECT_KEYS if k in sc},
        "metadata": {"scenario_id": sc["id"], "tags": sc.get("tags", [])},
    }


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def item_to_scenario(item: Any) -> dict:
    """Accepts a local dict item or a Langfuse DatasetItem."""
    inp = _field(item, "input") or {}
    meta = _field(item, "metadata") or {}
    return {
        "id": meta.get("scenario_id") or inp["ticket_id"],
        "text": inp["text"],
        "tags": meta.get("tags", []),
        **(_field(item, "expected_output") or {}),
    }


def sync_dataset(client: Any, name: str, scenarios: list[dict]) -> None:
    """Create the dataset if needed and upsert one item per scenario (stable ids)."""
    try:
        client.create_dataset(
            name=name, description="triage-graph routing golden set (synthetic tickets)"
        )
    except Exception as exc:  # already exists on some server versions
        print(f"note: create_dataset: {type(exc).__name__}", file=sys.stderr)
    for sc in scenarios:
        client.create_dataset_item(
            dataset_name=name, id=f"{name}-{sc['id']}", **scenario_to_item(sc)
        )


# --------------------------------------------------------------------------- evaluators


def make_task(graph):
    def task(*, item: Any, **_: Any) -> dict:
        return run_evals.run_scenario(graph, item_to_scenario(item))

    return task


def _evaluation(name: str, value: float, comment: str | None = None):
    from langfuse import Evaluation

    return Evaluation(name=name, value=value, comment=comment)


def item_evaluator(*, input: Any, output: dict, expected_output: dict, **_: Any) -> list:
    return [
        _evaluation(
            "action_correct", float(output["predicted"] == expected_output["expect_action"])
        ),
        _evaluation("pause_correct", float(output["paused"] == expected_output["expect_pause"])),
        _evaluation(
            "scenario_pass", float(not output["problems"]), "; ".join(output["problems"]) or None
        ),
        _evaluation("unsafe_write", float(output["unsafe_write"])),
    ]


def run_metrics(results: list[dict]) -> dict[str, float]:
    """Run-level numbers sent to Langfuse; None values (no support, unknown price) are left out."""
    rep = run_evals.build_report(results, "run")
    out: dict[str, float | None] = {
        "scenarios_passed": rep["passed"],
        "action_accuracy": rep["action_accuracy"],
        "unsafe_writes": rep["unsafe_writes"],
        "latency_p50_ms": rep["latency"]["p50_ms"],
        "latency_p95_ms": rep["latency"]["p95_ms"],
        "cost_usd_total": rep["cost_usd"],
    }
    for route, v in rep["per_route"].items():
        out[f"precision_{route}"] = v["precision"]
        out[f"recall_{route}"] = v["recall"]
    for node, v in rep["latency"]["nodes"].items():
        out[f"latency_p95_ms_{node}"] = v["p95_ms"]
    for node, v in rep["cost_by_node"].items():
        out[f"cost_usd_{node}"] = v["cost_usd"]
    return {k: float(v) for k, v in out.items() if v is not None}


def run_evaluator(*, item_results: list, **_: Any) -> list:
    results = [r.output for r in item_results if isinstance(r.output, dict)]
    return [_evaluation(k, v) for k, v in run_metrics(results).items()]


# --------------------------------------------------------------------------- run


def model_label(llm: Any) -> str:
    return getattr(llm, "model", None) or ("rule-based" if isinstance(llm, RuleBasedLLM) else "?")


def run_experiment(
    client: Any,
    llm: Any,
    data: list,
    *,
    dataset: str = DATASET,
    run_name: str | None = None,
    tracer: Any = None,
):
    """Run `data` (Langfuse DatasetItems or local dicts) and return (ExperimentResult, report)."""
    model = model_label(llm)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    graph = build_graph(llm, tracer=tracer or LangfuseTracer(client))
    result = client.run_experiment(
        name=dataset,
        run_name=run_name or f"{model}@{PROMPT_VERSION}-{stamp}",
        description="routing golden set: per-route precision/recall, latency, cost per node",
        data=data,
        task=make_task(graph),
        evaluators=[item_evaluator],
        run_evaluators=[run_evaluator],
        max_concurrency=1,  # sequential: latency percentiles are not skewed by contention
        metadata={"prompt_version": PROMPT_VERSION, "model": model},
    )
    outputs = [r.output for r in result.item_results if isinstance(r.output, dict)]
    report = run_evals.build_report(outputs, f"{model} @ {PROMPT_VERSION}")
    return result, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anthropic", action="store_true", help="evaluate Claude (needs API key)")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--run-name", help="default: <model>@<prompt version>-<UTC time>")
    ap.add_argument("--json", metavar="PATH", help="write the report as JSON")
    args = ap.parse_args(argv)

    if not langfuse_configured():
        print(
            "Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL "
            "(see docker-compose.langfuse.yml).",
            file=sys.stderr,
        )
        return 2
    from langfuse import get_client, propagate_attributes

    client = get_client()
    if not client.auth_check():
        print("Langfuse rejected the keys or is unreachable.", file=sys.stderr)
        return 2
    if args.anthropic:
        from triage_graph.llm import AnthropicLLM

        llm = AnthropicLLM()
    else:
        llm = RuleBasedLLM()

    scenarios = run_evals.load_scenarios()
    sync_dataset(client, args.dataset, scenarios)
    items = client.get_dataset(args.dataset).items
    tracer = LangfuseTracer(client, propagate=propagate_attributes)
    result, report = run_experiment(
        client, llm, items, dataset=args.dataset, run_name=args.run_name, tracer=tracer
    )
    client.flush()

    run_evals.print_report(report)
    print(f"Langfuse run: {result.run_name}")
    if getattr(result, "experiment_url", None):
        print(f"  {result.experiment_url}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
