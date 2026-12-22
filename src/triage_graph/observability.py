"""Optional Langfuse tracing. Off unless `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.

    pip install -e ".[langfuse]"
    export LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-...
    export LANGFUSE_BASE_URL=http://localhost:3000     # docker-compose.langfuse.yml

`tracer_from_env()` returns a `NoopTracer` when the keys are missing, so the graph, the tests and
the offline evals never import `langfuse` or touch the network. With the keys it returns a
`LangfuseTracer`, and one triage run becomes one Langfuse trace:

    triage (span, session = thread id)
      classify   (chain)      └─ classify.llm (generation: model, tokens, cost)
      retrieve   (retriever)
      plan       (chain)      └─ plan.llm     (generation: model, tokens, cost)
      risk_check (guardrail)
      approve    (span)       first run ends "paused: awaiting human approval"
      execute    (span)

The resume after approval is a second trace in the same session (the thread id), so a decision
taken days later sits next to the run that asked for it. Tracing never changes routing: a tracer
only observes, and the approval interrupt is re-raised untouched.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from langgraph.errors import GraphInterrupt

from triage_graph.metrics import Usage


def prompt_version() -> str:
    """Label of the prompt templates in use (see graph.PROMPT_VERSION)."""
    from triage_graph.graph import PROMPT_VERSION

    return PROMPT_VERSION


class _NoopObservation:
    def update(self, **_: Any) -> None:
        return None


class NoopTracer:
    """Default: records nothing, costs nothing."""

    enabled = False

    def run(self, name: str = "triage", **_: Any):
        return nullcontext(None)

    @contextmanager
    def node(self, name: str, as_type: str = "span", **_: Any) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    @contextmanager
    def generation(self, name: str, prompt: str) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    def record_generation(self, obs: Any, output: Any, usage: Usage) -> None:
        return None

    def current_trace_id(self) -> str | None:
        return None

    def flush(self) -> None:
        return None


def usage_details(usage: Usage) -> dict[str, int]:
    """Langfuse usage keys for one call."""
    return {
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_tokens,
        "cache_creation_input_tokens": usage.cache_write_tokens,
    }


class LangfuseTracer:
    """Thin adapter over the Langfuse Python SDK (v5, OpenTelemetry based).

    It only uses `start_as_current_observation`, `get_current_trace_id` and `flush`, plus
    `langfuse.propagate_attributes` for session/tags, so tests can pass a fake client."""

    enabled = True

    def __init__(self, client: Any, *, propagate: Any = None, environment: str | None = None):
        self.client = client
        self._propagate = propagate
        self.environment = environment

    @contextmanager
    def run(
        self,
        name: str = "triage",
        *,
        thread_id: str | None = None,
        ticket_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Root span for one graph invocation; session = thread id."""
        meta = {"prompt_version": prompt_version(), **(metadata or {})}
        attrs = nullcontext()
        if self._propagate is not None:
            attrs = self._propagate(
                session_id=thread_id,
                trace_name=name,
                tags=tags,
                metadata={k: str(v) for k, v in meta.items()},
            )
        with attrs:
            with self.client.start_as_current_observation(
                name=name,
                as_type="span",
                input={"ticket_id": ticket_id},
                metadata=meta,
                version=meta["prompt_version"],
            ) as span:
                yield span

    @contextmanager
    def node(self, name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
        interrupted: GraphInterrupt | None = None
        with self.client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
            try:
                yield obs
            except GraphInterrupt as exc:
                # The HITL pause is control flow, not an error: close the span cleanly and let
                # LangGraph see the interrupt exactly as it was raised.
                obs.update(
                    status_message="paused: awaiting human approval",
                    output={"interrupted": True},
                )
                interrupted = exc
        if interrupted is not None:
            raise interrupted

    @contextmanager
    def generation(self, name: str, prompt: str) -> Iterator[Any]:
        with self.client.start_as_current_observation(
            name=name, as_type="generation", input=prompt, version=prompt_version()
        ) as gen:
            yield gen

    def record_generation(self, obs: Any, output: Any, usage: Usage) -> None:
        fields: dict[str, Any] = {
            "output": output,
            "model": usage.model,
            "usage_details": usage_details(usage),
        }
        if usage.cost_usd is not None:
            # Our own estimate (metrics.py); unknown models send no cost rather than a guess.
            fields["cost_details"] = {"total": usage.cost_usd}
        obs.update(**fields)

    def current_trace_id(self) -> str | None:
        return self.client.get_current_trace_id()

    def flush(self) -> None:
        self.client.flush()


def langfuse_configured(env: dict[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return bool(env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY"))


def tracer_from_env(env: dict[str, str] | None = None) -> NoopTracer | LangfuseTracer:
    """`LangfuseTracer` if both Langfuse keys are set, else `NoopTracer` (no import, no network)."""
    if not langfuse_configured(env):
        return NoopTracer()
    try:
        from langfuse import get_client, propagate_attributes
    except ImportError as exc:  # keys set but extra not installed: say so instead of no-op
        raise RuntimeError(
            'LANGFUSE_* is set but the SDK is missing: pip install -e ".[langfuse]"'
        ) from exc
    return LangfuseTracer(get_client(), propagate=propagate_attributes)
