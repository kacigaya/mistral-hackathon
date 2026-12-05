import time
from contextvars import ContextVar
from typing import Any

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "mistral-large-4-0": (0.7, 2.1),
    "mistral-small-latest": (0.15, 0.6),
}
def cost(model: str, tokens: dict[str, int]) -> dict[str, float] | None:
    rates = PRICES_PER_MTOK.get(model)
    if rates is None:
        return None
    input_cost = tokens["input"] * rates[0] / 1_000_000
    output_cost = tokens["output"] * rates[1] / 1_000_000
    return {"input": input_cost, "output": output_cost, "total": input_cost + output_cost}


class RunTracker:
    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.workflow: list[dict[str, Any]] = []
        self.tokens: dict[str, list[int]] = {}
        self.queries: list[dict[str, Any]] = []

    def step(self, name: str, model: str, detail: str = "") -> "_Step":
        return _Step(self, name, model, detail)

    def add_usage(self, model: str, input_tokens: int, output_tokens: int) -> None:
        bucket = self.tokens.setdefault(model, [0, 0])
        bucket[0] += input_tokens
        bucket[1] += output_tokens

    def add_query(self, sql: str, parameters: dict[str, Any], rows: int) -> None:
        self.queries.append({"sql": sql, "parameters": parameters, "rows": rows})

    def metrics(self) -> dict[str, Any]:
        input_tokens = sum(bucket[0] for bucket in self.tokens.values())
        output_tokens = sum(bucket[1] for bucket in self.tokens.values())
        costs = [cost(model, {"input": pair[0], "output": pair[1]})
                 for model, pair in self.tokens.items()]
        cost_usd = None if any(item is None for item in costs) else sum(
            item["total"] for item in costs if item is not None
        )
        return {
            "latency_s": round(time.perf_counter() - self.started, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost_usd, 6) if cost_usd is not None else None,
        }


class _Step:
    def __init__(
        self, tracker: RunTracker, name: str, model: str, detail: str
    ) -> None:
        self.tracker = tracker
        self.entry: dict[str, Any] = {
            "name": name,
            "detail": detail,
            "model": model,
            "latency_s": 0.0,
            "status": "ok",
        }
        self.started = time.perf_counter()

    def __enter__(self) -> dict[str, Any]:
        self.tracker.workflow.append(self.entry)
        return self.entry

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.entry["latency_s"] = round(time.perf_counter() - self.started, 3)
        if exc_type is not None:
            self.entry["status"] = "error"
        return False


_active: ContextVar[RunTracker | None] = ContextVar("copilot_run_tracker", default=None)


def bind(tracker: RunTracker) -> Any:
    return _active.set(tracker)


def unbind(token: Any) -> None:
    _active.reset(token)


def record_usage(model: str, input_tokens: int, output_tokens: int) -> None:
    tracker = _active.get()
    if tracker is not None:
        tracker.add_usage(model, input_tokens, output_tokens)


def record_query(sql: str, parameters: dict[str, Any], rows: int) -> None:
    tracker = _active.get()
    if tracker is not None:
        tracker.add_query(sql, parameters, rows)


def trace_url(trace_id: str) -> str:
    from copilot.services import tracer

    try:
        return tracer.get_trace_url(trace_id=trace_id) or ""
    except Exception:
        return ""
