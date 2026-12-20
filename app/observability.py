"""Request metrics, request ids, and LLM token/cost tracking (Phase 8, Day 35).

In-process counters exposed at GET /metrics as JSON. WHY not Prometheus right
away: this shows WHAT to measure with nothing to install. The same numbers map
one-to-one onto prometheus_client Counters/Histograms when you need dashboards
and alerts across several servers.
"""
import logging
import threading
import time
import uuid
from collections import defaultdict, deque

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger("app.requests")

_LATENCY_WINDOW = 500   # keep the last 500 latencies per route for percentiles


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started = time.time()
        self.requests: dict[str, int] = defaultdict(int)        # "POST /documents/{doc_id}/ask 200" -> n
        self.latency_ms: dict[str, deque] = defaultdict(lambda: deque(maxlen=_LATENCY_WINDOW))
        self.llm_calls = 0
        self.llm_errors = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_hits: dict[str, int] = defaultdict(int)
        self.rate_limited = 0

    def observe_request(self, route: str, status: int, ms: float) -> None:
        with self._lock:
            self.requests[f"{route} {status}"] += 1
            self.latency_ms[route].append(ms)

    def observe_llm(self, input_tokens: int, output_tokens: int, error: bool = False) -> None:
        with self._lock:
            self.llm_calls += 1
            self.llm_errors += int(error)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens

    def cache_hit(self, task: str) -> None:
        with self._lock:
            self.cache_hits[task] += 1

    def snapshot(self, cost_per_1k_in: float = 0.0, cost_per_1k_out: float = 0.0) -> dict:
        with self._lock:
            def pct(values, p):
                v = sorted(values)
                return round(v[min(len(v) - 1, int(p * len(v)))], 1) if v else None
            return {
                "uptime_s": round(time.time() - self.started),
                "requests": dict(self.requests),
                "latency_ms": {r: {"p50": pct(v, 0.5), "p95": pct(v, 0.95), "n": len(v)}
                               for r, v in self.latency_ms.items()},
                "llm": {
                    "calls": self.llm_calls, "errors": self.llm_errors,
                    "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                    "estimated_cost_usd": round(self.input_tokens / 1000 * cost_per_1k_in
                                                + self.output_tokens / 1000 * cost_per_1k_out, 4),
                },
                "cache_hits": dict(self.cache_hits),
                "rate_limited": self.rate_limited,
            }


METRICS = Metrics()


class TokenUsageCallback(BaseCallbackHandler):
    """Counts every LLM call and its tokens, for any chain it is attached to.

    Providers report tokens in different places; we take usage_metadata (the
    LangChain standard) when present, else llm_output["token_usage"]. Free HF
    endpoints often report nothing: then only the call count is reliable.
    """

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        tin = tout = 0
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                tin += usage.get("input_tokens", 0)
                tout += usage.get("output_tokens", 0)
        if not (tin or tout) and response.llm_output:
            tu = response.llm_output.get("token_usage") or {}
            tin, tout = tu.get("prompt_tokens", 0), tu.get("completion_tokens", 0)
        METRICS.observe_llm(tin, tout)

    def on_llm_error(self, error: BaseException, **kwargs) -> None:
        METRICS.observe_llm(0, 0, error=True)


TOKEN_CALLBACK = TokenUsageCallback()


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Give every request an id, time it, log one line, record metrics.

    X-Request-ID: taken from the caller if sent (so a proxy's id flows
    through), otherwise generated, and always returned in the response. When a
    user reports an error, that id finds the exact log line.
    The route TEMPLATE ("/documents/{doc_id}/ask") is recorded, not the URL, so
    metrics don't explode into one entry per document.
    """

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            ms = (time.perf_counter() - start) * 1000
            route = request.scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            METRICS.observe_request(f"{request.method} {path}", status, ms)
            logger.info("%s %s %s %d %.0fms", request_id, request.method, path, status, ms)
        response.headers["X-Request-ID"] = request_id
        return response
