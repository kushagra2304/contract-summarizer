"""Reliability building blocks (Phase 8, Day 35): circuit breaker and rate limiter.

Both are small, in-process and dependency-free on purpose, so every line can
be read. With several API processes you would move their state to Redis.
"""
import threading
import time
from collections.abc import Callable


class CircuitOpenError(RuntimeError):
    """Raised instead of calling a provider that is known to be failing."""


class CircuitBreaker:
    """Stop calling a provider that keeps failing; try again after a pause.

    States (the classic pattern):
      CLOSED    normal. Count consecutive failures.
      OPEN      after `failure_threshold` failures in a row: every call fails
                immediately with CircuitOpenError for `reset_after_s` seconds.
      HALF_OPEN after the pause: ONE trial call goes through. Success -> CLOSED,
                failure -> OPEN again.

    WHY: when a provider is down, each request would otherwise wait for
    timeouts AND retries (60 s x 3) before failing or reaching the fallback.
    An open breaker sends traffic straight to the fallback model, and gives
    the struggling provider a break instead of hammering it with retries.
    """

    def __init__(self, name: str, failure_threshold: int = 5, reset_after_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_after_s = reset_after_s
        self._clock = clock               # injectable: tests use a fake clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_running = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    def before_call(self) -> None:
        """Raise CircuitOpenError if the call must not happen now."""
        with self._lock:
            state = self._state()
            if state == "open":
                raise CircuitOpenError(f"{self.name} is failing; skipping it for now")
            if state == "half_open":
                if self._trial_running:
                    raise CircuitOpenError(f"{self.name} is being re-tested; skipping it for now")
                self._trial_running = True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._trial_running = False

    def record_failure(self) -> None:
        with self._lock:
            self._trial_running = False
            self._failures += 1
            if self._opened_at is not None or self._failures >= self.failure_threshold:
                self._opened_at = self._clock()   # (re)open and restart the pause


class TokenBucket:
    """Per-key rate limiting: `capacity` requests at once, refilled at `rate` per second.

    Each key (user id) has a bucket of tokens. A request takes one token; no
    token -> rejected (HTTP 429). Tokens drip back in at a steady rate, so
    short bursts are fine but sustained abuse is capped.
    WHY on LLM endpoints: every request costs real money and provider quota
    (OWASP LLM10, unbounded consumption). One user, or one buggy script,
    must not be able to spend everyone's budget.
    """

    def __init__(self, capacity: int, refill_per_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.refill_per_s = refill_per_s
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}   # key -> (tokens, last update)
        self._lock = threading.Lock()

    def try_acquire(self, key: str) -> float:
        """Take a token. Returns 0 if allowed, else the seconds to wait."""
        with self._lock:
            now = self._clock()
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1 - tokens) / self.refill_per_s if self.refill_per_s else float("inf")
