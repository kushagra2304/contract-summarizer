"""Phase 8: circuit breaker and rate limiter, driven by a fake clock.

WHY a fake clock: testing "opens for 30 seconds" with real sleeps would make
the suite slow and flaky. Time becomes a variable we move by hand.
"""
import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from app.llm import guard
from app.reliability import CircuitBreaker, CircuitOpenError, TokenBucket


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_opens_after_threshold_then_half_opens():
    clock = Clock()
    b = CircuitBreaker("m", failure_threshold=3, reset_after_s=30, clock=clock)
    for _ in range(3):
        b.before_call()
        b.record_failure()
    assert b.state == "open"
    with pytest.raises(CircuitOpenError):
        b.before_call()

    clock.t = 31
    assert b.state == "half_open"
    b.before_call()                       # the one trial call is allowed...
    with pytest.raises(CircuitOpenError):
        b.before_call()                   # ...a second concurrent one is not
    b.record_success()
    assert b.state == "closed"


def test_failed_trial_reopens():
    clock = Clock()
    b = CircuitBreaker("m", failure_threshold=1, reset_after_s=10, clock=clock)
    b.record_failure()
    clock.t = 11
    b.before_call()
    b.record_failure()
    assert b.state == "open"


def test_success_resets_the_failure_count():
    b = CircuitBreaker("m", failure_threshold=2)
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state == "closed"


def test_guarded_model_falls_back_when_open():
    calls = {"primary": 0}

    def primary(_):
        calls["primary"] += 1
        raise TimeoutError("provider down")

    b = CircuitBreaker("p", failure_threshold=2, reset_after_s=60)
    chain = guard(RunnableLambda(primary), b).with_fallbacks([RunnableLambda(lambda _: "fallback answer")])
    for _ in range(5):
        assert asyncio.run(chain.ainvoke("hi")) == "fallback answer"
    # After 2 failures the breaker opened: the primary was not called again.
    assert calls["primary"] == 2 and b.state == "open"


def test_token_bucket_burst_and_refill():
    clock = Clock()
    tb = TokenBucket(capacity=2, refill_per_s=1.0, clock=clock)
    assert tb.try_acquire("u") == 0 and tb.try_acquire("u") == 0
    wait = tb.try_acquire("u")
    assert wait == pytest.approx(1.0)
    assert tb.try_acquire("other") == 0          # separate bucket per user
    clock.t = 1.0
    assert tb.try_acquire("u") == 0              # one token dripped back
