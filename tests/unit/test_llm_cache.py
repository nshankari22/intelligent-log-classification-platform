from __future__ import annotations

import asyncio

import pytest

from logclf.core.exceptions import LLMTransientError
from logclf.core.labels import Label
from logclf.core.models import LLMDecision, LogRecord
from logclf.llm.cache import LLMDecisionCache

DECISION = LLMDecision(Label.WARNING, "r", "groq", "m")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _cache(
    max_entries: int = 10, ttl: float = 60.0, clock: Clock | None = None
) -> LLMDecisionCache:
    return LLMDecisionCache(max_entries=max_entries, ttl_seconds=ttl, clock=clock or Clock())


def _key(message: str = "m", source: str | None = "s", **overrides: str) -> str:
    parts = {"provider": "groq", "model": "llama", "prompt_version": "p1", **overrides}
    return LLMDecisionCache.key(LogRecord(message, source), **parts)


def test_key_normalises_whitespace_and_source_case() -> None:
    assert _key("disk  full\n") == _key("disk full")
    assert _key(source="API-Gateway ") == _key(source="api-gateway")
    assert _key(source=None) == _key(source="")


@pytest.mark.parametrize(
    "change",
    [
        {"message": "other message"},
        {"source": "other-source"},
        {"provider": "openai"},
        {"model": "llama-2"},
        {"prompt_version": "p2"},
    ],
)
def test_key_changes_invalidate(change: dict[str, str]) -> None:
    assert _key(**change) != _key()


def test_get_put_marks_cached_and_counts_hits() -> None:
    cache = _cache()
    assert cache.get("k") is None
    cache.put("k", DECISION)
    hit = cache.get("k")
    assert hit is not None
    assert hit.cached is True
    assert hit.label is Label.WARNING
    assert cache.stats().hits == 1


def test_ttl_expiry() -> None:
    clock = Clock()
    cache = _cache(ttl=10, clock=clock)
    cache.put("k", DECISION)
    clock.now += 10
    assert cache.get("k") is not None
    clock.now += 0.01
    assert cache.get("k") is None
    assert cache.stats().expirations == 1
    assert len(cache) == 0


def test_lru_eviction() -> None:
    cache = _cache(max_entries=2)
    cache.put("a", DECISION)
    cache.put("b", DECISION)
    cache.get("a")  # "a" becomes most recently used
    cache.put("c", DECISION)
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.stats().evictions == 1


def test_invalidate_and_clear() -> None:
    cache = _cache()
    cache.put("a", DECISION)
    cache.put("b", DECISION)
    assert cache.invalidate("a") is True
    assert cache.invalidate("a") is False
    cache.clear()
    assert len(cache) == 0


async def test_get_or_compute_caches_results() -> None:
    cache = _cache()
    calls = 0

    async def compute() -> LLMDecision:
        nonlocal calls
        calls += 1
        return DECISION

    first = await cache.get_or_compute("k", compute)
    second = await cache.get_or_compute("k", compute)
    assert calls == 1
    assert (first.cached, second.cached) == (False, True)
    stats = cache.stats()
    assert (stats.computed, stats.hits, stats.hit_rate) == (1, 1, 0.5)


async def test_single_flight_shares_one_call() -> None:
    cache = _cache()
    calls = 0

    async def compute() -> LLMDecision:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return DECISION

    results = await asyncio.gather(*(cache.get_or_compute("k", compute) for _ in range(5)))
    assert calls == 1
    assert sum(r.cached for r in results) == 4
    assert cache.stats().joined == 4


async def test_failures_are_not_cached_and_reach_waiters() -> None:
    cache = _cache()
    attempts = 0

    async def flaky() -> LLMDecision:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.01)
        if attempts == 1:
            raise LLMTransientError("boom", kind="timeout")
        return DECISION

    results = await asyncio.gather(
        cache.get_or_compute("k", flaky), cache.get_or_compute("k", flaky), return_exceptions=True
    )
    assert all(isinstance(r, LLMTransientError) for r in results)
    assert len(cache) == 0
    assert (await cache.get_or_compute("k", flaky)).label is Label.WARNING
    assert attempts == 2


async def test_owner_cancellation_hands_the_call_to_a_waiter() -> None:
    """A cancelled owner (e.g. its request hit the deadline) must not fail other requests."""
    cache = _cache()
    started = asyncio.Event()
    calls = 0

    async def compute() -> LLMDecision:
        nonlocal calls
        calls += 1
        started.set()
        if calls == 1:
            await asyncio.sleep(10)  # the owner's call: cancelled below
        return DECISION

    owner = asyncio.create_task(cache.get_or_compute("k", compute))
    await started.wait()
    waiter = asyncio.create_task(cache.get_or_compute("k", compute))
    await asyncio.sleep(0)
    owner.cancel()

    assert (await waiter).label is DECISION.label  # waiter took over and computed
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert calls == 2
    assert cache.get("k") is not None
    stats = cache.stats()
    assert (stats.computed, stats.joined) == (2, 0)


async def test_waiter_still_gets_real_errors_of_the_shared_call() -> None:
    cache = _cache()
    started = asyncio.Event()

    async def failing() -> LLMDecision:
        started.set()
        await asyncio.sleep(0.01)
        raise LLMTransientError("upstream down", kind="connection")

    owner = asyncio.create_task(cache.get_or_compute("k", failing))
    await started.wait()
    waiter = asyncio.create_task(cache.get_or_compute("k", failing))
    for task in (owner, waiter):
        with pytest.raises(LLMTransientError, match="upstream down"):
            await task
