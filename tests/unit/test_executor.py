"""Inference executor: micro-batching, ordering, isolation, admission, lifecycle, metrics."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from collections.abc import Sequence
from typing import Any

import pytest

from logclf.config.schemas import AdmissionConfig, BatchingConfig, InferenceConfig
from logclf.core.exceptions import ExecutorClosedError, ExecutorOverloadedError
from logclf.inference.executor import CostModel, InferenceExecutor, resolve_torch_threads


def _executor(
    *,
    workers: int = 1,
    window_ms: float = 0.0,
    max_batch: int = 64,
    batching: bool = True,
    max_wait: float = 60.0,
    overhead_ms: float = 40.0,
    per_log_ms: float = 10.0,
) -> InferenceExecutor:
    config = InferenceConfig(
        embedding_workers=workers,
        batching=BatchingConfig(enabled=batching, window_ms=window_ms, max_batch_size=max_batch),
        admission=AdmissionConfig(
            max_queue_wait_seconds=max_wait,
            initial_batch_overhead_ms=overhead_ms,
            initial_per_log_ms=per_log_ms,
        ),
    )
    executor = InferenceExecutor(config, name="test")
    executor.start()
    return executor


class Gate:
    """A job that blocks its worker thread until opened."""

    def __init__(self) -> None:
        self._open = threading.Event()
        self.entered = threading.Event()

    def job(self) -> str:
        self.entered.set()
        self._open.wait(5)
        return "gate"

    def open(self) -> None:
        self._open.set()

    async def wait_entered(self) -> None:
        await asyncio.to_thread(self.entered.wait, 5)


class Recorder:
    """A batch function that records every call it receives."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, items: list[str]) -> list[str]:
        self.calls.append(list(items))
        if self.fail_on is not None and self.fail_on in items:
            raise ValueError(f"cannot handle {self.fail_on}")
        return [f"<{item}>" for item in items]


async def _blocked(executor: InferenceExecutor) -> tuple[Gate, asyncio.Task[Any]]:
    """Occupy the (single) worker so submitted requests queue up behind it."""
    gate = Gate()
    task = asyncio.create_task(executor.run(gate.job))
    await gate.wait_entered()
    return gate, task


# =============================================================================
# Micro-batching and ordering
# =============================================================================
async def test_concurrent_requests_share_one_call_and_keep_their_order() -> None:
    executor = _executor()
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    requests = [[f"r{r}-{i}" for i in range(r + 1)] for r in range(5)]  # sizes 1..5
    tasks = [asyncio.create_task(executor.map_batched(fn, items)) for items in requests]
    await asyncio.sleep(0.01)
    gate.open()
    await blocker

    results = await asyncio.gather(*tasks)
    assert fn.calls == [[item for items in requests for item in items]]  # one call, FIFO
    for items, result in zip(requests, results, strict=True):
        assert result == [f"<{item}>" for item in items]  # own results, in order
    snap = executor.snapshot()
    assert (snap.batches, snap.avg_batch_size, snap.avg_requests_per_batch) == (1, 15.0, 5.0)
    assert snap.embed_calls_saved_ratio == 0.8
    await executor.shutdown()


async def test_batches_respect_max_batch_size() -> None:
    executor = _executor(max_batch=64)
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    sizes = [30, 30, 30, 100]
    tasks = [
        asyncio.create_task(executor.map_batched(fn, [f"{n}-{i}" for i in range(n)])) for n in sizes
    ]
    await asyncio.sleep(0.01)
    gate.open()
    await asyncio.gather(blocker, *tasks)
    # 30+30 merge; 30 alone (+100 would exceed 64); a request over the limit runs alone
    assert [len(call) for call in fn.calls] == [60, 30, 100]
    await executor.shutdown()


async def test_window_lets_a_lone_request_wait_for_company() -> None:
    executor = _executor(window_ms=200)
    fn = Recorder()
    first = asyncio.create_task(executor.map_batched(fn, ["a"]))
    await asyncio.sleep(0.02)
    second = asyncio.create_task(executor.map_batched(fn, ["b"]))
    assert await asyncio.gather(first, second) == [["<a>"], ["<b>"]]
    assert fn.calls == [["a", "b"]]
    await executor.shutdown()


async def test_full_batch_does_not_wait_for_the_window() -> None:
    executor = _executor(window_ms=5_000, max_batch=2)
    fn = Recorder()
    started = time.perf_counter()
    await asyncio.gather(executor.map_batched(fn, ["a"]), executor.map_batched(fn, ["b"]))
    assert time.perf_counter() - started < 1.0
    assert fn.calls == [["a", "b"]]
    await executor.shutdown()


async def test_zero_window_dispatches_immediately() -> None:
    executor = _executor(window_ms=0)
    fn = Recorder()
    await executor.map_batched(fn, ["a"])
    await executor.map_batched(fn, ["b"])
    assert fn.calls == [["a"], ["b"]]
    await executor.shutdown()


async def test_batching_disabled_runs_each_request_alone() -> None:
    executor = _executor(batching=False)
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    tasks = [asyncio.create_task(executor.map_batched(fn, [x])) for x in "abc"]
    await asyncio.sleep(0.01)
    gate.open()
    await asyncio.gather(blocker, *tasks)
    assert fn.calls == [["a"], ["b"], ["c"]]
    assert executor.snapshot().embed_calls_saved_ratio == 0.0
    await executor.shutdown()


async def test_different_functions_are_not_merged() -> None:
    executor = _executor()
    f, g = Recorder(), Recorder()
    gate, blocker = await _blocked(executor)
    tasks = [
        asyncio.create_task(executor.map_batched(f, ["1"])),
        asyncio.create_task(executor.map_batched(g, ["2"])),
        asyncio.create_task(executor.map_batched(f, ["3"])),
    ]
    await asyncio.sleep(0.01)
    gate.open()
    await asyncio.gather(blocker, *tasks)
    assert f.calls == [["1"], ["3"]]  # FIFO: g's request sits between them
    assert g.calls == [["2"]]
    await executor.shutdown()


async def test_bound_methods_of_the_same_object_merge() -> None:
    class Model:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def predict(self, items: Sequence[str]) -> list[str]:
            self.calls.append(list(items))
            return list(items)

    executor = _executor()
    model = Model()
    gate, blocker = await _blocked(executor)
    tasks = [asyncio.create_task(executor.map_batched(model.predict, [x])) for x in "ab"]
    await asyncio.sleep(0.01)
    gate.open()
    await asyncio.gather(blocker, *tasks)
    assert model.calls == [["a", "b"]]
    await executor.shutdown()


# =============================================================================
# Failures
# =============================================================================
async def test_failed_batch_is_isolated_per_request() -> None:
    executor = _executor()
    fn = Recorder(fail_on="bad")
    gate, blocker = await _blocked(executor)
    good1 = asyncio.create_task(executor.map_batched(fn, ["ok1"]))
    bad = asyncio.create_task(executor.map_batched(fn, ["bad"]))
    good2 = asyncio.create_task(executor.map_batched(fn, ["ok2", "ok3"]))
    await asyncio.sleep(0.01)
    gate.open()
    await blocker

    assert await good1 == ["<ok1>"]
    assert await good2 == ["<ok2>", "<ok3>"]
    with pytest.raises(ValueError, match="bad"):
        await bad
    assert fn.calls[0] == ["ok1", "bad", "ok2", "ok3"]  # merged attempt, then one by one
    snap = executor.snapshot()
    assert (snap.isolated_retries, snap.failed_jobs) == (1, 1)
    await executor.shutdown()


async def test_wrong_result_count_is_an_error() -> None:
    executor = _executor()
    with pytest.raises(RuntimeError, match="returned 1 results for 2 items"):
        await executor.map_batched(lambda items: items[:1], ["a", "b"])
    await executor.shutdown()


async def test_run_jobs_propagate_errors_and_count() -> None:
    executor = _executor()
    assert await executor.run(sum, [1, 2, 3]) == 6
    with pytest.raises(ZeroDivisionError):
        await executor.run(lambda: 1 / 0)
    snap = executor.snapshot()
    assert (snap.completed_jobs, snap.failed_jobs, snap.active_jobs) == (1, 1, 0)
    assert snap.batches == 0  # run() jobs are never batches
    await executor.shutdown()


# =============================================================================
# Admission control
# =============================================================================
async def test_rejects_when_predicted_wait_exceeds_budget() -> None:
    # priors: 100 ms per call + 10 ms per log; budget 0.5 s
    executor = _executor(max_wait=0.5, overhead_ms=100, per_log_ms=10, max_batch=64)
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    first = asyncio.create_task(executor.map_batched(fn, ["x"] * 64))
    await asyncio.sleep(0.01)
    # 64 queued logs: 0.1 + 0.64 s (+ the blocking job) is already over budget
    with pytest.raises(ExecutorOverloadedError):
        await executor.map_batched(fn, ["x"] * 64)
    backlog = [
        asyncio.create_task(executor.map_batched(fn, ["x"] * 64, admit=False)) for _ in range(2)
    ]
    queued = [first, *backlog]
    await asyncio.sleep(0.01)
    # queued: 192 logs = 3 batches -> 3 x 0.1 + 192 x 0.01 = 2.22 s
    assert executor.predicted_wait() > 2.2

    with pytest.raises(ExecutorOverloadedError) as exc_info:
        await executor.map_batched(fn, ["y"])
    error = exc_info.value
    assert error.details is not None
    assert error.details["queued_logs"] == 192
    assert error.details["max_queue_wait_seconds"] == 0.5
    assert error.retry_after_seconds is not None
    assert error.retry_after_seconds >= 1.0
    assert executor.snapshot().rejected_requests == 2

    # follow-up chunks of an admitted request bypass admission
    follow_up = asyncio.create_task(executor.map_batched(fn, ["z"], admit=False))
    gate.open()
    await asyncio.gather(blocker, *queued, follow_up)
    assert executor.predicted_wait() == 0
    await executor.map_batched(fn, ["after"])  # admitted again once drained
    await executor.shutdown()


async def test_idle_executor_admits_any_size() -> None:
    executor = _executor(max_wait=0.01)
    assert len(await executor.map_batched(Recorder(), ["x"] * 500)) == 500
    await executor.shutdown()


# =============================================================================
# Lifecycle and cancellation
# =============================================================================
async def test_cancelled_queued_request_never_runs() -> None:
    executor = _executor()
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    waiting = asyncio.create_task(executor.map_batched(fn, ["never"]))
    await asyncio.sleep(0.01)
    assert executor.snapshot().queued_items == 1
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    await asyncio.sleep(0)
    snap = executor.snapshot()
    assert (snap.queued_items, snap.queued_requests, snap.cancelled_requests) == (0, 0, 1)
    gate.open()
    await blocker
    await executor.shutdown()
    assert fn.calls == []


async def test_not_started_or_stopped_executor_refuses_work() -> None:
    executor = InferenceExecutor(InferenceConfig(), name="test")
    with pytest.raises(ExecutorClosedError):
        await executor.map_batched(Recorder(), ["x"])
    executor.start()
    assert await executor.shutdown() is True
    assert not executor.accepting
    with pytest.raises(ExecutorClosedError):
        await executor.run(sum, [1])
    assert await executor.shutdown() is True  # idempotent


async def test_graceful_shutdown_drains_queued_work() -> None:
    executor = _executor()
    fn = Recorder()
    gate, blocker = await _blocked(executor)
    tasks = [asyncio.create_task(executor.map_batched(fn, [x])) for x in "abc"]
    await asyncio.sleep(0.01)
    stopping = asyncio.create_task(executor.shutdown(timeout=5))
    await asyncio.sleep(0.01)
    with pytest.raises(ExecutorClosedError):
        await executor.map_batched(fn, ["late"])  # no new work while stopping
    gate.open()
    assert await stopping is True
    assert await asyncio.gather(*tasks) == [["<a>"], ["<b>"], ["<c>"]]
    await blocker


async def test_shutdown_timeout_fails_pending_work() -> None:
    executor = _executor()
    gate, blocker = await _blocked(executor)
    queued = asyncio.create_task(executor.map_batched(Recorder(), ["x"]))
    await asyncio.sleep(0.01)
    assert await executor.shutdown(timeout=0.05) is False
    for task in (blocker, queued):
        with pytest.raises(ExecutorClosedError):
            await task
    gate.open()


# =============================================================================
# Metrics
# =============================================================================
async def test_queue_wait_and_utilization_metrics() -> None:
    executor = _executor()

    def slow(items: list[int]) -> list[int]:
        time.sleep(0.05)
        return items

    gate, blocker = await _blocked(executor)
    tasks = [asyncio.create_task(executor.map_batched(slow, [i])) for i in range(4)]
    await asyncio.sleep(0.05)
    gate.open()
    await asyncio.gather(blocker, *tasks)
    snap = executor.snapshot()
    assert snap.submitted_requests == 4
    assert snap.queue_wait_ms_max is not None
    assert snap.queue_wait_ms_max >= 40  # they waited for the blocked worker
    assert snap.queue_wait_ms_p50 is not None
    assert snap.avg_job_ms is not None
    assert snap.avg_job_ms >= 45
    assert 0 < snap.utilization <= 1
    assert 0 < snap.utilization_1m <= 1
    assert snap.estimated_wait_seconds == 0
    await executor.shutdown()


# =============================================================================
# Cost model
# =============================================================================
def test_cost_model_uses_priors_until_measured() -> None:
    model = CostModel(0.04, 0.01)
    assert model.params() == (0.04, 0.01)
    assert model.estimate(100, 2) == pytest.approx(0.08 + 1.0)


def test_cost_model_scales_priors_with_few_or_uniform_samples() -> None:
    model = CostModel(0.04, 0.01)
    for _ in range(20):
        model.observe(10, 0.28)  # twice the prior's 0.14 s; size never varies
    overhead, per_item = model.params()
    assert overhead == pytest.approx(0.08)
    assert per_item == pytest.approx(0.02)


def test_cost_model_learns_overhead_and_slope() -> None:
    model = CostModel(0.5, 0.5)  # deliberately wrong priors
    for size in [1, 5, 10, 20, 40, 64] * 5:
        model.observe(size, 0.050 + 0.008 * size)
    overhead, per_item = model.params()
    assert overhead == pytest.approx(0.050, rel=1e-6)
    assert per_item == pytest.approx(0.008, rel=1e-6)


def test_cost_model_clamps_impossible_fits() -> None:
    negative_intercept = CostModel(0.04, 0.01)
    for size in [10, 20, 30, 40, 50, 60, 70, 80]:
        negative_intercept.observe(size, 0.01 * size - 0.05)
    overhead, per_item = negative_intercept.params()
    assert overhead == 0.0
    assert per_item > 0

    negative_slope = CostModel(0.04, 0.01)
    for size in [10, 20, 30, 40, 50, 60, 70, 80]:
        negative_slope.observe(size, 1.0 - 0.001 * size)
    assert negative_slope.params()[1] > 0


# =============================================================================
# Torch threads
# =============================================================================
@pytest.mark.parametrize(
    ("workers", "threads", "cores", "expected"),
    [(1, 0, 8, 8), (2, 0, 8, 4), (3, 0, 8, 2), (16, 0, 8, 1), (2, 3, 8, 3)],
)
def test_torch_thread_resolution(workers: int, threads: int, cores: int, expected: int) -> None:
    config = InferenceConfig(embedding_workers=workers, torch_threads=threads)
    assert resolve_torch_threads(config, cores) == expected


def _fake_torch(default_threads: int) -> types.ModuleType:
    state = {"threads": default_threads}
    fake = types.ModuleType("torch")
    fake.set_num_threads = lambda n: state.__setitem__("threads", n)  # type: ignore[attr-defined]

    def interop(n: int) -> None:
        raise RuntimeError("already initialised")

    fake.set_num_interop_threads = interop  # type: ignore[attr-defined]
    fake.get_num_threads = lambda: state["threads"]  # type: ignore[attr-defined]
    return fake


def test_configure_torch_only_when_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = InferenceExecutor(InferenceConfig(torch_threads=3), name="test")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert executor.configure_torch() is None
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(4))
    assert executor.configure_torch() == 3
    assert executor.snapshot().torch_threads == 3
    assert executor.configure_torch() == 3  # idempotent


def test_auto_torch_threads_split_physical_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = InferenceExecutor(InferenceConfig(embedding_workers=2), name="test")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(4))  # torch: 4 physical cores
    assert executor.configure_torch() == 2
