"""Dedicated inference executor: fixed workers, micro-batching, wait-based admission.

Why not ``asyncio.to_thread``? The default pool sizes itself to ``min(32, cpus + 4)``
threads and every embedding call also fans out over torch's intra-op threads, so
concurrent requests oversubscribe the CPU. Here the CPU budget is explicit, and
concurrent requests are merged so they share one embedding call::

    request ─► map_batched() ─► admission ──predicted wait > budget──► 503 + Retry-After
                                   │ admitted
                                   ▼
                     FIFO queue (event loop) ──► scheduler ──► N worker threads
                                                   │             └─ torch (T threads each)
                                                   └─ merges queued requests into
                                                      one batch (≤ max_batch_size logs)

**Micro-batching.** When a worker is free, the scheduler takes the request at the
head of the queue plus the requests behind it, up to ``max_batch_size`` logs, and
runs them as one call. If the queue is short it waits up to ``window_ms`` for more
to arrive; under load batches fill without waiting, so batching adds no latency
exactly when it matters. One embedding call has a large fixed cost, so merging
raises throughput several-fold. Results are split back by position: each request
receives exactly its own results, in order. If a merged batch fails, each request
is re-run on its own, so one bad input cannot fail other requests.

**Admission control.** Before queueing, the executor predicts how long the new
work would wait before starting, from a cost model fitted online to measured
batches (``seconds ≈ overhead + per_log x logs``). If that exceeds
``max_queue_wait_seconds`` the request is rejected with Retry-After, instead of
joining a queue that would make every request slow.

All queueing and bookkeeping happen on the event loop; worker threads only run the
job itself. So a request cancelled while queued never runs, and no locks are needed.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import math
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

from logclf.config.schemas import InferenceConfig
from logclf.core.exceptions import ExecutorClosedError, ExecutorOverloadedError
from logclf.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")
R = TypeVar("R")
Clock = Callable[[], float]

_WAIT_SAMPLES = 2048  # queue-wait samples kept for percentiles
_UTILIZATION_WINDOW_SECONDS = 60.0
_MIN_RETRY_AFTER_SECONDS = 1.0


# =============================================================================
# Cost model
# =============================================================================
class CostModel:
    """``batch_seconds ≈ overhead + per_item x items``, fitted by weighted least squares.

    Older observations decay (``decay`` per sample) so the model follows changes
    in load or hardware. Until ``min_samples`` batches were seen, or while batch
    sizes barely varied (slope undefined), the priors are scaled to match the
    measured mean instead.
    """

    def __init__(
        self,
        overhead_seconds: float,
        per_item_seconds: float,
        *,
        decay: float = 0.98,
        min_samples: int = 8,
    ) -> None:
        self._prior = (overhead_seconds, per_item_seconds)
        self._decay = decay
        self._min_samples = min_samples
        self._samples = 0
        self._w = self._sx = self._sy = self._sxx = self._sxy = 0.0

    def observe(self, items: int, seconds: float) -> None:
        d = self._decay
        x, y = float(items), seconds
        self._w = self._w * d + 1.0
        self._sx = self._sx * d + x
        self._sy = self._sy * d + y
        self._sxx = self._sxx * d + x * x
        self._sxy = self._sxy * d + x * y
        self._samples += 1

    @property
    def samples(self) -> int:
        return self._samples

    def params(self) -> tuple[float, float]:
        """(overhead_seconds, per_item_seconds)."""
        overhead, per_item = self._prior
        if self._samples == 0:
            return overhead, per_item
        mean_x, mean_y = self._sx / self._w, self._sy / self._w
        var_x = self._sxx / self._w - mean_x * mean_x
        if self._samples < self._min_samples or var_x < 1.0:
            scale = mean_y / (overhead + per_item * mean_x)
            return overhead * scale, per_item * scale
        slope = (self._sxy / self._w - mean_x * mean_y) / var_x
        intercept = mean_y - slope * mean_x
        if slope <= 0:  # noisy data: attribute everything to the fixed cost
            return max(mean_y, 0.0), 1e-6
        if intercept < 0:
            return 0.0, mean_y / mean_x
        return intercept, slope

    def estimate(self, items: int, batches: int) -> float:
        overhead, per_item = self.params()
        return batches * overhead + items * per_item


# =============================================================================
# Executor
# =============================================================================
@dataclass(eq=False)
class _Entry:
    fn: Callable[..., Any]
    items: list[Any] | None  # None: a plain run() job, never merged
    args: tuple[Any, ...]
    future: asyncio.Future[Any]
    enqueued_at: float
    weight: int
    taken: bool = False  # removed from the queue accounting


@dataclass(frozen=True, slots=True)
class ExecutorSnapshot:
    name: str
    accepting: bool
    workers: int
    torch_threads: int | None
    # configuration
    batching_enabled: bool
    batch_window_ms: float
    max_batch_size: int
    max_queue_wait_seconds: float
    # live state
    active_jobs: int
    queued_requests: int
    queued_items: int
    peak_queued_items: int
    estimated_wait_seconds: float
    # counters
    submitted_requests: int
    completed_jobs: int
    failed_jobs: int
    rejected_requests: int
    cancelled_requests: int
    isolated_retries: int
    # batching
    batches: int
    avg_batch_size: float | None  # logs per batch
    avg_requests_per_batch: float | None
    embed_calls_saved_ratio: float | None  # 1 - batches / batched requests
    avg_job_ms: float | None
    max_job_ms: float | None
    # queue wait (submit -> start), recent requests
    queue_wait_ms_avg: float | None
    queue_wait_ms_p50: float | None
    queue_wait_ms_p95: float | None
    queue_wait_ms_max: float | None
    # cost model and utilisation
    cost_batch_overhead_ms: float
    cost_per_log_ms: float
    utilization: float  # busy time / (uptime x workers), since start
    utilization_1m: float  # same, over the last minute


def resolve_torch_threads(config: InferenceConfig, available: int | None = None) -> int:
    """``torch_threads`` from config, or ``available // workers`` (at least 1).

    ``available`` should be torch's own default thread count, which is the number
    of *physical* cores; ``os.cpu_count()`` counts hyper-threads, and running one
    intra-op thread per hyper-thread usually slows CPU inference down.
    """
    if config.torch_threads:
        return config.torch_threads
    cores = available if available is not None else (os.cpu_count() or 1)
    return max(1, cores // config.embedding_workers)


class InferenceExecutor:
    def __init__(
        self, config: InferenceConfig, *, name: str = "inference", clock: Clock = time.perf_counter
    ) -> None:
        self._config = config
        self._name = name
        self._clock = clock
        self._workers = config.embedding_workers
        self._batching = config.batching.enabled
        self._window = config.batching.window_ms / 1000
        self._max_batch = config.batching.max_batch_size if self._batching else 1
        self._max_wait = config.admission.max_queue_wait_seconds
        self.cost = CostModel(
            config.admission.initial_batch_overhead_ms / 1000,
            config.admission.initial_per_log_ms / 1000,
        )

        self._pool: ThreadPoolExecutor | None = None
        self._accepting = False
        self._applied_torch_threads: int | None = None
        self._queue: deque[_Entry] = deque()
        self._queued_items = 0
        self._queued_requests = 0
        self._wakeup: asyncio.Event | None = None
        self._slots: asyncio.Semaphore | None = None
        self._scheduler: asyncio.Task[None] | None = None
        self._running: set[asyncio.Task[None]] = set()
        self._active: dict[int, tuple[float, int]] = {}  # job id -> (start, items)
        self._next_job = 0

        # metrics
        self._started_at = clock()
        self._peak_queued = 0
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._rejected = 0
        self._cancelled = 0
        self._isolated = 0
        self._batches = 0
        self._batched_items = 0
        self._batched_requests = 0
        self._busy = 0.0
        self._jobs_timed = 0
        self._max_job = 0.0
        self._waits: deque[float] = deque(maxlen=_WAIT_SAMPLES)
        self._recent_jobs: deque[tuple[float, float]] = deque()  # (end, duration)

    # -------------------------------------------------------------- lifecycle --
    @property
    def accepting(self) -> bool:
        return self._accepting

    @property
    def workers(self) -> int:
        return self._workers

    def start(self) -> None:
        """Start the worker pool and scheduler (call from the running event loop)."""
        if self._pool is not None:
            return
        self._pool = ThreadPoolExecutor(
            max_workers=self._workers, thread_name_prefix=f"logclf-{self._name}"
        )
        self._slots = asyncio.Semaphore(self._workers)
        self._wakeup = asyncio.Event()
        self._scheduler = asyncio.get_running_loop().create_task(self._schedule())
        self._accepting = True
        self._started_at = self._clock()
        logger.info(
            "executor.started",
            name=self._name,
            workers=self._workers,
            torch_threads=self._config.torch_threads or "auto",
            batching=self._batching,
            batch_window_ms=self._config.batching.window_ms,
            max_batch_size=self._max_batch,
            max_queue_wait_seconds=self._max_wait,
        )

    def configure_torch(self) -> int | None:
        """Pin torch's thread pools if torch is loaded; returns the applied count.

        Called after the model is loaded (that is what imports torch). Tests and
        tools that never import torch are unaffected.
        """
        torch = sys.modules.get("torch")
        if torch is None:
            return None
        if self._applied_torch_threads is not None:  # already configured
            return self._applied_torch_threads
        # Before we change it, torch's default equals the number of physical cores.
        torch.set_num_threads(resolve_torch_threads(self._config, int(torch.get_num_threads())))
        # Inter-op parallelism adds nothing for single-model CPU inference; it can
        # only be set before torch's first parallel operation.
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)
        self._applied_torch_threads = int(torch.get_num_threads())
        logger.info("executor.torch_threads", threads=self._applied_torch_threads)
        return self._applied_torch_threads

    async def shutdown(self, timeout: float = 30.0) -> bool:
        """Stop accepting work; let queued and running jobs finish.

        Returns False if work was still pending after ``timeout`` seconds: it is
        abandoned and its callers get :class:`ExecutorClosedError`.
        """
        pool = self._pool
        if pool is None or self._scheduler is None or self._wakeup is None:
            return True
        if not self._accepting and self._scheduler.done() and not self._running:
            return True
        self._accepting = False
        logger.info(
            "executor.stopping",
            name=self._name,
            queued_requests=self._queued_requests,
            active_jobs=len(self._active),
        )
        self._wakeup.set()
        deadline = time.monotonic() + timeout
        try:
            await asyncio.wait_for(asyncio.shield(self._scheduler), timeout)
            if self._running:
                remaining = max(0.0, deadline - time.monotonic())
                await asyncio.wait_for(
                    asyncio.shield(asyncio.gather(*self._running, return_exceptions=True)),
                    remaining,
                )
        except asyncio.TimeoutError:
            logger.warning("executor.shutdown_timeout", name=self._name, timeout=timeout)
            self._scheduler.cancel()
            for task in list(self._running):
                task.cancel()
            await asyncio.gather(self._scheduler, *self._running, return_exceptions=True)
            self._fail_queued(ExecutorClosedError(f"{self._name} executor shut down"))
            pool.shutdown(wait=False, cancel_futures=True)
            return False
        await asyncio.to_thread(pool.shutdown, wait=True)
        logger.info("executor.stopped", name=self._name, completed_jobs=self._completed)
        return True

    # ------------------------------------------------------------------- work --
    async def map_batched(
        self,
        fn: Callable[[list[T]], Sequence[R]],
        items: Sequence[T],
        *,
        admit: bool = True,
    ) -> list[R]:
        """``fn(items)`` on a worker, possibly merged with other requests' items.

        ``fn`` must map a list to a same-length sequence of per-item results in the
        same order (e.g. ``classifier.predict``). Requests are only merged with
        requests for an equal ``fn``. ``admit=False`` skips admission control (for
        follow-up chunks of a request that was already admitted).
        """
        self._check_accepting()
        if not items:
            return []
        if admit:
            self._admit()
        entry = self._enqueue(fn, list(items), ())
        self._submitted += 1
        result: list[R] = await entry.future
        return result

    async def run(self, fn: Callable[..., T], /, *args: Any) -> T:
        """Run ``fn(*args)`` alone on a worker (no merging, no admission control)."""
        self._check_accepting()
        entry = self._enqueue(fn, None, args)
        result: T = await entry.future
        return result

    def predicted_wait(self) -> float:
        """Seconds that new work would wait before a worker starts it."""
        now = self._clock()
        active = sum(
            max(0.0, self.cost.estimate(items, 1) - (now - started))
            for started, items in self._active.values()
        )
        batches = (
            math.ceil(self._queued_items / self._max_batch)
            if self._batching
            else self._queued_requests
        )
        queued = self.cost.estimate(self._queued_items, batches)
        return (active + queued) / self._workers

    # ------------------------------------------------------------- internals --
    def _check_accepting(self) -> None:
        if self._pool is None or not self._accepting:
            raise ExecutorClosedError(f"{self._name} executor is not accepting work")

    def _admit(self) -> None:
        wait = self.predicted_wait()
        if wait <= self._max_wait:
            return
        self._rejected += 1
        raise ExecutorOverloadedError(
            f"Predicted queue wait {wait:.2f}s exceeds the {self._max_wait:g}s budget",
            retry_after_seconds=max(_MIN_RETRY_AFTER_SECONDS, wait - self._max_wait),
            details={
                "predicted_wait_seconds": round(wait, 3),
                "max_queue_wait_seconds": self._max_wait,
                "queued_requests": self._queued_requests,
                "queued_logs": self._queued_items,
            },
        )

    def _enqueue(
        self, fn: Callable[..., Any], items: list[Any] | None, args: tuple[Any, ...]
    ) -> _Entry:
        assert self._wakeup is not None
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        weight = len(items) if items is not None else 1
        entry = _Entry(fn, items, args, future, self._clock(), weight)
        future.add_done_callback(functools.partial(self._on_entry_done, entry))
        self._queue.append(entry)
        self._queued_items += weight
        self._queued_requests += 1
        self._peak_queued = max(self._peak_queued, self._queued_items)
        self._wakeup.set()
        return entry

    def _on_entry_done(self, entry: _Entry, future: asyncio.Future[Any]) -> None:
        if future.cancelled() and not entry.taken:  # the caller left while queued
            self._dequeue_accounting(entry)
            self._cancelled += 1

    def _dequeue_accounting(self, entry: _Entry) -> None:
        entry.taken = True
        self._queued_items -= entry.weight
        self._queued_requests -= 1

    async def _schedule(self) -> None:
        assert self._wakeup is not None
        assert self._slots is not None
        while True:
            while not self._queue:
                if not self._accepting:
                    return
                self._wakeup.clear()
                await self._wakeup.wait()
            await self._slots.acquire()
            try:
                await self._fill_window()
                batch = self._take_batch()
            except BaseException:
                self._slots.release()
                raise
            if not batch:
                self._slots.release()
                continue
            task = asyncio.get_running_loop().create_task(self._execute(batch))
            self._running.add(task)
            task.add_done_callback(self._running.discard)

    async def _fill_window(self) -> None:
        """A worker is free: give a short queue ``window_ms`` to grow into a batch."""
        assert self._wakeup is not None
        if not self._batching or self._window <= 0:
            return
        while self._queue and self._accepting and self._queued_items < self._max_batch:
            head = self._queue[0]
            if head.items is None or head.future.done():
                return
            remaining = head.enqueued_at + self._window - self._clock()
            if remaining <= 0:
                return
            self._wakeup.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wakeup.wait(), remaining)

    def _take_batch(self) -> list[_Entry]:
        while self._queue and self._queue[0].future.done():
            self._queue.popleft()  # cancelled while queued (already un-counted)
        if not self._queue:
            return []
        head = self._queue.popleft()
        self._dequeue_accounting(head)
        batch = [head]
        if head.items is None or not self._batching:
            return batch
        size = head.weight
        while self._queue:
            nxt = self._queue[0]
            if nxt.future.done():
                self._queue.popleft()
                continue
            if nxt.items is None or nxt.fn != head.fn or size + nxt.weight > self._max_batch:
                break
            self._queue.popleft()
            self._dequeue_accounting(nxt)
            batch.append(nxt)
            size += nxt.weight
        return batch

    async def _execute(self, batch: list[_Entry]) -> None:
        assert self._slots is not None
        started = self._clock()
        for entry in batch:
            self._waits.append((started - entry.enqueued_at) * 1000)
        items = sum(entry.weight for entry in batch)
        job_id = self._next_job
        self._next_job += 1
        self._active[job_id] = (started, items)
        ok = False
        try:
            head = batch[0]
            if head.items is None:
                _resolve(head, await self._in_pool(functools.partial(head.fn, *head.args)))
                ok = True
            else:
                ok = await self._execute_batch(batch)
        except asyncio.CancelledError:
            closed = ExecutorClosedError(f"{self._name} executor shut down")
            for entry in batch:
                _fail(entry, closed)
            raise
        except Exception as exc:  # a plain run() job failed
            _fail(batch[0], exc)
        finally:
            end = self._clock()
            elapsed = end - started
            del self._active[job_id]
            self._busy += elapsed
            self._recent_jobs.append((end, elapsed))
            self._jobs_timed += 1
            self._max_job = max(self._max_job, elapsed)
            if ok:
                self._completed += 1
                if batch[0].items is not None:
                    self.cost.observe(items, elapsed)
            else:
                self._failed += 1
            self._slots.release()

    async def _execute_batch(self, batch: list[_Entry]) -> bool:
        """Run a merged batch; on failure re-run each request alone. True if all ok."""
        fn = batch[0].fn
        flat = [item for entry in batch for item in (entry.items or ())]
        self._batches += 1
        self._batched_items += len(flat)
        self._batched_requests += len(batch)
        try:
            results = list(await self._in_pool(functools.partial(fn, flat)))
            if len(results) != len(flat):
                raise RuntimeError(
                    f"batch function returned {len(results)} results for {len(flat)} items"
                )
        except Exception as exc:
            if len(batch) == 1:
                _fail(batch[0], exc)
                return False
            logger.warning(
                "executor.batch_failed_isolating", requests=len(batch), error=type(exc).__name__
            )
            self._isolated += 1
            for entry in batch:  # isolate: one bad request must not fail the others
                if entry.future.done():
                    continue
                try:
                    own = list(await self._in_pool(functools.partial(fn, entry.items)))
                except Exception as own_exc:
                    _fail(entry, own_exc)
                else:
                    _resolve(entry, own)
            return False
        offset = 0
        for entry in batch:
            _resolve(entry, results[offset : offset + entry.weight])
            offset += entry.weight
        return True

    async def _in_pool(self, call: Callable[[], Any]) -> Any:
        if self._pool is None:  # pragma: no cover - the pool outlives every job
            raise ExecutorClosedError(f"{self._name} executor is shut down")
        return await asyncio.get_running_loop().run_in_executor(self._pool, call)

    def _fail_queued(self, error: Exception) -> None:
        while self._queue:
            entry = self._queue.popleft()
            if not entry.taken:
                self._dequeue_accounting(entry)
            _fail(entry, error)

    # ----------------------------------------------------------------- health --
    def snapshot(self) -> ExecutorSnapshot:
        now = self._clock()
        uptime = max(now - self._started_at, 1e-9)
        while self._recent_jobs and self._recent_jobs[0][0] < now - _UTILIZATION_WINDOW_SECONDS:
            self._recent_jobs.popleft()
        window = min(uptime, _UTILIZATION_WINDOW_SECONDS)
        recent_busy = sum(min(duration, window) for _, duration in self._recent_jobs)
        recent_busy += sum(min(now - start, window) for start, _ in self._active.values())
        active_busy = sum(now - start for start, _ in self._active.values())
        waits = sorted(self._waits)
        overhead, per_item = self.cost.params()

        def ratio(num: float, den: float) -> float | None:
            return round(num / den, 3) if den else None

        return ExecutorSnapshot(
            name=self._name,
            accepting=self._accepting,
            workers=self._workers,
            torch_threads=self._applied_torch_threads,
            batching_enabled=self._batching,
            batch_window_ms=self._config.batching.window_ms,
            max_batch_size=self._max_batch,
            max_queue_wait_seconds=self._max_wait,
            active_jobs=len(self._active),
            queued_requests=self._queued_requests,
            queued_items=self._queued_items,
            peak_queued_items=self._peak_queued,
            estimated_wait_seconds=round(self.predicted_wait(), 3),
            submitted_requests=self._submitted,
            completed_jobs=self._completed,
            failed_jobs=self._failed,
            rejected_requests=self._rejected,
            cancelled_requests=self._cancelled,
            isolated_retries=self._isolated,
            batches=self._batches,
            avg_batch_size=ratio(self._batched_items, self._batches),
            avg_requests_per_batch=ratio(self._batched_requests, self._batches),
            embed_calls_saved_ratio=(
                round(1 - self._batches / self._batched_requests, 3)
                if self._batched_requests
                else None
            ),
            avg_job_ms=ratio(self._busy * 1000, self._jobs_timed),
            max_job_ms=round(self._max_job * 1000, 2) if self._jobs_timed else None,
            queue_wait_ms_avg=round(sum(waits) / len(waits), 2) if waits else None,
            queue_wait_ms_p50=_percentile(waits, 50),
            queue_wait_ms_p95=_percentile(waits, 95),
            queue_wait_ms_max=round(waits[-1], 2) if waits else None,
            cost_batch_overhead_ms=round(overhead * 1000, 2),
            cost_per_log_ms=round(per_item * 1000, 3),
            utilization=round(min(1.0, (self._busy + active_busy) / (uptime * self._workers)), 3),
            utilization_1m=round(min(1.0, recent_busy / (window * self._workers)), 3),
        )


def _percentile(ordered: list[float], pct: float) -> float | None:
    if not ordered:
        return None
    k = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[k], 2)


def _resolve(entry: _Entry, value: Any) -> None:
    if not entry.future.done():
        entry.future.set_result(value)


def _fail(entry: _Entry, error: BaseException) -> None:
    if not entry.future.done():
        entry.future.set_exception(error)
