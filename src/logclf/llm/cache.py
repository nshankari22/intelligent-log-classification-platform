"""Cross-request cache for LLM decisions (in-process, TTL + LRU, single-flight).

* **Key** = hash of (normalised message, normalised source, provider, model, prompt
  version). Changing the provider, the model or any prompt text therefore
  invalidates every earlier entry automatically - no manual flush needed.
* **TTL + LRU** bound memory and staleness (``llm.cache`` in ``configs/llm.yaml``).
* **Single-flight**: concurrent requests for the same key share one in-flight LLM
  call instead of each paying for it.
* Only valid answers are cached; failures are never cached, so a transient outage
  does not poison later requests.

The cache is per process. With several API workers each has its own; a shared
backend (e.g. Redis) can implement the same interface later.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from logclf.core.exceptions import LLMTransientError
from logclf.core.models import LLMDecision, LogRecord

Clock = Callable[[], float]
#: ``kind`` of the error waiters see when the owning request was cancelled.
_OWNER_CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    computed: int
    joined: int
    evictions: int
    expirations: int
    size: int

    @property
    def requests(self) -> int:
        return self.hits + self.computed + self.joined

    @property
    def hit_rate(self) -> float:
        """Share of requests that did not trigger a new LLM call."""
        return (self.hits + self.joined) / self.requests if self.requests else 0.0


class LLMDecisionCache:
    def __init__(
        self, *, max_entries: int, ttl_seconds: float, clock: Clock = time.monotonic
    ) -> None:
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, LLMDecision]] = OrderedDict()
        self._inflight: dict[str, asyncio.Future[LLMDecision]] = {}
        self._hits = self._computed = self._joined = self._evictions = self._expirations = 0

    # ------------------------------------------------------------------ keys --
    @staticmethod
    def key(record: LogRecord, *, provider: str, model: str, prompt_version: str) -> str:
        payload = json.dumps(
            [
                " ".join(record.message.split()),
                (record.source or "").strip().casefold(),
                provider,
                model,
                prompt_version,
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- access --
    def get(self, key: str) -> LLMDecision | None:
        """Cached decision (marked ``cached=True``) or None; counts a hit when found."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_at, decision = entry
        if self._clock() - stored_at > self._ttl:
            del self._entries[key]
            self._expirations += 1
            return None
        self._entries.move_to_end(key)
        self._hits += 1
        return dataclasses.replace(decision, cached=True)

    def put(self, key: str, decision: LLMDecision) -> None:
        self._entries[key] = (self._clock(), dataclasses.replace(decision, cached=False))
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1

    async def get_or_compute(
        self, key: str, compute: Callable[[], Awaitable[LLMDecision]]
    ) -> LLMDecision:
        cached = self.get(key)
        if cached is not None:
            return cached
        while (pending := self._inflight.get(key)) is not None:
            self._joined += 1
            try:
                return dataclasses.replace(await asyncio.shield(pending), cached=True)
            except LLMTransientError as exc:
                if exc.kind != _OWNER_CANCELLED:
                    raise
                # The owner's request was cancelled (e.g. its deadline expired), not the
                # call itself: this request still has time, so take over the call.
                self._joined -= 1
                cached = self.get(key)
                if cached is not None:
                    return cached

        future: asyncio.Future[LLMDecision] = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        self._computed += 1
        try:
            decision = await compute()
        except BaseException as exc:
            # Waiters must get an ordinary LLM error (-> fallback), never the
            # owner's cancellation, which would abort *their* request.
            shared: BaseException = (
                exc
                if isinstance(exc, Exception)
                else LLMTransientError(
                    "shared in-flight LLM call was cancelled", kind=_OWNER_CANCELLED
                )
            )
            future.set_exception(shared)
            future.exception()  # mark retrieved: no "exception never retrieved" warning
            raise
        else:
            self.put(key, decision)
            future.set_result(decision)
            return decision
        finally:
            self._inflight.pop(key, None)

    # ----------------------------------------------------------- maintenance --
    def invalidate(self, key: str) -> bool:
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> CacheStats:
        return CacheStats(
            hits=self._hits,
            computed=self._computed,
            joined=self._joined,
            evictions=self._evictions,
            expirations=self._expirations,
            size=len(self._entries),
        )
