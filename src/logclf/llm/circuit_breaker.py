"""Circuit breaker for the LLM provider.

Without it, a provider outage costs every escalated log the full retry sequence
(up to ``max_attempts`` x timeout + backoff) before falling back. With it::

    CLOSED ──N consecutive transient failures──► OPEN ──cooldown elapsed──► HALF_OPEN
      ▲                                           ▲                            │
      │                                           └────── trial call fails ────┤
      └──────────────────────────── trial call succeeds ───────────────────────┘

* **CLOSED**: calls go through; consecutive transient failures are counted.
* **OPEN**: calls are rejected immediately (:class:`LLMUnavailableError`,
  ``kind="circuit_open"``), so the pipeline falls back without waiting.
* **HALF_OPEN**: exactly one trial call is let through; the others are rejected
  until it finishes.

Only *transient* failures (timeouts, connection errors, 429, 5xx - after the
provider's own retries) count. A permanent error such as a 401, or an answer that
fails validation, proves the provider is reachable, so it counts as success for
liveness. A cancelled call (e.g. the request deadline expired) proves nothing and
is ignored.

The breaker is used from a single event loop and holds no locks: every state
change happens synchronously between ``await`` points.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from logclf.config.schemas import CircuitBreakerConfig
from logclf.core.exceptions import LLMUnavailableError
from logclf.core.logging import get_logger

logger = get_logger(__name__)

Clock = Callable[[], float]


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class CircuitSnapshot:
    """Point-in-time view for ``/health`` and logs."""

    state: CircuitState
    consecutive_failures: int
    failure_threshold: int
    cooldown_seconds: float
    retry_in_seconds: float | None  # time until a trial call is allowed (OPEN only)
    times_opened: int
    rejected_calls: int
    last_failure_kind: str | None


class CircuitBreaker:
    def __init__(
        self, config: CircuitBreakerConfig, *, name: str = "llm", clock: Clock = time.monotonic
    ) -> None:
        self._threshold = config.failure_threshold
        self._cooldown = config.cooldown_seconds
        self._name = name
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trial_in_flight = False
        self._times_opened = 0
        self._rejected = 0
        self._last_failure_kind: str | None = None

    # ------------------------------------------------------------------ state --
    @property
    def state(self) -> CircuitState:
        """Current state; an expired OPEN period reads as HALF_OPEN."""
        if self._state is CircuitState.OPEN and self._cooldown_elapsed():
            return CircuitState.HALF_OPEN
        return self._state

    def snapshot(self) -> CircuitSnapshot:
        state = self.state
        retry_in = None
        if state is CircuitState.OPEN:
            retry_in = round(max(0.0, self._opened_at + self._cooldown - self._clock()), 3)
        return CircuitSnapshot(
            state=state,
            consecutive_failures=self._failures,
            failure_threshold=self._threshold,
            cooldown_seconds=self._cooldown,
            retry_in_seconds=retry_in,
            times_opened=self._times_opened,
            rejected_calls=self._rejected,
            last_failure_kind=self._last_failure_kind,
        )

    # ------------------------------------------------------------- protocol --
    def before_call(self) -> bool:
        """Admit a call or raise :class:`LLMUnavailableError` (``circuit_open``).

        Returns True when the admitted call is the HALF_OPEN trial; pass that flag
        back to :meth:`record_success` / :meth:`record_failure` / :meth:`release`.
        """
        if self._state is CircuitState.CLOSED:
            return False
        if self._state is CircuitState.OPEN and self._cooldown_elapsed():
            self._state = CircuitState.HALF_OPEN
            logger.info("llm.circuit.half_open", provider=self._name)
        if self._state is CircuitState.HALF_OPEN and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        self._rejected += 1
        raise LLMUnavailableError(
            f"{self._name}: circuit open after {self._failures} consecutive failures",
            kind="circuit_open",
        )

    def record_success(self, trial: bool = False) -> None:
        if trial:
            self._trial_in_flight = False
        if self._state is not CircuitState.CLOSED:
            logger.info("llm.circuit.closed", provider=self._name)
        self._state = CircuitState.CLOSED
        self._failures = 0

    def record_failure(self, kind: str | None = None, trial: bool = False) -> None:
        if trial:
            self._trial_in_flight = False
        self._failures += 1
        self._last_failure_kind = kind
        if trial or (self._state is CircuitState.CLOSED and self._failures >= self._threshold):
            self._open(kind)

    def release(self, trial: bool = False) -> None:
        """The admitted call ended without a verdict (cancelled): free the trial slot."""
        if trial:
            self._trial_in_flight = False

    def reset(self) -> None:
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._trial_in_flight = False

    # -------------------------------------------------------------- internals --
    def _cooldown_elapsed(self) -> bool:
        return self._clock() - self._opened_at >= self._cooldown

    def _open(self, kind: str | None) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
        self._times_opened += 1
        logger.warning(
            "llm.circuit.opened",
            provider=self._name,
            consecutive_failures=self._failures,
            last_failure_kind=kind,
            cooldown_seconds=self._cooldown,
        )
