"""Circuit breaker state machine (fake clock, no I/O)."""

from __future__ import annotations

import pytest

from logclf.config.schemas import CircuitBreakerConfig
from logclf.core.exceptions import LLMUnavailableError
from logclf.llm.circuit_breaker import CircuitBreaker, CircuitState


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _breaker(threshold: int = 3, cooldown: float = 30.0) -> tuple[CircuitBreaker, Clock]:
    clock = Clock()
    config = CircuitBreakerConfig(failure_threshold=threshold, cooldown_seconds=cooldown)
    return CircuitBreaker(config, name="test", clock=clock), clock


def _open(breaker: CircuitBreaker, failures: int = 3) -> None:
    for _ in range(failures):
        trial = breaker.before_call()
        breaker.record_failure("timeout", trial)


def test_starts_closed_and_admits_calls() -> None:
    breaker, _ = _breaker()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.before_call() is False  # not a trial call


def test_opens_after_threshold_consecutive_failures() -> None:
    breaker, _ = _breaker(threshold=3)
    _open(breaker, 2)
    assert breaker.state is CircuitState.CLOSED
    _open(breaker, 1)
    snap = breaker.snapshot()
    assert snap.state is CircuitState.OPEN
    assert (snap.consecutive_failures, snap.times_opened) == (3, 1)
    assert snap.last_failure_kind == "timeout"
    assert snap.retry_in_seconds == 30.0


def test_success_resets_the_failure_count() -> None:
    breaker, _ = _breaker(threshold=3)
    _open(breaker, 2)
    breaker.record_success()
    _open(breaker, 2)
    assert breaker.state is CircuitState.CLOSED


def test_open_circuit_rejects_fast_and_counts() -> None:
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 10
    for _ in range(4):
        with pytest.raises(LLMUnavailableError) as exc_info:
            breaker.before_call()
        assert exc_info.value.kind == "circuit_open"
    snap = breaker.snapshot()
    assert snap.rejected_calls == 4
    assert snap.retry_in_seconds == 20.0


def test_half_open_allows_exactly_one_trial() -> None:
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 30
    assert breaker.state is CircuitState.HALF_OPEN
    assert breaker.snapshot().retry_in_seconds is None
    assert breaker.before_call() is True  # the trial
    with pytest.raises(LLMUnavailableError):
        breaker.before_call()  # everyone else waits for its verdict


def test_successful_trial_closes() -> None:
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 31
    trial = breaker.before_call()
    breaker.record_success(trial)
    snap = breaker.snapshot()
    assert (snap.state, snap.consecutive_failures) == (CircuitState.CLOSED, 0)
    assert breaker.before_call() is False


def test_failed_trial_reopens_for_a_full_cooldown() -> None:
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 31
    trial = breaker.before_call()
    breaker.record_failure("connection", trial)
    snap = breaker.snapshot()
    assert snap.state is CircuitState.OPEN
    assert snap.times_opened == 2
    assert snap.retry_in_seconds == 30.0


def test_released_trial_frees_the_slot() -> None:
    """A cancelled trial says nothing about the provider: let the next call try."""
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 31
    trial = breaker.before_call()
    breaker.release(trial)
    assert breaker.before_call() is True


def test_failures_while_open_do_not_reopen_or_extend() -> None:
    breaker, clock = _breaker()
    _open(breaker)
    clock.now += 10
    breaker.record_failure("timeout")  # a call admitted before opening, finishing late
    assert breaker.snapshot().times_opened == 1
    assert breaker.snapshot().retry_in_seconds == 20.0


def test_reset() -> None:
    breaker, _ = _breaker()
    _open(breaker)
    breaker.reset()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.before_call() is False


def test_threshold_of_one() -> None:
    breaker, _ = _breaker(threshold=1)
    _open(breaker, 1)
    assert breaker.state is CircuitState.OPEN


@pytest.mark.parametrize(("field", "value"), [("failure_threshold", 0), ("cooldown_seconds", 0)])
def test_config_validation(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        CircuitBreakerConfig(**{field: value})
