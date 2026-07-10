import time

import pytest

from checks.base import CheckOutcome, Status, register, get_registry, clear_registry, run_check


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_registry()
    yield
    clear_registry()


def test_register_adds_check_to_registry():
    @register(name="fake_pass", category="test")
    def fake_pass():
        return CheckOutcome(status=Status.PASS, message="ok")

    registry = get_registry()
    assert len(registry) == 1
    assert registry[0].name == "fake_pass"
    assert registry[0].category == "test"


def test_run_check_returns_result_with_duration():
    @register(name="fake_slow_pass", category="test")
    def fake_slow_pass():
        time.sleep(0.01)
        return CheckOutcome(status=Status.PASS, message="ok", details={"x": 1})

    check = get_registry()[0]
    result = run_check(check)

    assert result.name == "fake_slow_pass"
    assert result.category == "test"
    assert result.status == Status.PASS
    assert result.message == "ok"
    assert result.details == {"x": 1}
    assert result.duration_s >= 0.01


def test_run_check_catches_exception_as_fail():
    @register(name="fake_broken", category="test")
    def fake_broken():
        raise RuntimeError("boom")

    check = get_registry()[0]
    result = run_check(check)

    assert result.status == Status.FAIL
    assert "boom" in result.message
    assert "traceback" in result.details
