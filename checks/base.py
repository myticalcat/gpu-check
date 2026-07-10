import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass
class CheckOutcome:
    status: Status
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class CheckResult:
    name: str
    category: str
    status: Status
    message: str
    duration_s: float
    details: dict = field(default_factory=dict)


@dataclass
class Check:
    name: str
    category: str
    func: Callable[[], CheckOutcome]


_REGISTRY: List[Check] = []


def register(name: str, category: str):
    def decorator(func: Callable[[], CheckOutcome]):
        _REGISTRY.append(Check(name=name, category=category, func=func))
        return func

    return decorator


def get_registry() -> List[Check]:
    return list(_REGISTRY)


def clear_registry() -> None:
    _REGISTRY.clear()


def run_check(check: Check) -> CheckResult:
    start = time.monotonic()
    try:
        outcome = check.func()
    except Exception as exc:
        return CheckResult(
            name=check.name,
            category=check.category,
            status=Status.FAIL,
            message=f"unhandled exception: {exc}",
            duration_s=time.monotonic() - start,
            details={"traceback": traceback.format_exc()},
        )
    return CheckResult(
        name=check.name,
        category=check.category,
        status=outcome.status,
        message=outcome.message,
        duration_s=time.monotonic() - start,
        details=outcome.details,
    )
