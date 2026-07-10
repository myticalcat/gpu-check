import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from .base import CheckResult, Status

_COLOR = {
    Status.PASS: "\033[32m",
    Status.FAIL: "\033[31m",
    Status.SKIP: "\033[33m",
}
_RESET = "\033[0m"


def summarize(results: List[CheckResult]) -> dict:
    return {
        "passed": sum(1 for r in results if r.status == Status.PASS),
        "failed": sum(1 for r in results if r.status == Status.FAIL),
        "skipped": sum(1 for r in results if r.status == Status.SKIP),
    }


def print_console_report(results: List[CheckResult]) -> None:
    name_width = max((len(r.name) for r in results), default=4)
    for r in results:
        color = _COLOR.get(r.status, "")
        status_label = f"{color}{r.status.value:<4}{_RESET}"
        print(f"[{status_label}] {r.name:<{name_width}}  {r.message}  ({r.duration_s:.2f}s)")

    summary = summarize(results)
    print(f"\n{summary['passed']} passed, {summary['failed']} failed, {summary['skipped']} skipped")


def default_json_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("reports") / f"{timestamp}.json"


def write_json_report(results: List[CheckResult], system_info: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": system_info,
        "results": [
            {
                "name": r.name,
                "category": r.category,
                "status": r.status.value,
                "message": r.message,
                "duration_s": r.duration_s,
                "details": r.details,
            }
            for r in results
        ],
        "summary": summarize(results),
    }
    path.write_text(json.dumps(payload, indent=2))
