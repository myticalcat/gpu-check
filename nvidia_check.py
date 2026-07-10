#!/usr/bin/env python3
import argparse
import os
import sys
from typing import List, Optional

from checks.base import Check, CheckResult, Status, get_registry, run_check
from checks import report


def _import_all_checks() -> None:
    from checks import stack, llm, vision, embedding, multigpu, lcm  # noqa: F401


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a DGX machine's software stack and model execution health."
    )
    parser.add_argument(
        "--offline", action="store_true", help="Only use locally cached models/checkpoints, no network calls"
    )
    parser.add_argument("--cache-dir", default=None, help="Override the Hugging Face cache directory (sets HF_HOME)")
    parser.add_argument("--only", default=None, help="Comma-separated list of categories to run (default: all)")
    parser.add_argument(
        "--lcm-checkpoint", default=None, help="Path to a local LCM checkpoint directory (sets LCM_CHECKPOINT_DIR)"
    )
    parser.add_argument("--json-out", default=None, help="Path to write the JSON report (default: reports/<timestamp>.json)")
    return parser.parse_args(argv)


def apply_env(args: argparse.Namespace) -> None:
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir
    if args.lcm_checkpoint:
        os.environ["LCM_CHECKPOINT_DIR"] = args.lcm_checkpoint


def filter_checks(checks: List[Check], only: Optional[str]) -> List[Check]:
    if not only:
        return checks
    categories = {c.strip() for c in only.split(",") if c.strip()}
    return [c for c in checks if c.category in categories]


def exit_code_for(results: List[CheckResult]) -> int:
    return 1 if any(r.status == Status.FAIL for r in results) else 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    apply_env(args)
    _import_all_checks()

    checks = filter_checks(get_registry(), args.only)
    if args.only and not checks:
        print(f"warning: --only '{args.only}' matched no checks", file=sys.stderr)
    results = [run_check(c) for c in checks]

    from checks.stack import get_system_info

    system_info = get_system_info()

    report.print_console_report(results)

    json_path = args.json_out or report.default_json_path()
    report.write_json_report(results, system_info, json_path)
    print(f"\nJSON report written to {json_path}")

    return exit_code_for(results)


if __name__ == "__main__":
    sys.exit(main())
