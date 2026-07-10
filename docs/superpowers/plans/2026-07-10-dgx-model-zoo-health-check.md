# DGX Model Zoo Health Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `dgx_check.py`, a CLI script that verifies a DGX machine's software stack (PyTorch/CUDA/NCCL) and runs real smoke-test inference across LLM, vision, embedding, multi-GPU, and (optionally) Meta LCM workloads, reporting PASS/FAIL/SKIP to console and a JSON file.

**Architecture:** A pluggable check registry (`checks/base.py`) where each check is a small function returning a `CheckOutcome`. Check modules (`checks/stack.py`, `checks/llm.py`, `checks/vision.py`, `checks/embedding.py`, `checks/multigpu.py`, `checks/lcm.py`) register themselves via a `@register` decorator. `checks/report.py` renders results to console and JSON without depending on torch, so it stays fast to unit-test. `dgx_check.py` is the thin CLI entrypoint that wires argument parsing, environment setup, check execution, and reporting together.

**Tech Stack:** Python 3.10+, PyTorch, torchvision, transformers, sentence-transformers, pytest for tests.

## Global Constraints

- Skip-if-unavailable is uniform across all model-dependent checks (not just LCM): a missing package or checkpoint is `SKIP` with a `pip install` hint, never a crash.
- `cuda_available` is the one check where "no CUDA visible" is `FAIL`, not `SKIP` — a DGX with no visible CUDA is broken. All other GPU-dependent checks `SKIP` when CUDA is unavailable.
- Exit code is `0` unless at least one check result is `FAIL`. `SKIP` never affects the exit code.
- `requirements.txt` includes `torch`, `torchvision`, `transformers`, `sentence-transformers`, `pytest`. `fairseq2` is intentionally excluded — LCM is optional.
- `reports/` (JSON report output) is gitignored.
- Every check module lazy-imports its heavy dependency (transformers, torchvision, sentence_transformers, fairseq2) inside the check function, not at module top level, so one missing package can't break imports of other checks.
- CPU-fallback checks (`vision`, `embedding`) that ran without CUDA must annotate their message with `[ran on CPU, not testing GPU path]` so a CPU pass isn't mistaken for a GPU pass.

---

### Task 1: Project scaffolding + check registry (`checks/base.py`)

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `checks/__init__.py`
- Create: `checks/base.py`
- Create: `tests/__init__.py`
- Test: `tests/test_base.py`

**Interfaces:**
- Produces: `Status` (Enum: `PASS`, `FAIL`, `SKIP`), `CheckOutcome(status: Status, message: str, details: dict = {})`, `Check(name: str, category: str, func: Callable[[], CheckOutcome])`, `CheckResult(name: str, category: str, status: Status, message: str, duration_s: float, details: dict)`, `register(name: str, category: str) -> decorator`, `get_registry() -> list[Check]`, `clear_registry() -> None`, `run_check(check: Check) -> CheckResult`.

- [ ] **Step 1: Create project scaffolding files**

`requirements.txt`:
```
torch>=2.1
torchvision>=0.16
transformers>=4.40
sentence-transformers>=2.6
pytest>=7.0
```

`.gitignore`:
```
__pycache__/
*.pyc
.venv/
reports/
*.egg-info/
```

`checks/__init__.py`:
```python
```

`tests/__init__.py`:
```python
```

- [ ] **Step 2: Write the failing tests for the registry**

`tests/test_base.py`:
```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_base.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.base'` (or import error) for all three tests.

- [ ] **Step 4: Implement `checks/base.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_base.py -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore checks/__init__.py checks/base.py tests/__init__.py tests/test_base.py
git commit -m "feat: add check registry (checks/base.py)"
```

---

### Task 2: Report rendering (`checks/report.py`)

**Files:**
- Create: `checks/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `CheckResult`, `Status` from `checks/base.py` (Task 1).
- Produces: `summarize(results: list[CheckResult]) -> dict`, `print_console_report(results: list[CheckResult]) -> None`, `default_json_path() -> pathlib.Path`, `write_json_report(results: list[CheckResult], system_info: dict, path) -> None`.

- [ ] **Step 1: Write the failing tests**

`tests/test_report.py`:
```python
import json

from checks.base import CheckResult, Status
from checks import report


def _result(name, status, category="test"):
    return CheckResult(
        name=name, category=category, status=status, message=f"{name} message", duration_s=0.1, details={}
    )


def test_summarize_counts_each_status():
    results = [_result("a", Status.PASS), _result("b", Status.FAIL), _result("c", Status.SKIP), _result("d", Status.PASS)]
    summary = report.summarize(results)
    assert summary == {"passed": 2, "failed": 1, "skipped": 1}


def test_write_json_report_creates_expected_structure(tmp_path):
    results = [_result("a", Status.PASS)]
    out_path = tmp_path / "nested" / "report.json"

    report.write_json_report(results, {"torch_version": "2.0.0"}, out_path)

    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert payload["system"] == {"torch_version": "2.0.0"}
    assert payload["summary"] == {"passed": 1, "failed": 0, "skipped": 0}
    assert payload["results"][0]["name"] == "a"
    assert payload["results"][0]["status"] == "PASS"


def test_print_console_report_does_not_raise(capsys):
    results = [_result("a", Status.PASS), _result("b", Status.FAIL)]
    report.print_console_report(results)
    captured = capsys.readouterr()
    assert "a" in captured.out
    assert "b" in captured.out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_report.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.report'`

- [ ] **Step 3: Implement `checks/report.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_report.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add checks/report.py tests/test_report.py
git commit -m "feat: add console and JSON report rendering"
```

---

### Task 3: Stack sanity checks, part A (`checks/stack.py` — single-GPU checks)

**Files:**
- Create: `checks/stack.py`
- Test: `tests/test_stack.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py` (Task 1).
- Produces: `torch_import() -> CheckOutcome`, `cuda_available() -> CheckOutcome`, `gpu_enumeration() -> CheckOutcome`, `per_gpu_tensor_alloc() -> CheckOutcome`, `get_system_info() -> dict` (used by `dgx_check.py` in Task 10).

- [ ] **Step 1: Write the failing tests**

`tests/test_stack.py`:
```python
import torch

from checks import stack


def test_cuda_available_fails_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.cuda_available()
    assert outcome.status.value == "FAIL"


def test_cuda_available_passes_when_cuda_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    outcome = stack.cuda_available()
    assert outcome.status.value == "PASS"
    assert "2 device" in outcome.message


def test_gpu_enumeration_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.gpu_enumeration()
    assert outcome.status.value == "SKIP"


def test_per_gpu_tensor_alloc_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.per_gpu_tensor_alloc()
    assert outcome.status.value == "SKIP"


def test_get_system_info_reports_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = stack.get_system_info()
    assert info["cuda_available"] is False
    assert info["gpus"] == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stack.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.stack'`

- [ ] **Step 3: Implement `checks/stack.py` (part A — leave room for part B in Task 4)**

```python
import platform

import torch

from .base import CheckOutcome, Status, register


@register(name="torch_import", category="stack")
def torch_import() -> CheckOutcome:
    return CheckOutcome(
        status=Status.PASS,
        message=f"torch {torch.__version__} imported",
        details={"torch_version": torch.__version__},
    )


@register(name="cuda_available", category="stack")
def cuda_available() -> CheckOutcome:
    if torch.cuda.is_available():
        return CheckOutcome(
            status=Status.PASS,
            message=f"CUDA available, {torch.cuda.device_count()} device(s) visible",
        )
    return CheckOutcome(
        status=Status.FAIL,
        message="torch.cuda.is_available() returned False - no CUDA visible",
    )


@register(name="gpu_enumeration", category="stack")
def gpu_enumeration() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping GPU enumeration")
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {"index": i, "name": props.name, "total_memory_gb": round(props.total_memory / (1024**3), 2)}
        )
    return CheckOutcome(status=Status.PASS, message=f"found {len(gpus)} GPU(s)", details={"gpus": gpus})


@register(name="per_gpu_tensor_alloc", category="stack")
def per_gpu_tensor_alloc() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping tensor allocation")
    checksums = {}
    for i in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{i}")
        a = torch.randn(512, 512, device=device)
        b = torch.randn(512, 512, device=device)
        c = a @ b
        torch.cuda.synchronize(device)
        checksums[i] = float(c.sum().item())
    return CheckOutcome(
        status=Status.PASS,
        message=f"allocated + matmul on {len(checksums)} GPU(s)",
        details={"checksums": checksums},
    )


def get_system_info() -> dict:
    info = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpus": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpus"].append(
                {"index": i, "name": props.name, "total_memory_gb": round(props.total_memory / (1024**3), 2)}
            )
    return info
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stack.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add checks/stack.py tests/test_stack.py
git commit -m "feat: add single-GPU stack sanity checks"
```

---

### Task 4: NCCL all-reduce check (`checks/stack.py` — multi-GPU)

**Files:**
- Modify: `checks/stack.py` (append to end of file)
- Modify: `tests/test_stack.py` (append tests)

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `nccl_allreduce() -> CheckOutcome`, registered under category `stack`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_stack.py`:
```python
def test_nccl_allreduce_skips_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = stack.nccl_allreduce()
    assert outcome.status.value == "SKIP"


def test_nccl_allreduce_skips_with_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    outcome = stack.nccl_allreduce()
    assert outcome.status.value == "SKIP"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stack.py -v -k nccl`
Expected: `AttributeError: module 'checks.stack' has no attribute 'nccl_allreduce'`

- [ ] **Step 3: Append `nccl_allreduce` to `checks/stack.py`**

Add these imports to the top of `checks/stack.py` (alongside the existing `import platform` / `import torch`):
```python
import os

import torch.distributed as dist
import torch.multiprocessing as mp
```

Append to the end of `checks/stack.py`:
```python
def _nccl_allreduce_worker(rank: int, world_size: int, result_queue) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    tensor = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    dist.destroy_process_group()
    result_queue.put((rank, tensor.item()))


@register(name="nccl_allreduce", category="stack")
def nccl_allreduce() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping NCCL all-reduce")
    world_size = torch.cuda.device_count()
    if world_size < 2:
        return CheckOutcome(
            status=Status.SKIP, message=f"only {world_size} GPU visible, need >=2 for NCCL all-reduce"
        )

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs = []
    for rank in range(world_size):
        p = ctx.Process(target=_nccl_allreduce_worker, args=(rank, world_size, result_queue))
        p.start()
        procs.append(p)
    for p in procs:
        p.join(timeout=60)

    expected = sum(r + 1 for r in range(world_size))
    values = {}
    while not result_queue.empty():
        rank, value = result_queue.get()
        values[rank] = value

    if len(values) != world_size or any(abs(v - expected) > 1e-3 for v in values.values()):
        return CheckOutcome(
            status=Status.FAIL,
            message=f"NCCL all-reduce mismatch: expected {expected} from each rank, got {values}",
        )
    return CheckOutcome(
        status=Status.PASS,
        message=f"NCCL all-reduce across {world_size} GPUs succeeded",
        details={"values": values},
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stack.py -v`
Expected: 7 passed

Note: the `SKIP` paths (no CUDA / <2 GPUs) are covered by these unit tests. The `PASS` path requires real multi-GPU hardware and is validated manually on the DGX in Task 10's end-to-end step, per the spec's testing plan.

- [ ] **Step 5: Commit**

```bash
git add checks/stack.py tests/test_stack.py
git commit -m "feat: add NCCL all-reduce multi-GPU check"
```

---

### Task 5: LLM generation smoke test (`checks/llm.py`)

**Files:**
- Create: `checks/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `llm_generation() -> CheckOutcome`, registered under category `model`.

- [ ] **Step 1: Write the failing test**

`tests/test_llm.py`:
```python
import sys

from checks import llm


def test_llm_generation_skips_when_transformers_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    outcome = llm.llm_generation()
    assert outcome.status.value == "SKIP"
    assert "transformers" in outcome.message
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_llm.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.llm'`

- [ ] **Step 3: Implement `checks/llm.py`**

```python
import time

from .base import CheckOutcome, Status, register

_MODEL_NAME = "sshleifer/tiny-gpt2"


@register(name="llm_generation", category="model")
def llm_generation() -> CheckOutcome:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"transformers not installed ({exc}); run `pip install transformers`",
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(_MODEL_NAME)
    except OSError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"could not load {_MODEL_NAME} (offline and not cached?): {exc}",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    inputs = tokenizer("The DGX health check says", return_tensors="pt").to(device)

    start = time.monotonic()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=8)
    duration = time.monotonic() - start

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    n_tokens = output_ids.shape[-1] - inputs["input_ids"].shape[-1]
    tokens_per_sec = n_tokens / duration if duration > 0 else float("inf")

    message = f"generated {n_tokens} tokens on {device} ({tokens_per_sec:.1f} tok/s)"
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={"device": device, "tokens_per_sec": round(tokens_per_sec, 2), "sample_text": text},
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_llm.py -v`
Expected: 1 passed

Note: `sshleifer/tiny-gpt2` is a ~2MB public test checkpoint on Hugging Face, chosen instead of full GPT-2 to keep the smoke test fast. The PASS path (actually downloading and generating) is validated manually in Task 10 since it needs network or a pre-warmed cache.

- [ ] **Step 5: Commit**

```bash
git add checks/llm.py tests/test_llm.py
git commit -m "feat: add LLM generation smoke test"
```

---

### Task 6: Vision forward-pass smoke test (`checks/vision.py`)

**Files:**
- Create: `checks/vision.py`
- Test: `tests/test_vision.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `vision_forward_pass() -> CheckOutcome`, registered under category `model`.

- [ ] **Step 1: Write the failing test**

`tests/test_vision.py`:
```python
import sys

from checks import vision


def test_vision_forward_pass_skips_when_torchvision_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", None)
    monkeypatch.setitem(sys.modules, "torchvision.models", None)
    outcome = vision.vision_forward_pass()
    assert outcome.status.value == "SKIP"
    assert "torchvision" in outcome.message
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vision.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.vision'`

- [ ] **Step 3: Implement `checks/vision.py`**

Uses randomly initialized (`weights=None`) ResNet-18 so the check needs no download and always exercises a real forward pass, online or offline.

```python
import time

from .base import CheckOutcome, Status, register


@register(name="vision_forward_pass", category="model")
def vision_forward_pass() -> CheckOutcome:
    try:
        import torch
        import torchvision.models as models
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"torchvision not installed ({exc}); run `pip install torchvision`",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=None).to(device)
    model.eval()
    sample = torch.randn(1, 3, 224, 224, device=device)

    start = time.monotonic()
    with torch.no_grad():
        output = model(sample)
    duration = time.monotonic() - start

    message = f"resnet18 forward pass on {device} in {duration * 1000:.1f}ms, output shape {tuple(output.shape)}"
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={
            "device": device,
            "duration_ms": round(duration * 1000, 2),
            "output_shape": list(output.shape),
        },
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_vision.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add checks/vision.py tests/test_vision.py
git commit -m "feat: add vision forward-pass smoke test"
```

---

### Task 7: Embedding encode smoke test (`checks/embedding.py`)

**Files:**
- Create: `checks/embedding.py`
- Test: `tests/test_embedding.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `embedding_encode() -> CheckOutcome`, registered under category `model`.

- [ ] **Step 1: Write the failing test**

`tests/test_embedding.py`:
```python
import sys

from checks import embedding


def test_embedding_encode_skips_when_sentence_transformers_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    outcome = embedding.embedding_encode()
    assert outcome.status.value == "SKIP"
    assert "sentence-transformers" in outcome.message
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_embedding.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.embedding'`

- [ ] **Step 3: Implement `checks/embedding.py`**

```python
import time

from .base import CheckOutcome, Status, register

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@register(name="embedding_encode", category="model")
def embedding_encode() -> CheckOutcome:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"sentence-transformers not installed ({exc}); run `pip install sentence-transformers`",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = SentenceTransformer(_MODEL_NAME, device=device)
    except OSError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=f"could not load {_MODEL_NAME} (offline and not cached?): {exc}",
        )

    start = time.monotonic()
    embedding_vector = model.encode("DGX health check sample sentence.")
    duration = time.monotonic() - start

    message = (
        f"encoded sentence on {device} in {duration * 1000:.1f}ms, "
        f"embedding dim {embedding_vector.shape[0]}"
    )
    if device == "cpu":
        message += " [ran on CPU, not testing GPU path]"

    return CheckOutcome(
        status=Status.PASS,
        message=message,
        details={
            "device": device,
            "duration_ms": round(duration * 1000, 2),
            "embedding_dim": int(embedding_vector.shape[0]),
        },
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_embedding.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add checks/embedding.py tests/test_embedding.py
git commit -m "feat: add embedding encode smoke test"
```

---

### Task 8: Multi-GPU model forward pass (`checks/multigpu.py`)

**Files:**
- Create: `checks/multigpu.py`
- Test: `tests/test_multigpu.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `multi_gpu_forward() -> CheckOutcome`, registered under category `model`.

Design note: this check uses `nn.DataParallel` (single-process, batch split across GPUs) rather than a full multi-process DDP setup, since the raw NCCL collective is already exercised by `nccl_allreduce` (Task 4). This keeps the check focused on "does an actual model's forward pass cooperate across GPUs" without duplicating the multiprocessing machinery.

- [ ] **Step 1: Write the failing tests**

`tests/test_multigpu.py`:
```python
import torch

from checks import multigpu


def test_multi_gpu_forward_skips_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    outcome = multigpu.multi_gpu_forward()
    assert outcome.status.value == "SKIP"


def test_multi_gpu_forward_skips_with_one_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    outcome = multigpu.multi_gpu_forward()
    assert outcome.status.value == "SKIP"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_multigpu.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.multigpu'`

- [ ] **Step 3: Implement `checks/multigpu.py`**

```python
import time

import torch
import torch.nn as nn

from .base import CheckOutcome, Status, register


@register(name="multi_gpu_forward", category="model")
def multi_gpu_forward() -> CheckOutcome:
    if not torch.cuda.is_available():
        return CheckOutcome(status=Status.SKIP, message="no CUDA available, skipping multi-GPU check")
    device_count = torch.cuda.device_count()
    if device_count < 2:
        return CheckOutcome(
            status=Status.SKIP, message=f"only {device_count} GPU visible, need >=2 for multi-GPU check"
        )

    model = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))
    model = nn.DataParallel(model, device_ids=list(range(device_count))).cuda()
    sample = torch.randn(device_count * 32, 1024, device="cuda")

    start = time.monotonic()
    with torch.no_grad():
        output = model(sample)
    torch.cuda.synchronize()
    duration = time.monotonic() - start

    return CheckOutcome(
        status=Status.PASS,
        message=(
            f"DataParallel forward across {device_count} GPUs in {duration * 1000:.1f}ms, "
            f"output shape {tuple(output.shape)}"
        ),
        details={
            "device_count": device_count,
            "duration_ms": round(duration * 1000, 2),
            "output_shape": list(output.shape),
        },
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_multigpu.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add checks/multigpu.py tests/test_multigpu.py
git commit -m "feat: add multi-GPU DataParallel forward-pass check"
```

---

### Task 9: LCM pluggable check (`checks/lcm.py`)

**Files:**
- Create: `checks/lcm.py`
- Test: `tests/test_lcm.py`

**Interfaces:**
- Consumes: `CheckOutcome`, `Status`, `register` from `checks/base.py`.
- Produces: `lcm_smoke_test() -> CheckOutcome`, registered under category `model`. Reads checkpoint path from the `LCM_CHECKPOINT_DIR` env var (set by `dgx_check.py`'s `--lcm-checkpoint` flag in Task 10).

Scope note: Meta's LCM stack (fairseq2 + SONAR embedding space) doesn't have a stable, well-documented public inference API to safely call from a generic script. This check verifies the two real prerequisites — `fairseq2` importable and a checkpoint directory configured — and reports `SKIP` either way, since it never claims to run inference it can't reliably perform. This matches the design's LCM scope: a clean extension point, not full LCM inference. If deeper LCM support is wanted later, extend `lcm_smoke_test` to call the actual pipeline once fairseq2 is available to test against.

- [ ] **Step 1: Write the failing tests**

`tests/test_lcm.py`:
```python
import sys
import types

from checks import lcm


def test_lcm_skips_when_fairseq2_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "fairseq2", None)
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert "fairseq2" in outcome.message


def test_lcm_skips_when_checkpoint_missing(monkeypatch):
    fake_fairseq2 = types.ModuleType("fairseq2")
    monkeypatch.setitem(sys.modules, "fairseq2", fake_fairseq2)
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert "checkpoint" in outcome.message.lower()


def test_lcm_skips_with_explanation_when_prerequisites_present(monkeypatch, tmp_path):
    fake_fairseq2 = types.ModuleType("fairseq2")
    monkeypatch.setitem(sys.modules, "fairseq2", fake_fairseq2)
    monkeypatch.setenv("LCM_CHECKPOINT_DIR", str(tmp_path))
    outcome = lcm.lcm_smoke_test()
    assert outcome.status.value == "SKIP"
    assert str(tmp_path) in outcome.message
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_lcm.py -v`
Expected: `ModuleNotFoundError: No module named 'checks.lcm'`

- [ ] **Step 3: Implement `checks/lcm.py`**

```python
import os
from pathlib import Path

from .base import CheckOutcome, Status, register

_CHECKPOINT_ENV_VAR = "LCM_CHECKPOINT_DIR"


@register(name="lcm_smoke_test", category="model")
def lcm_smoke_test() -> CheckOutcome:
    try:
        import fairseq2  # noqa: F401
    except ImportError as exc:
        return CheckOutcome(
            status=Status.SKIP,
            message=(
                f"fairseq2 not installed ({exc}); LCM needs Meta's fairseq2/LCM stack, "
                "see https://github.com/facebookresearch/large_concept_model"
            ),
        )

    checkpoint_dir = os.environ.get(_CHECKPOINT_ENV_VAR)
    if not checkpoint_dir or not Path(checkpoint_dir).exists():
        return CheckOutcome(
            status=Status.SKIP,
            message=f"no LCM checkpoint found; set {_CHECKPOINT_ENV_VAR} to a valid checkpoint directory",
        )

    return CheckOutcome(
        status=Status.SKIP,
        message=(
            f"fairseq2 installed and checkpoint dir found at {checkpoint_dir}, but this script only "
            "verifies prerequisites - extend lcm_smoke_test() to call your LCM inference pipeline"
        ),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_lcm.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add checks/lcm.py tests/test_lcm.py
git commit -m "feat: add LCM prerequisite check (pluggable, always skips)"
```

---

### Task 10: CLI entrypoint (`dgx_check.py`) and end-to-end verification

**Files:**
- Create: `dgx_check.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `get_registry`, `run_check`, `Status`, `Check`, `CheckResult` from `checks/base.py`; `print_console_report`, `default_json_path`, `write_json_report` from `checks/report.py`; `get_system_info` from `checks/stack.py`; all `@register`-decorated check functions (imported for their registration side effect).
- Produces: `parse_args(argv=None) -> argparse.Namespace`, `apply_env(args) -> None`, `filter_checks(checks, only: str | None) -> list`, `exit_code_for(results) -> int`, `main(argv=None) -> int`.

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:
```python
import os

from checks.base import Check, CheckResult, Status
import dgx_check


def test_parse_args_defaults():
    args = dgx_check.parse_args([])
    assert args.offline is False
    assert args.cache_dir is None
    assert args.only is None
    assert args.lcm_checkpoint is None
    assert args.json_out is None


def test_parse_args_only_flag():
    args = dgx_check.parse_args(["--only", "stack,llm"])
    assert args.only == "stack,llm"


def test_filter_checks_returns_all_when_only_none():
    checks = [
        Check(name="a", category="stack", func=lambda: None),
        Check(name="b", category="model", func=lambda: None),
    ]
    assert dgx_check.filter_checks(checks, None) == checks


def test_filter_checks_filters_by_category():
    checks = [
        Check(name="a", category="stack", func=lambda: None),
        Check(name="b", category="model", func=lambda: None),
    ]
    filtered = dgx_check.filter_checks(checks, "model")
    assert [c.name for c in filtered] == ["b"]


def test_apply_env_sets_offline_vars(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    args = dgx_check.parse_args(["--offline"])
    dgx_check.apply_env(args)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_apply_env_sets_lcm_checkpoint(monkeypatch):
    monkeypatch.delenv("LCM_CHECKPOINT_DIR", raising=False)
    args = dgx_check.parse_args(["--lcm-checkpoint", "/tmp/lcm"])
    dgx_check.apply_env(args)
    assert os.environ["LCM_CHECKPOINT_DIR"] == "/tmp/lcm"


def _result(status):
    return CheckResult(name="a", category="test", status=status, message="", duration_s=0.0, details={})


def test_exit_code_for_returns_zero_when_no_failures():
    results = [_result(Status.PASS), _result(Status.SKIP)]
    assert dgx_check.exit_code_for(results) == 0


def test_exit_code_for_returns_one_when_any_failure():
    results = [_result(Status.PASS), _result(Status.FAIL)]
    assert dgx_check.exit_code_for(results) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli.py -v`
Expected: `ModuleNotFoundError: No module named 'dgx_check'`

- [ ] **Step 3: Implement `dgx_check.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cli.py -v`
Expected: 8 passed

- [ ] **Step 5: Run the full test suite**

Run: `pytest -v`
Expected: all tests across `tests/test_base.py`, `tests/test_report.py`, `tests/test_stack.py`, `tests/test_llm.py`, `tests/test_vision.py`, `tests/test_embedding.py`, `tests/test_multigpu.py`, `tests/test_lcm.py`, `tests/test_cli.py` pass.

- [ ] **Step 6: Install dependencies and run the script end-to-end**

```bash
pip install -r requirements.txt
python dgx_check.py
```

Expected on a machine without CUDA (e.g. a dev laptop): `cuda_available` shows `FAIL`; `gpu_enumeration`, `per_gpu_tensor_alloc`, `nccl_allreduce`, `multi_gpu_forward` show `SKIP`; `vision_forward_pass` and `embedding_encode` show `PASS` with the `[ran on CPU, not testing GPU path]` annotation (network required for the embedding model and LLM checkpoint on first run); `llm_generation` shows `PASS` if network/cache available, else `SKIP`; `lcm_smoke_test` shows `SKIP` (fairseq2 not installed). Overall exit code is `1` because of the `cuda_available` FAIL — this is expected off-DGX behavior per the spec.

A `reports/<timestamp>.json` file should be created; inspect it to confirm it contains `system`, `results`, and `summary` keys matching the console output.

On the actual DGX (final validation, run manually by the user when the machine is available): all `stack` and `model` checks should `PASS` (LCM still `SKIP`s unless fairseq2 + a checkpoint are configured), and the exit code should be `0`.

- [ ] **Step 7: Commit**

```bash
git add dgx_check.py tests/test_cli.py
git commit -m "feat: add dgx_check.py CLI entrypoint"
```

---

## Post-plan: spec coverage check

- Framework stack sanity → Tasks 3, 4 (`checks/stack.py`).
- LLM smoke test → Task 5 (`checks/llm.py`).
- Vision smoke test → Task 6 (`checks/vision.py`).
- Embedding smoke test → Task 7 (`checks/embedding.py`).
- Multi-GPU smoke test → Task 8 (`checks/multigpu.py`).
- LCM pluggable/skip-if-unavailable → Task 9 (`checks/lcm.py`).
- Online/offline model sourcing → Task 10 (`--offline`, `--cache-dir` flags in `dgx_check.py`).
- Console + JSON reporting → Task 2 (`checks/report.py`), wired in Task 10.
- Exit code semantics (FAIL-only, SKIP doesn't fail) → Task 10 (`exit_code_for`).
- No-CUDA error handling (FAIL on `cuda_available`, SKIP/CPU-fallback elsewhere) → Tasks 3, 5, 6, 7, 8.
