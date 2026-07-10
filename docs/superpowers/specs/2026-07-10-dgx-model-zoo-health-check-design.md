# DGX Model Zoo Health Check — Design

## Purpose

A script to verify a DGX machine is actually ready to serve/run deep learning
workloads — not just that drivers are installed, but that the real software
stack (PyTorch, CUDA, NCCL) and representative model types (LLM, vision,
embedding, multi-GPU, and optionally Meta's LCM) load and run correctly on
the GPUs.

Hardware-layer checks (nvidia-smi, driver version, NVLink topology, ECC) and
multi-node/InfiniBand checks are explicitly out of scope for this script —
it assumes the box itself is healthy and focuses on the software stack and
model execution.

## Architecture

A single CLI entrypoint (`dgx_check.py`) built on a pluggable check
registry. Each check is a small function registered with a name and
category. A check returns a `CheckResult` with:

- `status`: `PASS` / `FAIL` / `SKIP`
- `message`: human-readable summary
- `duration_s`: wall time
- `details`: optional dict (e.g. GPU names, tokens/sec, memory used)

**Skip-if-unavailable is a first-class behavior, not just for LCM.** If a
check's required package or checkpoint isn't available, it reports `SKIP`
with a `pip install ...` hint rather than crashing the run or being treated
as a failure. This keeps the script useful on partially-set-up machines and
avoids forcing every dependency to be preinstalled just to get a report.

## Project layout

```
model-zoo/
  dgx_check.py          # CLI entrypoint: parses args, runs checks, renders report
  checks/
    __init__.py
    base.py              # CheckResult dataclass, Check registry/decorator
    stack.py             # torch/CUDA import, GPU enumeration, per-GPU tensor alloc, NCCL all-reduce
    llm.py                # small HF LLM generation smoke test
    vision.py             # torchvision ResNet-18 forward pass
    embedding.py           # sentence-transformers encode smoke test
    multigpu.py            # tiny model exercised across all visible GPUs
    lcm.py                 # Meta LCM (fairseq2/SONAR) — SKIP cleanly if unavailable
  requirements.txt
  reports/                # timestamped JSON reports (gitignored)
```

## Checks

### Stack sanity (`checks/stack.py`)

1. `torch_import` — `import torch` succeeds, report version.
2. `cuda_available` — `torch.cuda.is_available()`; FAIL with a clear message
   if not (this is the one check where FAIL, not SKIP, is correct — a DGX
   with no visible CUDA is broken, not merely missing a package).
3. `gpu_enumeration` — enumerate every visible GPU via
   `torch.cuda.device_count()` / `get_device_properties`; record name and
   total memory per device in `details`.
4. `per_gpu_tensor_alloc` — for each GPU, allocate a tensor and run a matmul
   on it; catches per-device driver/memory issues that
   `cuda_available` alone would miss.
5. `nccl_allreduce` — spin up a `torch.distributed` process group
   (`nccl` backend, single-node, `world_size = device_count`) and run a real
   all-reduce across all GPUs. SKIP (not FAIL) if only one GPU is visible.

### Model smoke tests

- `llm.py`: load a small open HF model (GPT-2 or TinyLlama depending on
  what's cached/available), run a short generation on GPU, report
  tokens/sec.
- `vision.py`: load `torchvision.models.resnet18`, run a forward pass on a
  random/sample tensor on GPU, report inference latency.
- `embedding.py`: load a small `sentence-transformers` model
  (e.g. `all-MiniLM-L6-v2`), encode a sample sentence on GPU, report output
  shape and latency.
- `multigpu.py`: exercise more than one GPU cooperating on actual model
  work (as opposed to the raw NCCL primitive in `stack.py`) — either DDP
  over a tiny model or `device_map="auto"` for a model split across GPUs,
  depending on GPU count. SKIP if fewer than 2 GPUs are visible.

### LCM (`checks/lcm.py`)

Attempts `import fairseq2` and checks for a configured LCM checkpoint path
(via `LCM_CHECKPOINT_DIR` env var or `--lcm-checkpoint` flag). SKIPs with an
explanatory message if either is missing — this is expected on most
machines since LCM isn't a standard pip install.

## Model sourcing (online/offline)

- Default: try local cache (`HF_HOME` / configurable `--cache-dir`) first,
  download on cache miss if the network is reachable.
- `--offline`: sets `HF_HUB_OFFLINE=1` (and equivalent for torchvision
  weights); checks that can't find a local checkpoint report `SKIP` rather
  than attempting a network call.
- `--cache-dir PATH`: overrides the default `HF_HOME` cache location.

## CLI

```
python dgx_check.py [--offline] [--cache-dir PATH]
                     [--only stack,llm,vision,embedding,multigpu,lcm]
                     [--lcm-checkpoint PATH]
                     [--json-out reports/<timestamp>.json]
```

- `--only`: comma-separated list of categories to run (default: all).
- Exit code `0` unless at least one check is `FAIL` (SKIP never fails the
  run).

## Output / reporting

- Console: a colored PASS/FAIL/SKIP table, one row per check, with the
  message and duration; a summary line at the end
  (`N passed, N failed, N skipped`).
- JSON: a timestamped file written to `reports/` containing the full
  `CheckResult` list plus a `system` block (Python/torch/CUDA versions, GPU
  list) for later comparison across runs.

## Error handling

- No CUDA visible at all (e.g. running this on a laptop before deploying to
  the actual DGX): `cuda_available` FAILs clearly; GPU-dependent checks that
  can't reasonably run on CPU are SKIPped with a message explaining they
  need CUDA. `llm.py`, `vision.py`, and `embedding.py` are cheap enough to
  fall back to CPU and still run, but their result is annotated as "ran on
  CPU, not testing GPU path" so it isn't mistaken for a real GPU pass.
- Any unexpected exception inside a check is caught at the registry level
  and turned into a `FAIL` with the exception message, so one broken check
  never aborts the rest of the run.

## Dependencies

`requirements.txt` covers `torch`, `torchvision`, `transformers`,
`sentence-transformers`. `fairseq2` (for LCM) is intentionally **not**
included — it's an optional check, installed separately if/when someone
wants LCM coverage.

## Testing plan

- Unit-test the check registry and report rendering (PASS/FAIL/SKIP
  aggregation, exit code logic, JSON shape) without requiring a GPU, by
  having tests register fake checks with fixed results.
- Manually run the full script on a CPU-only dev machine to confirm the
  no-CUDA path degrades as designed (clear FAIL on `cuda_available`, GPU
  checks SKIP or CPU-fallback as specified).
- Final validation happens on an actual DGX: all stack + model checks
  should PASS, LCM should SKIP unless fairseq2/checkpoint are present.
