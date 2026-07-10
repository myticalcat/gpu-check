import os
import platform

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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

    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)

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
