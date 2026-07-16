"""Distributed bootstrap for Aurora (Intel XPU + oneCCL).

Adapted from the mini-embed-filip project's `dist.py` — same proven topology
detection and tile-pinning, trimmed to what DPO training needs (no grouped
contrastive all-gather). Turns an `mpiexec`-launched process into a
torch.distributed rank pinned to one GPU *tile*. Aurora exposes 6 Max-1550 GPUs
x 2 tiles = 12 tiles/node; we run one rank per tile.

Degrades gracefully: with no launcher env (laptop smoke test), `init_distributed`
returns a single-rank world on the best local device and never touches the
process group.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

# Intel extension registers the `xpu` backend + the oneCCL PG backend. Optional
# so the module still imports on CPU/CUDA/Mac.
try:  # noqa: SIM105
    import intel_extension_for_pytorch as ipex  # noqa: F401
except Exception:
    ipex = None
try:  # registers the "ccl" backend for torch.distributed
    import oneccl_bindings_for_pytorch  # noqa: F401
except Exception:
    pass


def _resolve_xpu_backend() -> str:
    """Prefer native `xccl` (torch>=2.6 on Aurora frameworks), fall back to `ccl`.
    Override with RDMS_DIST_BACKEND if the autopick is wrong on a given build."""
    override = os.environ.get("RDMS_DIST_BACKEND")
    if override:
        return override
    try:
        if getattr(torch.distributed, "is_xccl_available", lambda: False)():
            return "xccl"
    except Exception:
        pass
    try:
        import oneccl_bindings_for_pytorch  # noqa: F401
        return "ccl"
    except Exception:
        return "xccl"


def _first_env(*names: str, default: int = 0) -> int:
    for n in names:
        v = os.environ.get(n)
        if v is not None and v != "":
            return int(v)
    return default


@dataclass
class DistEnv:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    backend: str

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def _detect_topology() -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank). Ask MPI directly first — ground
    truth under `mpiexec`, immune to launcher env-var naming differences."""
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        world = comm.Get_size()
        if world > 1:
            rank = comm.Get_rank()
            local = comm.Split_type(MPI.COMM_TYPE_SHARED).Get_rank()
            return rank, world, local
    except Exception:
        pass
    world = _first_env("PALS_NRANKS", "PMI_SIZE", "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", default=1)
    rank = _first_env("PALS_RANKID", "PMI_RANK", "RANK", "OMPI_COMM_WORLD_RANK", default=0)
    local = _first_env(
        "PALS_LOCAL_RANKID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK",
        "LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", default=0,
    )
    return rank, world, local


def _pick_local_device(local_rank: int, device_name: str) -> torch.device:
    if device_name not in ("auto", "xpu") and not device_name.startswith("xpu"):
        return torch.device(device_name)          # honour explicit cpu/cuda/mps
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        idx = local_rank % max(torch.xpu.device_count(), 1)
        torch.xpu.set_device(idx)
        return torch.device(f"xpu:{idx}")
    if torch.cuda.is_available():
        idx = local_rank % max(torch.cuda.device_count(), 1)
        torch.cuda.set_device(idx)
        return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


def _warn_if_device_selector_doubled(device, rank: int) -> None:
    """Catch the Aurora OpenCL+Level-Zero double-enumeration footgun early: the
    default ONEAPI_DEVICE_SELECTOR enumerates every tile twice, so ranks can
    mis-pin across backends and the GPU aborts with a 'NotPresent' page fault.
    Fix is ONEAPI_DEVICE_SELECTOR=level_zero:gpu in the launch script."""
    if device.type != "xpu" or rank != 0:
        return
    sel = os.environ.get("ONEAPI_DEVICE_SELECTOR", "")
    if "opencl" in sel.lower():
        print(f"[dist] WARNING: ONEAPI_DEVICE_SELECTOR={sel!r} enumerates "
              f"OpenCL+Level-Zero, doubling the device list "
              f"(device_count={torch.xpu.device_count()}). Set "
              f"ONEAPI_DEVICE_SELECTOR=level_zero:gpu.", flush=True)


def init_distributed(device_name: str = "auto") -> DistEnv:
    """Initialise the process group (if launched under MPI) and pin the tile."""
    rank, world, local = _detect_topology()
    device = _pick_local_device(local, device_name)
    _warn_if_device_selector_doubled(device, rank)

    if world <= 1:
        return DistEnv(0, 1, 0, device, "none")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(local)

    if device.type == "xpu":
        backend = _resolve_xpu_backend()
    elif device.type == "cuda":
        backend = "nccl"
    else:
        backend = "gloo"
    if not torch.distributed.is_initialized():
        try:
            torch.distributed.init_process_group(
                backend=backend, init_method="env://", world_size=world, rank=rank,
                device_id=device if device.type in ("xpu", "cuda") else None,
            )
        except TypeError:
            torch.distributed.init_process_group(
                backend=backend, init_method="env://", world_size=world, rank=rank,
            )
    if rank == 0:
        print(f"[dist] process group up: backend={backend} world={world} "
              f"rank0 device={device}", flush=True)
    return DistEnv(rank, world, local, device, backend)


def barrier() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        return
    try:
        from mpi4py import MPI
        if MPI.Is_initialized() and MPI.COMM_WORLD.Get_size() > 1:
            MPI.COMM_WORLD.Barrier()
    except Exception:
        pass


def cleanup() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def broadcast_parameters(params, src: int = 0) -> None:
    """Make every rank start from rank `src`'s trainable weights."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    for p in params:
        torch.distributed.broadcast(p.data, src=src)


def average_gradients(params) -> None:
    """Average grads across the world after backward, coalesced into one
    all-reduce. Trainable set (LoRA params, or all params in full-FT) is
    identical across ranks each step, so iterating in order is collective-safe."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    world = torch.distributed.get_world_size()
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch._utils._flatten_dense_tensors(grads)
    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
    flat /= world
    for g, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


def all_gather_object(obj) -> list:
    """Gather a picklable object from every rank -> list of length world_size."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return [obj]
    out = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(out, obj)
    return out


def min_across_ranks(x: int, device=None) -> int:
    """Return the minimum of an int across all ranks (keeps per-rank step counts
    equal so `average_gradients` is called the same number of times everywhere).

    The tensor must sit on the backend's device: xccl/nccl have no CPU collective
    ('No backend type associated with device type cpu'), so place it on the XPU/
    CUDA device (passed in, or inferred from the current device)."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return x
    if device is None:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device(f"xpu:{torch.xpu.current_device()}")
        elif torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
    t = torch.tensor([x], device=device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
    return int(t.item())
