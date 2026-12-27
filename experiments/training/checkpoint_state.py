"""Save and restore the state needed at a completed epoch boundary."""

from __future__ import annotations

import hashlib
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

import torch


STATE_FILE = "training_state.pt"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def lock_run(run_dir: Path):
    import fcntl

    with (run_dir / ".train.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Training is already active in {run_dir}.") from error
        yield


def archive_incomplete_epoch(run_dir: Path, epoch: int) -> None:
    name = f"epoch-{epoch:03d}"
    checkpoint = run_dir / "checkpoints" / name
    validation = run_dir / "eval" / "validation" / name
    if not (checkpoint.exists() or validation.exists()):
        return
    archive_root = run_dir / "incomplete"
    archive_root.mkdir(exist_ok=True)
    archive = Path(mkdtemp(prefix=f"{name}-", dir=archive_root))
    for source, target in ((checkpoint, "checkpoint"), (validation, "validation")):
        if source.exists():
            source.rename(archive / target)


def save_training_state(
    checkpoint: Path,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loader_generator: torch.Generator,
    device: torch.device,
) -> None:
    state = {
        "epoch": epoch,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loader_rng": loader_generator.get_state(),
    }
    pending = checkpoint / f"{STATE_FILE}.tmp"
    torch.save(state, pending)
    pending.replace(checkpoint / STATE_FILE)


def restore_training_state(
    state_path: Path,
    epoch: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loader_generator: torch.Generator,
    device: torch.device,
) -> None:
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if state["epoch"] != epoch:
        raise ValueError(f"Checkpoint state does not match epoch {epoch}: {state_path}")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    loader_generator.set_state(state["loader_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
