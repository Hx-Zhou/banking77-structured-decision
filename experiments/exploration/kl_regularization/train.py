"""Train Qwen3 LoRA adapters with answer-only SFT or tree-factorized Listwise loss."""

from __future__ import annotations

import argparse
import json
import math
import random
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Protocol

import torch
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from src.banking77 import load_examples, load_label_names
from src.run_baselines import DEFAULT_MODEL, ROOT, load_model
from src.structured_decision import candidate_token_sequences

from experiments.training.checkpoint_state import (
    STATE_FILE,
    archive_incomplete_epoch,
    file_sha256,
    lock_run,
    restore_training_state,
    save_training_state,
)
from experiments.training.data import TrainingBatch, collate_examples, encode_examples
from experiments.training.evaluate_checkpoint import EvaluationSettings, base_weights_sha256, evaluate_model
from experiments.training.objectives import ListwiseObjective, SFTObjective


LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DATA_DIR = ROOT / "data" / "processed"


class Objective(Protocol):
    def normalizer(self, batch: TrainingBatch) -> int: ...

    def __call__(
        self, model: torch.nn.Module, batch: TrainingBatch, device: torch.device
    ) -> torch.Tensor: ...


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    objective: Objective,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    gradient_accumulation: int,
    max_grad_norm: float,
    report: Callable[[dict], None],
    progress_desc: str = "Training",
) -> dict:
    """Update adapters once per accumulation group, including the final partial group."""
    if gradient_accumulation < 1:
        raise ValueError("Gradient accumulation must be positive.")
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    batches = iter(loader)
    updates, skipped, sample_count, total_units = 0, 0, 0, 0
    loss_total = torch.zeros((), device=device)
    total_updates = math.ceil(len(loader) / gradient_accumulation)
    with tqdm(total=total_updates, desc=progress_desc, unit="update", dynamic_ncols=True) as progress:
        while group := list(islice(batches, gradient_accumulation)):
            units = sum(objective.normalizer(batch) for batch in group)
            optimizer.zero_grad(set_to_none=True)
            for batch in group:
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16),
                ):
                    loss = objective(model, batch, device)
                scaler.scale(loss / units).backward()
                loss_total += loss.detach()
                sample_count += batch.label_ids.numel()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                trainable, max_grad_norm, error_if_nonfinite=not scaler.is_enabled()
            )
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < old_scale)
            updates += 1
            total_units += units
            progress.update(1)
            progress.set_postfix(
                loss=f"{loss_total.item() / total_units:.4f}",
                samples=sample_count,
                skipped=skipped,
            )
            if updates % 25 == 0:
                report({"updates_in_epoch": updates, "samples_in_epoch": sample_count})

    optimizer.zero_grad(set_to_none=True)
    if not updates or skipped == updates:
        raise RuntimeError("The epoch completed without any successful optimizer updates.")
    return {
        "loss": loss_total.item() / total_units,
        "samples": sample_count,
        "update_attempts": updates,
        "optimizer_updates": updates - skipped,
        "skipped_updates": skipped,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--resume-from", type=Path, help="Resume the latest completed epoch of a run.")
    parser.add_argument("--epochs", type=int, help="Total epochs, including any completed epochs.")
    parser.add_argument("--method", choices=["listwise_kl"])
    parser.add_argument("--kl-weight", type=float)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--max-sequence-length", type=int)
    parser.add_argument("--lora-rank", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--train-limit", type=int, help="Use the first N samples for a smoke test.")
    parser.add_argument("--validation-limit", type=int, help="Evaluate only the first N validation rows.")
    options = vars(parser.parse_args())
    if "resume_from" in options:
        if options.keys() - {"resume_from", "epochs"}:
            parser.error("--resume-from accepts only --epochs as an override.")
        if options.get("epochs", 1) < 1:
            parser.error("--epochs must be positive.")
        return argparse.Namespace(epochs=options.get("epochs"), resume_from=options["resume_from"])

    if not {"method", "epochs"} <= options.keys():
        parser.error("New runs require --method and --epochs.")
    defaults = {
        "resume_from": None,
        "kl_weight": 0.1,
        "train_limit": None,
        "validation_limit": None,
        "model": DEFAULT_MODEL,
        "train_data": DATA_DIR / "train.parquet",
        "validation_data": DATA_DIR / "validation.parquet",
        "output_root": ROOT / "outputs" / "exploration" / "kl_regularization",
        "batch_size": 1,
        "gradient_accumulation": 32,
        "learning_rate": 2e-4,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "max_sequence_length": 1024,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "seed": 42,
        "device": "auto",
        "dtype": "auto",
    }
    args = argparse.Namespace(**(defaults | options))
    positive = (
        args.epochs, args.batch_size, args.gradient_accumulation, args.max_sequence_length,
        args.lora_rank, args.lora_alpha, args.learning_rate, args.max_grad_norm,
        *(limit for limit in (args.train_limit, args.validation_limit) if limit is not None),
    )
    if any(value <= 0 for value in positive):
        parser.error("Epochs, sizes, limits, LoRA dimensions, learning rate and grad norm must be positive.")
    if args.seed < 0 or args.weight_decay < 0 or not 0 <= args.lora_dropout < 1:
        parser.error("Invalid seed, weight decay or LoRA dropout.")
    return args


def _write_run(path: Path, metadata: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def main() -> None:
    args = _parse_args()
    if args.resume_from is not None:
        run_dir = args.resume_from.resolve()
        if not (run_dir / "run.json").is_file():
            raise SystemExit(f"No run.json found in {run_dir}.")
        with lock_run(run_dir):
            run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            _resume_training(run_dir, run, args.epochs)
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_root / args.method / f"{stamp}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with lock_run(run_dir):
        _train(args, run_dir)


def _resume_training(run_dir: Path, run: dict, total_epochs: int | None) -> None:
    if "data_sha256" not in run:
        raise SystemExit("This run predates resumable checkpoints. Its adapters can still be evaluated.")

    saved = run["training"]
    total_epochs = saved["epochs"] if total_epochs is None else total_epochs
    completed = len(run["epochs"])
    if total_epochs <= completed:
        raise SystemExit(
            f"Run already completed {completed} epochs. Specify a larger total with --epochs."
        )
    args = argparse.Namespace(**{**saved, "epochs": total_epochs})
    for key in ("model", "train_data", "validation_data", "output_root"):
        setattr(args, key, Path(getattr(args, key)))
    # Resolve auto settings to the device type and precision used by the original run.
    args.device = run["evaluation"]["device"]
    args.dtype = run["evaluation"]["dtype"]
    if completed and not (run_dir / run["epochs"][-1]["checkpoint"] / STATE_FILE).is_file():
        raise SystemExit("The latest completed epoch is missing training_state.pt.")
    _train(args, run_dir, run)


def _train(args: argparse.Namespace, run_dir: Path, run: dict | None = None) -> None:
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ImportError as error:
        raise SystemExit("Install the dependencies in experiments/training/requirements.txt.") from error

    completed = len(run["epochs"]) if run is not None else 0
    latest = run_dir / run["epochs"][-1]["checkpoint"] if completed else None
    base_digest = base_weights_sha256(args.model)
    data_digests = {
        "train": file_sha256(args.train_data),
        "validation": file_sha256(args.validation_data),
    }
    if run is not None and (
        base_digest != run["base_weights_sha256"] or data_digests != run["data_sha256"]
    ):
        raise SystemExit("The base weights or data files differ from the original run.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    base, tokenizer, device = load_model(args.model, args.dtype, args.device)
    if args.max_sequence_length > base.config.max_position_embeddings:
        raise SystemExit("--max-sequence-length exceeds the model context length.")
    dtype = base.dtype
    if latest is None:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=list(LORA_TARGET_MODULES),
            bias="none",
        )
        model = get_peft_model(base, lora)
    else:
        model = PeftModel.from_pretrained(base, latest, is_trainable=True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and dtype == torch.float16)

    labels = load_label_names(args.train_data)
    if len(labels) != 77 or labels != load_label_names(args.validation_data):
        raise SystemExit("Expected identical BANKING77 label mappings on train and validation.")
    train_texts, train_labels = load_examples(args.train_data)
    val_texts, val_labels = load_examples(args.validation_data)
    val_texts, val_labels = val_texts[:args.validation_limit], val_labels[:args.validation_limit]
    candidates = candidate_token_sequences(tokenizer, labels)
    examples = encode_examples(
        tokenizer, train_texts[:args.train_limit], labels, train_labels[:args.train_limit],
        candidates, args.max_sequence_length,
    )
    if not examples or not val_texts:
        raise SystemExit("Training and validation data must each contain at least one row.")
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_generator,
        collate_fn=partial(collate_examples, pad_token_id=tokenizer.pad_token_id),
    )
    from .objective import KL
    objective = KL(candidates, device, args.kl_weight)
    settings = EvaluationSettings(device=device.type, dtype=str(dtype).removeprefix("torch."))

    print(f"Run directory: {run_dir}", flush=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    command = shlex.join([sys.executable, "-m", "experiments.exploration.kl_regularization.train", *sys.argv[1:]])
    if run is None:
        run = {
            "method": args.method,
            "code_commit": commit.stdout.strip() or None,
            "command": command,
            "base_model": str(args.model.resolve()),
            "base_weights_sha256": base_digest,
            "data_sha256": data_digests,
            "training": {
                key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items()
                if key != "resume_from"
            },
            "lora": {
                "r": args.lora_rank, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                "target_modules": list(LORA_TARGET_MODULES),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable),
            },
            "train_samples_per_epoch": len(examples),
            "validation_samples": len(val_texts),
            "effective_batch_size": args.batch_size * args.gradient_accumulation,
            "evaluation": asdict(settings),
            "best_checkpoint": None,
            "epochs": [],
        }
    else:
        if latest is not None:
            restore_training_state(
                latest / STATE_FILE, completed, optimizer, scaler, loader_generator, device
            )
        archive_incomplete_epoch(run_dir, completed + 1)
        run["training"]["epochs"] = args.epochs
        run.setdefault("resumes", []).append({
            "after_epoch": completed, "total_epochs": args.epochs, "command": command,
            "code_commit": commit.stdout.strip() or None,
        })
        print(f"Resuming at epoch {completed + 1} of {args.epochs}.", flush=True)
    run_path = run_dir / "run.json"
    _write_run(run_path, run)
    best_accuracy = max((row["validation"]["accuracy"] for row in run["epochs"]), default=-1.0)
    for epoch in range(completed + 1, args.epochs + 1):
        with (run_dir / "train.log").open("a", encoding="utf-8") as log:
            def report(record: dict) -> None:
                line = json.dumps({"epoch": epoch, **record}, ensure_ascii=False)
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            stats = train_one_epoch(
                model, loader, objective, optimizer, scaler, device=device, amp_dtype=dtype,
                gradient_accumulation=args.gradient_accumulation, max_grad_norm=args.max_grad_norm,
                report=report, progress_desc=f"Epoch {epoch}/{args.epochs}",
            )
            stats["train_seconds"] = time.perf_counter() - start
            if device.type == "cuda":
                stats["train_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            report(stats)

            model.eval()
            checkpoint = Path("checkpoints") / f"epoch-{epoch:03d}"
            model.save_pretrained(run_dir / checkpoint, safe_serialization=True)
            val_dir = run_dir / "eval" / "validation" / f"epoch-{epoch:03d}"
            validation = evaluate_model(
                model, tokenizer, device, val_texts, labels, val_labels,
                settings=settings, method="structured", output_dir=val_dir,
            )["structured_probability"].metrics
            save_training_state(
                run_dir / checkpoint, epoch, optimizer, scaler, loader_generator, device
            )
            accuracy = validation["accuracy"]
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                run["best_checkpoint"] = checkpoint.as_posix()
            run["epochs"].append({
                "epoch": epoch, "checkpoint": checkpoint.as_posix(),
                **stats, "validation": validation,
            })
            _write_run(run_path, run)
            report({"validation": validation, "best_checkpoint": run["best_checkpoint"]})


if __name__ == "__main__":
    main()
