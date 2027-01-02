"""Train the Listwise ablation with independently shuffled options for every sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shlex
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from experiments.training.checkpoint_state import (
    STATE_FILE,
    archive_incomplete_epoch,
    file_sha256,
    lock_run,
    restore_training_state,
    save_training_state,
)
from experiments.training.data import TrainingExample, collate_examples
from experiments.training.evaluate_checkpoint import (
    EvaluationSettings,
    base_weights_sha256,
    evaluate_model,
)
from experiments.training.objectives import ListwiseObjective
from experiments.training.train import LORA_TARGET_MODULES, train_one_epoch
from src.banking77 import encode_prompt, load_examples, load_label_names
from src.run_baselines import DEFAULT_MODEL, ROOT, load_model
from src.structured_decision import candidate_token_sequences

from .perturbations import implementation_sha256, sample_option_order


DATA_DIR = ROOT / "data" / "processed"
DEFAULT_OUTPUT_ROOT = (
    ROOT / "outputs" / "exploration" / "option_order" / "listwise_shuffled"
)


def build_shuffled_examples(
    tokenizer: Any,
    texts: list[str],
    labels: list[str],
    gold_labels: list[int],
    candidates: list[list[int]],
    *,
    max_sequence_length: int,
    seed: int,
    epoch: int,
) -> tuple[list[TrainingExample], str]:
    """Build one epoch of prompts with per-sample permutations and synchronized answers."""
    if not (len(texts) == len(gold_labels)):
        raise ValueError("Text and gold-label counts must match.")
    option_count = len(labels)
    examples: list[TrainingExample] = []
    orders_digest = hashlib.sha256()
    for row, (text, official_label) in enumerate(zip(texts, gold_labels, strict=True)):
        if not 0 <= official_label < option_count:
            raise ValueError(
                f"Invalid official label ID {official_label} at row {row}."
            )
        order = sample_option_order(option_count, seed=seed, epoch=epoch, row=row)
        inverse = [-1] * option_count
        for position, label_id in enumerate(order):
            inverse[label_id] = position
        position = inverse[official_label]
        ordered_labels = [labels[label_id] for label_id in order]
        prompt_ids = encode_prompt(tokenizer, text, ordered_labels)
        answer_ids = candidates[position]
        length = len(prompt_ids) + len(answer_ids)
        if length > max_sequence_length:
            raise ValueError(
                f"Row {row} needs {length} tokens. Increase --max-sequence-length "
                f"from {max_sequence_length} to keep the prompt and answer intact."
            )
        orders_digest.update(bytes(order))
        examples.append(TrainingExample(prompt_ids, answer_ids, position))
    return examples, orders_digest.hexdigest()


def _write_run(path: Path, metadata: dict[str, Any]) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Resume the latest completed epoch of an existing shuffled-Listwise run.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Target total epochs. New runs default to 4; on resume, defaults to the recorded target.",
    )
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
    parser.add_argument(
        "--train-limit", type=int, help="Use the first N rows for a smoke test."
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        help="Evaluate only the first N validation rows.",
    )
    options = vars(parser.parse_args())
    if "resume_from" in options:
        if options.keys() - {"resume_from", "epochs"}:
            parser.error("--resume-from accepts only --epochs as an override.")
        if options.get("epochs", 1) < 1:
            parser.error("--epochs must be positive.")
        return argparse.Namespace(
            epochs=options.get("epochs"), resume_from=options["resume_from"]
        )

    defaults = {
        "resume_from": None,
        # These match the handed-off Listwise run and the shared 4-epoch budget.
        "model": DEFAULT_MODEL,
        "train_data": DATA_DIR / "train.parquet",
        "validation_data": DATA_DIR / "validation.parquet",
        "output_root": DEFAULT_OUTPUT_ROOT,
        "epochs": 4,
        "batch_size": 4,
        "gradient_accumulation": 8,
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
        "train_limit": None,
        "validation_limit": None,
    }
    args = argparse.Namespace(**(defaults | options))
    positive = (
        args.epochs,
        args.batch_size,
        args.gradient_accumulation,
        args.max_sequence_length,
        args.lora_rank,
        args.lora_alpha,
        args.learning_rate,
        args.max_grad_norm,
        *(
            limit
            for limit in (args.train_limit, args.validation_limit)
            if limit is not None
        ),
    )
    if any(value <= 0 for value in positive):
        parser.error(
            "Epochs, sizes, limits, LoRA dimensions, learning rate and grad norm must be positive."
        )
    if args.seed < 0 or args.weight_decay < 0 or not 0 <= args.lora_dropout < 1:
        parser.error("Invalid seed, weight decay or LoRA dropout.")
    return args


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
    run_dir = args.output_root / f"{stamp}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with lock_run(run_dir):
        _train(args, run_dir)


def _resume_training(
    run_dir: Path, run: dict[str, Any], total_epochs: int | None
) -> None:
    if "data_sha256" not in run:
        raise SystemExit("This run cannot be resumed because it lacks data_sha256.")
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
    args.device = run["evaluation"]["device"]
    args.dtype = run["evaluation"]["dtype"]
    if (
        completed
        and not (run_dir / run["epochs"][-1]["checkpoint"] / STATE_FILE).is_file()
    ):
        raise SystemExit("The latest completed epoch is missing training_state.pt.")
    _train(args, run_dir, run)


def _train(
    args: argparse.Namespace,
    run_dir: Path,
    run: dict[str, Any] | None = None,
) -> None:
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ImportError as error:
        raise SystemExit(
            "Install the dependencies in experiments/training/requirements.txt."
        ) from error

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
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and dtype == torch.float16,
    )

    labels = load_label_names(args.train_data)
    if len(labels) != 77 or labels != load_label_names(args.validation_data):
        raise SystemExit(
            "Expected identical BANKING77 label mappings on train and validation."
        )
    train_texts, train_labels = load_examples(args.train_data)
    val_texts, val_labels = load_examples(args.validation_data)
    train_texts = train_texts[: args.train_limit]
    train_labels = train_labels[: args.train_limit]
    val_texts = val_texts[: args.validation_limit]
    val_labels = val_labels[: args.validation_limit]
    if not train_texts or not val_texts:
        raise SystemExit(
            "Training and validation data must each contain at least one row."
        )
    candidates = candidate_token_sequences(tokenizer, labels)
    objective = ListwiseObjective(candidates, device)
    loader_generator = torch.Generator().manual_seed(args.seed)
    settings = EvaluationSettings(
        device=device.type, dtype=str(dtype).removeprefix("torch.")
    )

    print(f"Run directory: {run_dir}", flush=True)
    command = shlex.join(
        [
            sys.executable,
            "-m",
            "experiments.exploration.option_order.train_shuffled",
            *sys.argv[1:],
        ]
    )
    if run is None:
        run = {
            "experiment": "option_order_training",
            "method": "listwise_shuffled",
            "code_commit": _git_commit(),
            "implementation_sha256": implementation_sha256(),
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
                "r": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": list(LORA_TARGET_MODULES),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in trainable
                ),
            },
            "option_reordering": {
                "enabled": True,
                "scope": "per_sample_per_epoch",
                "seed": args.seed,
                "derivation": "BLAKE2b-64('training:<seed>:<epoch>:<row>')",
                "option_count": len(labels),
                "answer_synchronized": True,
            },
            "train_samples_per_epoch": len(train_texts),
            "validation_samples": len(val_texts),
            "effective_batch_size": args.batch_size * args.gradient_accumulation,
            "evaluation": asdict(settings),
            "best_checkpoint": None,
            "epochs": [],
        }
    else:
        if latest is not None:
            restore_training_state(
                latest / STATE_FILE,
                completed,
                optimizer,
                scaler,
                loader_generator,
                device,
            )
        archive_incomplete_epoch(run_dir, completed + 1)
        run["training"]["epochs"] = args.epochs
        run.setdefault("resumes", []).append(
            {
                "after_epoch": completed,
                "total_epochs": args.epochs,
                "command": command,
                "code_commit": _git_commit(),
            }
        )
        print(f"Resuming at epoch {completed + 1} of {args.epochs}.", flush=True)

    run_path = run_dir / "run.json"
    _write_run(run_path, run)
    best_accuracy = max(
        (row["validation"]["accuracy"] for row in run["epochs"]), default=-1.0
    )
    for epoch in range(completed + 1, args.epochs + 1):
        examples, order_digest = build_shuffled_examples(
            tokenizer,
            train_texts,
            labels,
            train_labels,
            candidates,
            max_sequence_length=args.max_sequence_length,
            seed=args.seed,
            epoch=epoch,
        )
        loader = DataLoader(
            examples,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            generator=loader_generator,
            collate_fn=partial(collate_examples, pad_token_id=tokenizer.pad_token_id),
        )
        with (run_dir / "train.log").open("a", encoding="utf-8") as log:

            def report(record: dict[str, Any]) -> None:
                line = json.dumps({"epoch": epoch, **record}, ensure_ascii=False)
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            stats = train_one_epoch(
                model,
                loader,
                objective,
                optimizer,
                scaler,
                device=device,
                amp_dtype=dtype,
                gradient_accumulation=args.gradient_accumulation,
                max_grad_norm=args.max_grad_norm,
                report=report,
                progress_desc=f"Shuffled epoch {epoch}/{args.epochs}",
            )
            stats["train_seconds"] = time.perf_counter() - start
            stats["option_orders_sha256"] = order_digest
            if device.type == "cuda":
                stats["train_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                    device
                )
            report(stats)

            model.eval()
            checkpoint = Path("checkpoints") / f"epoch-{epoch:03d}"
            model.save_pretrained(run_dir / checkpoint, safe_serialization=True)
            validation_dir = run_dir / "eval" / "validation" / f"epoch-{epoch:03d}"
            validation = evaluate_model(
                model,
                tokenizer,
                device,
                val_texts,
                labels,
                val_labels,
                settings=settings,
                method="structured",
                output_dir=validation_dir,
            )["structured_probability"].metrics
            save_training_state(
                run_dir / checkpoint,
                epoch,
                optimizer,
                scaler,
                loader_generator,
                device,
            )
            if validation["accuracy"] > best_accuracy:
                best_accuracy = validation["accuracy"]
                run["best_checkpoint"] = checkpoint.as_posix()
            run["epochs"].append(
                {
                    "epoch": epoch,
                    "checkpoint": checkpoint.as_posix(),
                    **stats,
                    "validation": validation,
                }
            )
            _write_run(run_path, run)
            report(
                {
                    "validation": validation,
                    "best_checkpoint": run["best_checkpoint"],
                }
            )


if __name__ == "__main__":
    main()
