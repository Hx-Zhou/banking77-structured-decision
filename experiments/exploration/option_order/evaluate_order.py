"""Evaluate original and fixed perturbed option orders on one BANKING77 model."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from experiments.training.checkpoint_state import file_sha256
from experiments.training.evaluate_checkpoint import (
    EvaluationResult,
    EvaluationSettings,
    base_weights_sha256,
    evaluate_model,
    load_evaluation_model,
    resolve_training_run,
)
from src.banking77 import (
    StructuredPrediction,
    TextPrediction,
    load_examples,
    load_label_names,
)
from src.evaluation import (
    evaluate_structured_probability,
    evaluate_text_generation,
    save_result,
)
from src.run_baselines import DEFAULT_DATA, DEFAULT_MODEL, ROOT

from .perturbations import (
    OptionPermutation,
    PermutationSet,
    aggregate_comparisons,
    compare_prediction_sets,
    generate_permutations,
    implementation_sha256,
    labels_in_position_order,
    load_permutations,
    official_labels_to_positions,
    remap_structured_prediction,
    remap_text_prediction,
    save_permutations,
)


DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "exploration" / "option_order" / "inference"
DEFAULT_PERMUTATION_COUNT = 5
DEFAULT_PERMUTATION_SEED = 42


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Training run containing run.json; its selected adapter and model settings are used.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Local base model directory. Defaults to models/Qwen3-0.6B or the training run's model.",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Specific LoRA checkpoint directory. Defaults to the selected checkpoint in --run-dir.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Exact new run directory. Defaults to a timestamped directory under outputs/.",
    )
    parser.add_argument(
        "--permutations",
        type=Path,
        help="Existing analysis/permutations.json reused exactly across models.",
    )
    parser.add_argument(
        "--permutation-count",
        type=int,
        help=f"New permutations to generate when --permutations is omitted "
        f"(default: {DEFAULT_PERMUTATION_COUNT}).",
    )
    parser.add_argument(
        "--permutation-seed",
        type=int,
        default=DEFAULT_PERMUTATION_SEED,
        help=f"Seed for a new permutation set (default: {DEFAULT_PERMUTATION_SEED}).",
    )
    parser.add_argument(
        "--method", choices=["text", "structured", "both"], default="both"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--candidate-batch-size", type=int)
    parser.add_argument(
        "--limit", type=int, help="Evaluate only the first N rows for a smoke test."
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.permutations is not None and args.permutation_count is not None:
        parser.error("--permutations cannot be combined with --permutation-count.")
    if args.permutation_count is not None and args.permutation_count < 1:
        parser.error("--permutation-count must be positive.")
    if args.permutation_seed < 0:
        parser.error("--permutation-seed must be non-negative.")
    return args


def _resolve_target(
    args: argparse.Namespace,
) -> tuple[Path, Path | None, EvaluationSettings]:
    if args.run_dir is not None:
        model_dir, adapter_dir, settings = resolve_training_run(
            args.run_dir, model_dir=args.model, adapter_dir=args.adapter
        )
    else:
        model_dir = args.model or DEFAULT_MODEL
        adapter_dir = args.adapter
        settings = EvaluationSettings()
    overrides = {
        key: getattr(args, key)
        for key in asdict(settings)
        if getattr(args, key) is not None
    }
    return model_dir, adapter_dir, replace(settings, **overrides)


def _load_or_create_permutations(
    args: argparse.Namespace, labels: list[str]
) -> PermutationSet:
    if args.permutations is not None:
        return load_permutations(
            args.permutations, option_count=len(labels), labels=labels
        )
    return generate_permutations(
        len(labels),
        args.permutation_count or DEFAULT_PERMUTATION_COUNT,
        args.permutation_seed,
    )


def _remap_result_to_official(
    result: EvaluationResult,
    strategy: str,
    permutation: OptionPermutation,
    official_labels: list[str],
    gold_labels: list[int],
) -> EvaluationResult:
    order = permutation.position_to_label_id
    if strategy == "text_generation":
        predictions = [
            remap_text_prediction(prediction, order)
            for prediction in result.predictions
            if isinstance(prediction, TextPrediction)
        ]
        metrics = evaluate_text_generation(
            predictions, gold_labels, len(official_labels)
        )
        return EvaluationResult(metrics, predictions)

    predictions = [
        remap_structured_prediction(prediction, order)
        for prediction in result.predictions
        if isinstance(prediction, StructuredPrediction)
    ]
    metrics = evaluate_structured_probability(
        predictions, gold_labels, len(official_labels)
    )
    return EvaluationResult(metrics, predictions)


def _save_condition_result(
    strategy: str,
    result: EvaluationResult,
    labels: list[str],
    gold_labels: list[int],
    output_dir: Path,
) -> None:
    save_result(
        strategy, result.metrics, result.predictions, labels, gold_labels, output_dir
    )


def _comparison_record(
    original: EvaluationResult,
    reordered: EvaluationResult,
    gold_labels: list[int],
    option_count: int,
) -> dict[str, Any]:
    comparison = compare_prediction_sets(
        original.predictions, reordered.predictions, gold_labels, option_count
    )
    return {
        "original_metrics": original.metrics,
        "reordered_metrics": reordered.metrics,
        **comparison,
    }


def main() -> None:
    args = _parse_args()
    labels = load_label_names(args.data)
    if len(labels) != 77:
        raise SystemExit(f"Expected 77 BANKING77 labels, found {len(labels)}.")
    texts, gold_labels = load_examples(args.data)
    if args.limit is not None:
        texts = texts[: args.limit]
        gold_labels = gold_labels[: args.limit]
    if not texts:
        raise SystemExit("Evaluation data is empty.")

    permutation_set = _load_or_create_permutations(args, labels)
    model_dir, adapter_dir, settings = _resolve_target(args)
    if settings.max_new_tokens < 1 or settings.candidate_batch_size < 1:
        raise SystemExit("Token and candidate batch limits must be positive.")

    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = DEFAULT_OUTPUT_ROOT / f"{stamp}_s{permutation_set.seed}"
    if output_dir.exists():
        raise SystemExit(
            f"Evaluation output already exists: {output_dir}. Choose a new directory."
        )

    model, tokenizer, device = load_evaluation_model(model_dir, adapter_dir, settings)
    resolved_dtype = next(model.parameters()).dtype
    output_dir.mkdir(parents=True, exist_ok=False)
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir()
    permutation_path = analysis_dir / "permutations.json"
    if args.permutations is None:
        permutation_digest = save_permutations(
            permutation_path, permutation_set, labels
        )
    else:
        permutation_path.write_bytes(args.permutations.read_bytes())
        permutation_digest = file_sha256(permutation_path)

    run_path = output_dir / "run.json"
    command = shlex.join(
        [
            sys.executable,
            "-m",
            "experiments.exploration.option_order.evaluate_order",
            *sys.argv[1:],
        ]
    )
    run: dict[str, Any] = {
        "experiment": "option_order_inference",
        "status": "running",
        "code_commit": _git_commit(),
        "implementation_sha256": implementation_sha256(),
        "command": command,
        "target": {
            "kind": "adapter" if adapter_dir is not None else "base",
            "base_model": str(model_dir.resolve()),
            "base_weights_sha256": base_weights_sha256(model_dir),
            "adapter": str(adapter_dir.resolve()) if adapter_dir is not None else None,
            "source_run": str(args.run_dir.resolve())
            if args.run_dir is not None
            else None,
        },
        "data": {
            "path": str(args.data.resolve()),
            "sha256": file_sha256(args.data),
            "split": args.data.stem,
            "sample_count": len(texts),
            "limit": args.limit,
        },
        "evaluation": {
            **asdict(settings),
            "resolved_device": str(device),
            "resolved_dtype": str(resolved_dtype),
            "method": args.method,
        },
        "hardware": {
            "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "CPU",
            "cuda_version": torch.version.cuda,
        },
        "permutations": {
            "path": permutation_path.relative_to(output_dir).as_posix(),
            "sha256": permutation_digest,
            "seed": permutation_set.seed,
            "count": len(permutation_set.permutations),
        },
    }
    _write_json(run_path, run)

    split_dir = output_dir / "eval" / args.data.stem
    print(
        f"Evaluating original order on {len(texts)} samples "
        f"({args.method}, {device}, {resolved_dtype}).",
        flush=True,
    )
    original_results = evaluate_model(
        model,
        tokenizer,
        device,
        texts,
        labels,
        gold_labels,
        settings=settings,
        method=args.method,
    )
    original_dir = split_dir / "original"
    for strategy, result in original_results.items():
        _save_condition_result(strategy, result, labels, gold_labels, original_dir)

    comparisons: dict[str, list[dict[str, Any]]] = {
        strategy: [] for strategy in original_results
    }
    permutation_summaries: list[dict[str, Any]] = []
    for permutation in permutation_set.permutations:
        print(
            f"Evaluating {permutation.name} on {len(texts)} samples ({args.method}).",
            flush=True,
        )
        option_labels = labels_in_position_order(
            labels, permutation.position_to_label_id
        )
        positional_gold = official_labels_to_positions(
            gold_labels, permutation.label_id_to_position, len(labels)
        )
        raw_results = evaluate_model(
            model,
            tokenizer,
            device,
            texts,
            option_labels,
            positional_gold,
            settings=settings,
            method=args.method,
        )
        condition_dir = split_dir / "reordered" / permutation.name
        method_summary: dict[str, Any] = {}
        for strategy, raw_result in raw_results.items():
            official_result = _remap_result_to_official(
                raw_result, strategy, permutation, labels, gold_labels
            )
            _save_condition_result(
                strategy, official_result, labels, gold_labels, condition_dir
            )
            comparison = _comparison_record(
                original_results[strategy],
                official_result,
                gold_labels,
                len(labels),
            )
            comparisons[strategy].append(comparison)
            method_summary[strategy] = comparison
        print(
            json.dumps(
                {
                    "permutation": permutation.name,
                    "accuracy_change": {
                        strategy: result["accuracy_change"]
                        for strategy, result in method_summary.items()
                    },
                    "flip_rate": {
                        strategy: result["flip_rate"]
                        for strategy, result in method_summary.items()
                    },
                    "coverage": {
                        strategy: result["coverage"]
                        for strategy, result in method_summary.items()
                    },
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        permutation_summaries.append(
            {"name": permutation.name, "methods": method_summary}
        )

    summary = {
        "definitions": {
            "coverage": "Both original and reordered predictions are valid, divided by all samples.",
            "flip_rate": "Different predictions after official-ID alignment, divided by both-valid samples.",
            "relative_accuracy_change": "(reordered accuracy - original accuracy) / original accuracy.",
        },
        "permutations": permutation_summaries,
        "aggregate": {
            strategy: aggregate_comparisons(rows)
            for strategy, rows in comparisons.items()
        },
    }
    summary_path = analysis_dir / "summary.json"
    _write_json(summary_path, summary)
    run["status"] = "complete"
    _write_json(run_path, run)

    print(
        json.dumps(
            {
                "run_dir": str(output_dir.resolve()),
                "permutations": len(permutation_set.permutations),
                "summary": str(summary_path.resolve()),
                "aggregate": summary["aggregate"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
