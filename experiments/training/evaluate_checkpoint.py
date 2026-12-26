"""Load a base model or LoRA checkpoint and run the shared BANKING77 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from src.banking77 import (
    StructuredPrediction,
    TextPrediction,
    encode_prompt,
    load_examples,
    load_label_names,
)
from src.evaluation import evaluate_structured_probability, evaluate_text_generation, save_result
from src.run_baselines import DEFAULT_DATA, DEFAULT_MODEL, load_model
from src.structured_decision import (
    candidate_token_sequences,
    run_structured_probability,
    score_candidates,
)
from src.text_generation import run_text_generation


@dataclass(frozen=True)
class EvaluationSettings:
    device: str = "auto"
    dtype: str = "auto"
    max_new_tokens: int = 32
    candidate_batch_size: int = 8

    def __post_init__(self) -> None:
        if min(self.max_new_tokens, self.candidate_batch_size) < 1:
            raise ValueError("Token and candidate batch limits must be positive.")


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    predictions: list[TextPrediction] | list[StructuredPrediction]


def base_weights_sha256(model_dir: Path) -> str | None:
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        return None
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_training_run(
    run_dir: Path,
    *,
    model_dir: Path | None = None,
    adapter_dir: Path | None = None,
) -> tuple[Path, Path, EvaluationSettings]:
    """Resolve the selected checkpoint, its base model, and recorded evaluation settings."""
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if adapter_dir is None:
        if not run.get("best_checkpoint"):
            raise ValueError("run.json has no selected checkpoint yet.")
        adapter_dir = run_dir / run["best_checkpoint"]

    recorded_model = Path(run.get("base_model", DEFAULT_MODEL))
    model_dir = model_dir or (recorded_model if recorded_model.is_dir() else DEFAULT_MODEL)
    expected_digest = run.get("base_weights_sha256")
    if expected_digest and base_weights_sha256(model_dir) != expected_digest:
        raise ValueError(f"Base weights at {model_dir} do not match the recorded training model.")
    return model_dir, adapter_dir, EvaluationSettings(**run.get("evaluation", {}))


def load_evaluation_model(
    model_dir: Path,
    adapter_dir: Path | None = None,
    settings: EvaluationSettings = EvaluationSettings(),
) -> tuple[Any, Any, torch.device]:
    if adapter_dir is not None:
        if not all((adapter_dir / name).is_file() for name in (
            "adapter_config.json", "adapter_model.safetensors"
        )):
            raise ValueError(f"Expected a LoRA adapter directory at {adapter_dir}.")
        from peft import PeftModel

    model, tokenizer, device = load_model(model_dir, settings.dtype, settings.device)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    model.eval()
    return model, tokenizer, device


def evaluate_model(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    texts: list[str],
    labels: list[str],
    gold_labels: list[int],
    *,
    settings: EvaluationSettings = EvaluationSettings(),
    method: str = "both",
    output_dir: Path | None = None,
) -> dict[str, EvaluationResult]:
    """Evaluate a loaded model and return metrics plus predictions keyed by strategy."""
    if method not in {"text", "structured", "both"}:
        raise ValueError(f"Unknown evaluation method: {method}.")

    model.eval()
    results = {}
    if method in {"text", "both"}:
        text_predictions = run_text_generation(
            model, tokenizer, device, texts, labels, settings.max_new_tokens
        )
        results["text_generation"] = EvaluationResult(
            evaluate_text_generation(text_predictions, gold_labels, len(labels)), text_predictions
        )
    if method in {"structured", "both"}:
        structured_predictions = run_structured_probability(
            model, tokenizer, device, texts, labels, settings.candidate_batch_size
        )
        results["structured_probability"] = EvaluationResult(
            evaluate_structured_probability(structured_predictions, gold_labels, len(labels)),
            structured_predictions,
        )
    if output_dir is not None:
        for strategy, result in results.items():
            save_result(
                strategy, result.metrics, result.predictions, labels, gold_labels, output_dir
            )
    return results


def structured_log_scores(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    texts: list[str],
    labels: list[str],
    *,
    candidate_batch_size: int = 8,
) -> list[list[float]]:
    """Return candidate log scores before global softmax, in the given option order."""
    if candidate_batch_size < 1:
        raise ValueError("Candidate batch size must be positive.")
    model.eval()
    candidates = candidate_token_sequences(tokenizer, labels)
    return [
        score_candidates(
            model, encode_prompt(tokenizer, text, labels), candidates, device, candidate_batch_size
        ).tolist()
        for text in texts
    ]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Training directory containing run.json.")
    parser.add_argument("--model", type=Path, help="Local base model directory.")
    parser.add_argument("--adapter", type=Path, help="LoRA checkpoint directory.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, help="New directory for evaluation artifacts.")
    parser.add_argument("--method", choices=["text", "structured", "both"], default="both")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--candidate-batch-size", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.run_dir is None and args.output_dir is None:
        parser.error("Specify --output-dir for standalone evaluation.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    return args


def main() -> None:
    args = _parse_args()
    model_dir = args.model or DEFAULT_MODEL
    adapter = args.adapter
    settings = EvaluationSettings()
    if args.run_dir is not None:
        try:
            model_dir, adapter, settings = resolve_training_run(
                args.run_dir, model_dir=args.model, adapter_dir=adapter
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
    overrides = {
        key: getattr(args, key)
        for key in asdict(settings)
        if getattr(args, key) is not None
    }
    settings = replace(settings, **overrides)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = args.run_dir / "eval" / args.data.stem
    if output_dir.exists():
        raise SystemExit(f"Evaluation output already exists: {output_dir}. Choose a new directory.")

    labels = load_label_names(args.data)
    if len(labels) != 77:
        raise SystemExit(f"Expected 77 BANKING77 labels, found {len(labels)}.")
    texts, gold_labels = load_examples(args.data)
    model, tokenizer, device = load_evaluation_model(model_dir, adapter, settings)
    output_dir.mkdir(parents=True, exist_ok=False)
    settings_record = {
        **asdict(settings),
        "resolved_device": str(device),
        "resolved_dtype": str(model.dtype),
        "base_model": str(model_dir.resolve()),
        "adapter": str(adapter.resolve()) if adapter else None,
        "data": str(args.data.resolve()),
        "method": args.method,
        "limit": args.limit,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(settings_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    results = evaluate_model(
        model, tokenizer, device, texts[:args.limit], labels, gold_labels[:args.limit],
        settings=settings, method=args.method, output_dir=output_dir,
    )
    for strategy, result in results.items():
        print(json.dumps({"method": strategy, **result.metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
