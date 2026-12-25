"""Evaluate the two BANKING77 base decision methods with a local Qwen model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

# Support both `python src/run_baselines.py` and `python -m src.run_baselines`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.banking77 import load_examples, load_label_names
from src.evaluation import evaluate_structured_probability, evaluate_text_generation, save_result
from src.structured_decision import run_structured_probability
from src.text_generation import run_text_generation


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "Qwen3-0.6B"
DEFAULT_DATA = ROOT / "data" / "processed" / "test.parquet"
DEFAULT_OUTPUT = ROOT / "outputs" / "baselines"


def load_model(
    model_path: Path, dtype_name: str, device_name: str = "auto"
) -> tuple[Any, Any, torch.device]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            "transformers is required. Install project dependencies with "
            "`pip install -r requirements.txt`."
        ) from error

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requires a visible GPU and a CUDA build of PyTorch.")
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        if dtype_name == "auto":
            dtype_name = "bfloat16" if native_bf16 else "float16"
        if dtype_name == "bfloat16" and not native_bf16:
            raise SystemExit("This GPU lacks native BF16 support. Use --dtype auto or float16.")
    dtype = "auto" if dtype_name == "auto" else getattr(torch, dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    return model, tokenizer, device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["text", "structured", "both"], default="both")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA,
        help="Evaluation Parquet file. Defaults to the official test split.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="Parent directory for per-strategy results.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--candidate-batch-size", type=int, default=8)
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto",
        help="Inference device. `auto` selects CUDA when available.",
    )
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.candidate_batch_size < 1:
        raise SystemExit("--candidate-batch-size must be at least 1.")
    if args.max_new_tokens < 1 or (args.limit is not None and args.limit < 1):
        raise SystemExit("Token and sample limits must be positive.")
    texts, gold_labels = load_examples(args.data)
    labels = load_label_names(args.data)
    if args.limit is not None:
        texts = texts[:args.limit]
        gold_labels = gold_labels[:args.limit]
    if len(labels) != 77:
        raise SystemExit(f"Expected 77 BANKING77 labels, found {len(labels)}.")

    model, tokenizer, device = load_model(args.model, args.dtype, args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Loaded {args.model} on {device} ({hardware}, {model.dtype}). "
          f"Evaluating {len(texts)} samples.", flush=True)

    if args.method in {"text", "both"}:
        text_predictions = run_text_generation(
            model, tokenizer, device, texts, labels, args.max_new_tokens
        )
        metrics = evaluate_text_generation(text_predictions, gold_labels, len(labels))
        save_result("text_generation", metrics, text_predictions, labels, gold_labels, args.output_dir)
        print(json.dumps({"method": "text_generation", **metrics}, ensure_ascii=False), flush=True)

    if args.method in {"structured", "both"}:
        structured_predictions = run_structured_probability(
            model, tokenizer, device, texts, labels, args.candidate_batch_size
        )
        metrics = evaluate_structured_probability(structured_predictions, gold_labels, len(labels))
        save_result(
            "structured_probability", metrics, structured_predictions, labels, gold_labels,
            args.output_dir,
        )
        print(
            json.dumps({"method": "structured_probability", **metrics}, ensure_ascii=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
