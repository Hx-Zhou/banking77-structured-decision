#!/usr/bin/env bash
set -euo pipefail

module=experiments.exploration.option_order
stamp=$(date -u +%Y%m%d-%H%M%S)
inference=(--method both --device cuda --dtype auto)
listwise=outputs/training/listwise/20261227-174654_s42
sft=outputs/training/sft/20261227-164924_s42

test -f models/Qwen3-0.6B/model.safetensors
test -f "$listwise/checkpoints/epoch-003/adapter_model.safetensors"
test -f "$sft/checkpoints/epoch-002/adapter_model.safetensors"
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'

case "${1:-}" in
  smoke)
    python -m unittest "$module.test_option_order" -v
    python -m "$module.evaluate_order" "${inference[@]}" \
      --data data/processed/validation.parquet --limit 4 --permutation-count 2 \
      --output-dir "outputs/cuda-smoke/option-order-inference-$stamp"
    python -m "$module.train_shuffled" --device cuda --epochs 1 \
      --batch-size 1 --gradient-accumulation 4 --train-limit 18 --validation-limit 4 \
      --output-root "outputs/cuda-smoke/option-order-training-$stamp"
    ;;
  full)
    base="outputs/exploration/option_order/inference/${stamp}_base_s42"
    training="outputs/exploration/option_order/listwise_shuffled/$stamp"
    python -m "$module.evaluate_order" "${inference[@]}" \
      --permutation-seed 42 --output-dir "$base"
    python -m "$module.train_shuffled" --device cuda --dtype auto --epochs 4 \
      --batch-size 4 --gradient-accumulation 8 --seed 42 --output-root "$training"
    runs=("$training"/*/run.json)
    for run in "$sft" "$listwise" "$(dirname "${runs[0]}")"; do
      python -m "$module.evaluate_order" "${inference[@]}" --run-dir "$run" \
        --permutations "$base/analysis/permutations.json"
    done
    ;;
  *)
    echo "Usage: bash $0 {smoke|full}" >&2
    exit 2
    ;;
esac
