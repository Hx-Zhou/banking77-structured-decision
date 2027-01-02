#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
trap 'echo "STOPPED at line $LINENO. Check preceding error."' ERR
export PYTHONUNBUFFERED=1
nvidia-smi
df -h . /tmp /home/ma-user
V=/home/ma-user/venvs/banking77
test -x "$V/bin/python" || python -m venv "$V"
source "$V/bin/activate"
echo 'INSTALLING'
python -m pip install --no-cache-dir 'torch==2.5.1+cu121' --index-url https://download.pytorch.org/whl/cu121 ||
python -m pip install --no-cache-dir 'torch==2.5.1+cu121' --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121
python -m pip install --no-cache-dir -r requirements.txt -r experiments/training/requirements.txt 'torch==2.5.1+cu121' 'numpy<2' --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/
python -m pip check
python -c 'import torch,peft; print(torch.__version__,torch.ones(1,device="cuda"))'
echo 'DOWNLOADING QWEN'
export HF_HUB_DISABLE_XET=1
if ! test -s models/Qwen3-0.6B/model.safetensors; then
 hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
fi
out=outputs/exploration/kl_regularization
mod=experiments.exploration.kl_regularization.train
if [[ -n "${RESUME:-}" ]]; then
 python -m "$mod" --resume-from "$RESUME" --epochs 4
else
 stamp=$(date +%Y%m%d-%H%M%S)
 echo 'BASELINE SMOKE'
 python src/run_baselines.py --method both --device cuda --dtype auto --data data/processed/validation.parquet --limit 1 --output-dir "$out/smoke/$stamp/base"
 flags=(--method listwise_kl --device cuda --batch-size 4 --gradient-accumulation 8 --seed 42 --kl-weight "${KL_WEIGHT:-0.1}")
 echo 'KL SMOKE'
 python -m "$mod" "${flags[@]}" --epochs 1 --gradient-accumulation 1 --train-limit 128 --validation-limit 4 --output-root "$out/smoke/$stamp"
 echo 'FORMAL TRAINING'
 python -m "$mod" "${flags[@]}" --epochs 4
fi
echo 'TRAINING FINISHED'
