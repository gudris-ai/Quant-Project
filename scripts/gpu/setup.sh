#!/usr/bin/env bash
# One-time setup on a GPU server: clone, install CUDA PyTorch, download public data, build panels.
# Usage (inside tmux):  SEC_USER_AGENT="Your Name you@email.com" bash setup.sh [--crypto]
# Env overrides: REPO_URL, BRANCH, DIR, CUDA (PyTorch wheel tag, e.g. cu121 / cu124 / cu118).
set -euo pipefail
REPO_URL=${REPO_URL:-https://github.com/gudris-ai/Quant-Project.git}
BRANCH=${BRANCH:-main}
DIR=${DIR:-$HOME/Quant-Project}
CUDA=${CUDA:-cu121}
: "${SEC_USER_AGENT:?set SEC_USER_AGENT=\"Your Name you@email.com\" (SEC requires a contact)}"
export SEC_USER_AGENT

[ -d "$DIR/.git" ] || git clone -b "$BRANCH" "$REPO_URL" "$DIR"
cd "$DIR"
git fetch origin "$BRANCH" && git checkout "$BRANCH" && git pull --ff-only origin "$BRANCH"
mkdir -p logs
exec > >(tee -a logs/setup.log) 2>&1

[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -U pip wheel
pip install -q torch --index-url "https://download.pytorch.org/whl/$CUDA"
pip install -q -e .
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU: try another CUDA=cuXXX matching nvidia-smi"
print("torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
PY

bash scripts/download_bulk.sh
python -W ignore -m marketformer.cli download-equity --config configs/equity_gpu.yaml
python -W ignore -m marketformer.cli build-equity --config configs/equity_gpu.yaml
if [ "${1:-}" = "--crypto" ]; then
  python -W ignore -m marketformer.cli download-crypto --config configs/crypto.yaml
  python -W ignore -m marketformer.cli build-crypto --config configs/crypto.yaml
fi
du -sh data
echo "SETUP OK $(git rev-parse --short HEAD)"
