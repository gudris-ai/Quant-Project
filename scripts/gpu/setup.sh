#!/usr/bin/env bash
# One-time setup on a GPU server: clone, install CUDA PyTorch, download public data, build panels.
# Usage (inside tmux):
#   full build:  SEC_USER_AGENT="Your Name you@email.com" bash setup.sh [--crypto]
#   train only:  bash setup.sh --train-only    (needs ~2 GB disk, little RAM)
#                panels come from DATA_REPO (default: private gudris-ai/Quant-Project-data, cloned with your
#                git credentials) or PANELS=<url or local .tar>
# Env overrides: REPO_URL, BRANCH, DIR, CUDA (PyTorch wheel tag, e.g. cu121 / cu124 / cu118),
#                GITHUB_TOKEN (read token if PANELS is a private GitHub release asset API URL).
set -euo pipefail
REPO_URL=${REPO_URL:-https://github.com/gudris-ai/Quant-Project.git}
BRANCH=${BRANCH:-main}
DIR=${DIR:-$HOME/Quant-Project}
CUDA=${CUDA:-cu121}
MODE=${1:-}
if [ "$MODE" != "--train-only" ]; then
  : "${SEC_USER_AGENT:?set SEC_USER_AGENT=\"Your Name you@email.com\" (SEC requires a contact)}"
  export SEC_USER_AGENT
else
  DATA_REPO=${DATA_REPO:-https://github.com/gudris-ai/Quant-Project-data.git}
fi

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

if [ "$MODE" = "--train-only" ]; then
  if [ -n "${PANELS:-}" ] && [ -f "$PANELS" ]; then
    tar xf "$PANELS" --wildcards "data/*"
  elif [ -n "${PANELS:-}" ]; then
    H=(); [ -n "${GITHUB_TOKEN:-}" ] && H=(-H "Authorization: Bearer $GITHUB_TOKEN" -H "Accept: application/octet-stream")
    curl -fL "${H[@]}" -o panels.tar "$PANELS" && tar xf panels.tar --wildcards "data/*" && rm panels.tar
  else
    D=$(mktemp -d "$DIR/.panels.XXXX")
    git clone --depth 1 "$DATA_REPO" "$D"
    for sha in "$D"/*.tar.sha256; do
      tarf=${sha%.sha256}
      cat "$tarf".part-* > "$tarf"
      (cd "$D" && sha256sum -c "$(basename "$sha")")
      tar xf "$tarf" --wildcards "data/*" && rm "$tarf"
    done
    rm -rf "$D"
  fi
  du -sh data/processed*
  echo "SETUP OK (train-only) $(git rev-parse --short HEAD)"
  exit 0
fi

bash scripts/download_bulk.sh
python -W ignore -m marketformer.cli download-equity --config configs/equity_gpu.yaml
python -W ignore -m marketformer.cli build-equity --config configs/equity_gpu.yaml
if [ "$MODE" = "--crypto" ]; then
  python -W ignore -m marketformer.cli download-crypto --config configs/crypto.yaml
  python -W ignore -m marketformer.cli build-crypto --config configs/crypto.yaml
fi
du -sh data
echo "SETUP OK $(git rev-parse --short HEAD)"
