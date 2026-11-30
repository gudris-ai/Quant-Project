#!/usr/bin/env bash
# One full experiment: walk-forward training, baselines, evaluation report, modality ablation.
# Usage (inside tmux):  bash scripts/gpu/run.sh configs/equity_gpu.yaml [key=value ...]
# Re-running resumes: finished folds are skipped. Prints SUMMARY.txt and writes <name>-results.tgz.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
CFG=$1; shift
NAME=$(python3 -c "import sys; from marketformer.config import load_config; print(load_config(sys.argv[1], sys.argv[2:]).name)" "$CFG" "$@")
RUN=runs/$NAME
mkdir -p "$RUN"
{
  echo "commit $(git rev-parse --short HEAD)  config $CFG $*"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU: running on CPU ($(nproc) cores)"
  for c in train baselines evaluate ablate; do
    echo "== $c $(date)"
    python3 -W ignore -m marketformer.cli "$c" --config "$CFG" "$@"
  done
} 2>&1 | tee -a "$RUN/run.log"
python3 scripts/gpu/summary.py "$RUN" | tee "$RUN/SUMMARY.txt"
tar czf "$NAME-results.tgz" --exclude='*.pt' -C runs "$NAME"
echo "results archive: $(pwd)/$NAME-results.tgz ($(du -h "$NAME-results.tgz" | cut -f1))"
