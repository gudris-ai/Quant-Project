#!/usr/bin/env bash
# Pack processed panels (train-only inputs) into one archive plus a sha256 file.
# Usage: bash scripts/gpu/pack_panels.sh [out.tar] [dirs...]   default dirs: data/processed data/processed_nonews
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-marketformer-panels.tar}; shift || true
DIRS=("${@:-data/processed data/processed_nonews}")
# shellcheck disable=SC2068
tar cf "$OUT" ${DIRS[@]}
sha256sum "$OUT" > "$OUT.sha256"
ls -lh "$OUT"; cat "$OUT.sha256"
