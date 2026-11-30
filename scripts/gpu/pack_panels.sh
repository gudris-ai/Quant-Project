#!/usr/bin/env bash
# Pack processed panels (train-only inputs) into a tar split into <95 MB chunks plus a sha256 of the whole tar.
# Usage: bash scripts/gpu/pack_panels.sh <out_dir> <name> <dirs...>
#   e.g.  bash scripts/gpu/pack_panels.sh ../Quant-Project-data panels-nonews data/processed_nonews data/processed/crypto
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:?output directory}; NAME=${2:?archive name}; shift 2
DIRS=("${@#./}"); [ ${#DIRS[@]} -gt 0 ] || { echo "no directories given"; exit 1; }
mkdir -p "$OUT"
rm -f "$OUT"/$NAME.tar.part-*
tar cf - "${DIRS[@]}" | tee >(sha256sum | sed "s/-\$/$NAME.tar/" > "$OUT/$NAME.tar.sha256") \
  | split -b 95M -d -a 3 - "$OUT/$NAME.tar.part-"
sleep 1
ls -lh "$OUT"; cat "$OUT/$NAME.tar.sha256"
