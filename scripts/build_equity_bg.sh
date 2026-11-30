#!/usr/bin/env bash
# Build both equity panels (with and without news) in the background.
cd "$(dirname "$0")/.."
nohup python3 -W ignore -m marketformer.cli build-equity --config configs/equity.yaml data.use_news=false \
  paths.processed=data/processed_nonews > /tmp/build_nonews.log 2>&1 &
nohup python3 -W ignore -m marketformer.cli build-equity --config configs/equity.yaml > /tmp/build_full.log 2>&1 &
