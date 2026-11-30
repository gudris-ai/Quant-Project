#!/usr/bin/env bash
# Bulk raw data that is too large for per-ticker APIs: FNSPID news/prices (Hugging Face) and SEC EDGAR bulk files.
# Set SEC_USER_AGENT to "your-name your-email" (SEC fair-access policy requires a contact).
set -euo pipefail
cd "$(dirname "$0")/.."
UA="${SEC_USER_AGENT:-marketformer research contact@example.com}"
HF=https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main
mkdir -p data/raw/fnspid data/raw/sec
cd data/raw/fnspid
[ -f All_external.csv ] || curl -L -o All_external.csv "$HF/Stock_news/All_external.csv"
[ -f nasdaq_external.csv ] || curl -L -o nasdaq_external.csv "$HF/Stock_news/nasdaq_exteral_data.csv"
[ -f full_history.zip ] || curl -L -o full_history.zip "$HF/Stock_price/full_history.zip"
cd ../sec
[ -f companyfacts.zip ] || curl -L -A "$UA" -o companyfacts.zip https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
[ -f submissions.zip ] || curl -L -A "$UA" -o submissions.zip https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip
[ -f company_tickers.json ] || curl -L -A "$UA" -o company_tickers.json https://www.sec.gov/files/company_tickers.json
