#!/usr/bin/env bash
# Preflight for a GPU server: GPU, disk, RAM, Python and access to every data source. Changes nothing.
echo "== GPU"; nvidia-smi || echo "MISSING: nvidia-smi"
echo "== disk (need ~50 GB free)"; df -h "${DIR:-$HOME}"
echo "== cpu / ram"; nproc; free -g | head -2
echo "== python (need >= 3.10 with venv)"; python3 --version; python3 -c "import venv, ensurepip" && echo venv ok || echo "MISSING: python3-venv"
echo "== tools"; for t in git curl tmux; do command -v $t >/dev/null && echo "$t ok" || echo "MISSING: $t"; done
echo "== network (expect 200 or 3xx)"
for u in https://github.com https://huggingface.co https://www.sec.gov/files/company_tickers.json \
         https://data.binance.vision https://download.pytorch.org/whl/ https://query1.finance.yahoo.com https://pypi.org/simple/; do
  printf '%-55s ' "$u"; curl -s -o /dev/null -w '%{http_code}\n' -m 15 -A "${SEC_USER_AGENT:-marketformer check you@example.com}" "$u"
done
