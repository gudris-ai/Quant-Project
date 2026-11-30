"""Print a compact, paste-able summary of a run directory."""
import json
import sys
from pathlib import Path

import pandas as pd

run = Path(sys.argv[1])
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print(f"# run {run.name}")
for h in sorted(run.glob("history_*.json")):
    hist = json.loads(h.read_text())
    best = hist.get("best_val", hist.get("best"))
    print(f"{h.stem}: best val {best}")
for name in ["summary.csv", "quantile_coverage.csv", "ablation.csv"]:
    p = run / "report" / name
    if p.exists():
        print(f"\n## {name}")
        print(pd.read_csv(p).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
log = run / "run.log"
if log.exists():
    errs = [line for line in log.read_text().splitlines() if "Error" in line or "Traceback" in line]
    if errs:
        print("\n## errors\n" + "\n".join(errs[-10:]))
