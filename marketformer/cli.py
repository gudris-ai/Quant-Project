"""Command line entry point: ``python -m marketformer.cli <command> --config configs/equity.yaml [k=v ...]``."""
from __future__ import annotations

import argparse
from pathlib import Path

from marketformer.config import load_config
from marketformer.utils import ensure_dir, get_logger, save_json

log = get_logger("marketformer.cli")

EQUITY_MARKET = ["SPY", "^VIX", "^TNX", "^IRX", "QQQ", "IWM", "TLT", "GLD", "USO", "HYG"]


def cmd_download_equity(cfg):
    from marketformer.data.prices import build_price_table
    from marketformer.data.universe import download_components, load_membership_snapshots, tickers_in_period

    raw = Path(cfg.paths.raw)
    snaps = load_membership_snapshots(download_components(raw))
    tickers = tickers_in_period(snaps, cfg.data.start)
    df = build_price_table(tickers, raw, "2002-01-01", extra=EQUITY_MARKET)
    df.to_parquet(raw / "prices" / "prices_clean.parquet")
    log.info("prices: %d tickers, %d rows", df["ticker"].nunique(), len(df))
    log.info("SEC bulk files and FNSPID news are fetched by scripts/download_bulk.sh")


def cmd_build_equity(cfg):
    from marketformer.features.equity_panel import build_equity_panel

    build_equity_panel(cfg)


def cmd_download_crypto(cfg):
    from marketformer.data.crypto import download

    c = cfg.data
    download(list(c.symbols), c.start, c.end, cfg.paths.raw)


def cmd_build_crypto(cfg):
    from marketformer.features.crypto_panel import build_crypto_panel

    build_crypto_panel(cfg)


def _panel(cfg):
    from marketformer.training.data import Panel

    return Panel(Path(cfg.paths.processed) / cfg.data.get("panel", "equity"),
                 news_resid=bool(cfg.data.get("news_resid", False)))


def cmd_train(cfg):
    from marketformer.training.walkforward import run_walkforward

    panel = _panel(cfg)
    run_dir = ensure_dir(Path(cfg.paths.runs) / cfg.name)
    _check_resume(cfg.to_dict(), run_dir)
    save_json(cfg.to_dict(), run_dir / "config.json")
    run_walkforward(cfg, panel, run_dir)


RUNTIME_KEYS = {"threads", "workers", "device"}


def _check_resume(new: dict, run_dir: Path) -> None:
    """Refuse to resume a run whose saved fold outputs came from a different experiment configuration."""
    old_path = run_dir / "config.json"
    if not old_path.exists() or not any(run_dir.glob("preds_*.parquet")):
        return
    import json

    from marketformer.utils import _json_default, load_json

    def strip(c):
        c = {k: dict(v) if isinstance(v, dict) else v for k, v in c.items()}
        c["train"] = {k: v for k, v in c.get("train", {}).items() if k not in RUNTIME_KEYS}
        return c

    new = json.loads(json.dumps(new, default=_json_default))
    if strip(load_json(old_path)) != strip(new):
        raise SystemExit(f"{run_dir} holds results from a different config; pass a new name=... or delete the run dir")


def cmd_baselines(cfg):
    import pandas as pd

    from marketformer.evaluation.baselines import factor_predictions, ml_predictions
    from marketformer.training.walkforward import make_folds

    panel = _panel(cfg)
    out = ensure_dir(Path(cfg.paths.runs) / f"{cfg.name}_baselines")
    folds = make_folds(panel.dates, cfg.walkforward, int(cfg.model.seq_len), max(panel.horizons))
    frames = []
    for f in folds:
        p = out / f"preds_{f.name}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
            continue
        log.info("baselines fold %s", f.name)
        fac = factor_predictions(panel, f.test) if panel.chars is not None else None
        kinds = tuple(cfg.get_path("baselines.kinds", ["ridge", "lgbm"]))
        ml = ml_predictions(panel, f.train, f.val, f.test, kinds=kinds)
        df = ml if fac is None else ml.merge(fac, on=["t", "asset"], how="left")
        df["fold"] = f.name
        df.to_parquet(p)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions.parquet")


def cmd_ablate(cfg):
    """Test-time modality ablation: re-predict every test fold with one modality removed from the trained model."""
    import numpy as np
    import pandas as pd
    import torch

    from marketformer.evaluation.metrics import daily_ic
    from marketformer.training.trainer import build_model, predict
    from marketformer.training.walkforward import make_folds

    panel = _panel(cfg)
    run_dir = Path(cfg.paths.runs) / cfg.name
    folds = make_folds(panel.dates, cfg.walkforward, int(cfg.model.seq_len), max(panel.horizons))
    seed = int(list(cfg.train.get("seeds", [0]))[0])
    model = build_model(panel, cfg)
    mods = ["full"] + [m for m, on in model.enabled.items() if on and m != "price"]
    rows = []
    for f in folds:
        ck = run_dir / f"model_s{seed}_{f.name}.pt"
        if not ck.exists():
            continue
        for m in mods:
            model = build_model(panel, cfg)
            model.load_state_dict(torch.load(ck, map_location="cpu"))
            if m != "full":
                model.enabled[m] = False
            p = predict(model, panel, cfg, f.test)
            for h, hz in enumerate(panel.horizons):
                t, a = p["t"].values, p["asset"].values
                mask = panel.target_mask[t, a, h]
                ic = daily_ic(t[mask], p[f"score_{h}"].values[mask], panel.target[t, a, h][mask])
                rows.append({"fold": f.name, "removed": m, "horizon": hz, "ic": float(np.nanmean(ic))})
        log.info("ablation fold %s done", f.name)
    df = pd.DataFrame(rows)
    out = ensure_dir(run_dir / "report")
    table = df.groupby(["removed", "horizon"])["ic"].mean().unstack("horizon")
    table.to_csv(out / "ablation.csv")
    log.info("\n%s", table.to_string(float_format=lambda x: f"{x:.4f}"))


def cmd_evaluate(cfg):
    from marketformer.evaluation.report import evaluate_run

    evaluate_run(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="marketformer")
    ap.add_argument("command", choices=["download-equity", "build-equity", "download-crypto", "build-crypto",
                                        "train", "baselines", "evaluate", "ablate", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="dotted key=value config overrides")
    a = ap.parse_intermixed_args(argv)
    cfg = load_config(a.config, a.overrides)
    cmds = {
        "download-equity": cmd_download_equity, "build-equity": cmd_build_equity,
        "download-crypto": cmd_download_crypto, "build-crypto": cmd_build_crypto,
        "train": cmd_train, "baselines": cmd_baselines, "evaluate": cmd_evaluate, "ablate": cmd_ablate,
    }
    if a.command == "all":
        for c in ("train", "baselines", "evaluate"):
            cmds[c](cfg)
    else:
        cmds[a.command](cfg)


if __name__ == "__main__":
    main()
