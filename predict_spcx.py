"""
Fetch latest SPCX Level-1 data (if needed), build 1-minute features with history
warm-start for lags, and predict next-minute midquote return / price.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from build_minute_features import build_feature_matrix

ET = "America/New_York"


def run_collect(start: str, end: str, out_dir: Path, feed: str = "iex") -> None:
    cmd = [
        sys.executable,
        "-u",
        "collect_spcx_l1.py",
        "--start",
        start,
        "--end",
        end,
        "--feed",
        feed,
        "--kind",
        "both",
        "--chunk-minutes",
        "1",
        "--sleep",
        "0.05",
        "--out-dir",
        str(out_dir),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def concat_csvs(paths: list[Path], out_path: Path) -> Path:
    frames = [pd.read_csv(p) for p in paths if p.exists() and p.stat().st_size > 0]
    if not frames:
        raise RuntimeError(f"No CSV inputs for {out_path.name}")
    df = pd.concat(frames, ignore_index=True)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
        df = df.sort_values("timestamp").drop_duplicates()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def predict(
    features_df: pd.DataFrame,
    model_path: Path,
    feature_names: list[str],
    session_filter: str | None,
) -> pd.DataFrame:
    model = XGBRegressor()
    model.load_model(model_path)

    df = features_df.reset_index().rename(columns={"minute": "timestamp"})
    if "session_date" not in df.columns and "timestamp" in df.columns:
        df["session_date"] = pd.to_datetime(df["timestamp"]).dt.tz_convert(ET).dt.date

    if session_filter:
        target_day = pd.to_datetime(session_filter).date()
        # keep prior days for lag warm-start, score only target day
        scored = df[df["session_date"] == target_day].copy()
    else:
        scored = df.copy()

    missing = [c for c in feature_names if c not in scored.columns]
    if missing:
        raise RuntimeError(f"Missing features: {missing}")

    usable = scored.dropna(subset=feature_names + ["midquote_last"]).copy()
    if usable.empty:
        raise RuntimeError("No scorable rows after dropping NA features.")

    x = usable[feature_names].to_numpy(dtype=np.float32)
    pred_ret = model.predict(x)
    usable["pred_next_midquote_return"] = pred_ret
    usable["pred_next_midquote"] = usable["midquote_last"] * (1.0 + pred_ret)
    usable["pred_direction"] = np.sign(pred_ret)

    if "target_next_midquote_return" in usable.columns:
        y = usable["target_next_midquote_return"]
        mask = y.notna()
        usable["actual_next_midquote_return"] = y
        usable["actual_next_midquote"] = usable["midquote_last"] * (1.0 + y)
        # realized next mid available when target exists
        usable.loc[mask, "dir_hit"] = (
            np.sign(usable.loc[mask, "pred_next_midquote_return"])
            == np.sign(usable.loc[mask, "actual_next_midquote_return"])
        ) & (usable.loc[mask, "actual_next_midquote_return"] != 0)

    return usable


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict SPCX next-minute midquote with XGBoost")
    parser.add_argument("--start", default="2026-08-05", help="New data start date (ET session)")
    parser.add_argument("--end", default="2026-08-05", help="New data end date (ET session)")
    parser.add_argument(
        "--history-start",
        default="2026-08-04",
        help="Extra history day(s) for lag/rolling warm-start",
    )
    parser.add_argument("--feed", default="iex", choices=["iex", "sip", "delayed_sip"])
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("results/xgb_final_lr001/spcx_xgb_final_frozen.json"),
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=Path("results/xgb_final_lr001/final_summary.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/predictions"))
    args = parser.parse_args()

    meta = json.loads(args.params.read_text(encoding="utf-8"))
    feature_names = meta["features"]
    raw_dir = Path("data/alpaca_l1_live")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_collect:
        # history + new window
        run_collect(args.history_start, args.end, raw_dir, feed=args.feed)

    # Prefer combined range files if present; else day files
    trade_paths = sorted(raw_dir.glob("SPCX_trades_*.csv"))
    quote_paths = sorted(raw_dir.glob("SPCX_quotes_*.csv"))
    # Exclude combined range dumps that duplicate day files: keep day-level and/or range
    day_trades = [p for p in trade_paths if len(p.stem.split("_")) == 3]
    day_quotes = [p for p in quote_paths if len(p.stem.split("_")) == 3]
    if not day_trades or not day_quotes:
        # fall back to any non-empty
        day_trades = [p for p in trade_paths if "trades" in p.name]
        day_quotes = [p for p in quote_paths if "quotes" in p.name]

    trades_merged = concat_csvs(day_trades, args.out_dir / "merged_trades.csv")
    quotes_merged = concat_csvs(day_quotes, args.out_dir / "merged_quotes.csv")

    features = build_feature_matrix(trades_merged, quotes_merged)
    features_path = args.out_dir / "minute_features_live.csv"
    features.reset_index().rename(columns={"minute": "timestamp"}).to_csv(
        features_path, index=False
    )
    print(f"Feature rows: {len(features):,} -> {features_path}")

    available_days = sorted(pd.Series(features["session_date"].unique()))
    print(f"Available sessions in features: {available_days}")

    predict_day = args.end
    if pd.to_datetime(predict_day).date() not in set(available_days):
        predict_day = str(available_days[-1])
        print(
            f"Requested session {args.end} not in data; "
            f"scoring latest available session {predict_day}"
        )

    preds = predict(features, args.model, feature_names, session_filter=predict_day)
    out_csv = args.out_dir / f"SPCX_predictions_{predict_day}.csv"
    cols = [
        "timestamp",
        "midquote_last",
        "pred_next_midquote_return",
        "pred_next_midquote",
        "pred_direction",
        "actual_next_midquote_return",
        "actual_next_midquote",
        "dir_hit",
    ]
    cols = [c for c in cols if c in preds.columns]
    preds[cols].to_csv(out_csv, index=False)

    latest = preds.iloc[-1]
    print("\n=== Latest minute prediction ===")
    print(f"timestamp (ET floor): {latest.get('timestamp', preds.index[-1])}")
    print(f"midquote_last:        {latest['midquote_last']:.4f}")
    print(f"pred_next_return:     {latest['pred_next_midquote_return']:.6e}")
    print(f"pred_next_midquote:   {latest['pred_next_midquote']:.4f}")
    print(f"pred_direction:       {int(latest['pred_direction'])}")

    if "actual_next_midquote_return" in preds.columns:
        evalable = preds.dropna(subset=["actual_next_midquote_return"])
        if len(evalable):
            mse = float(
                np.mean(
                    (
                        evalable["pred_next_midquote_return"]
                        - evalable["actual_next_midquote_return"]
                    )
                    ** 2
                )
            )
            dir_mask = evalable["actual_next_midquote_return"] != 0
            dir_acc = float(evalable.loc[dir_mask, "dir_hit"].mean()) if dir_mask.any() else float(
                "nan"
            )
            print("\n=== Session realized accuracy (minutes with known next return) ===")
            print(f"n={len(evalable):,}  MSE={mse:.8e}  dir_acc={dir_acc:.3f}")

    print(f"\nSaved predictions -> {out_csv.resolve()}")


if __name__ == "__main__":
    main()
