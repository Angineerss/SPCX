"""
Monte Carlo backtest for the SPCX next-minute directional strategy.

Strategy
--------
Position each minute = sign(predicted next midquote return).
Realized PnL = position * actual next midquote return - cost per trade flip.

Monte Carlo
-----------
1) Block bootstrap of minute PnL paths (preserve short dependence).
2) Sign-permutation null: randomly reshuffle positions vs fixed returns
   to test whether observed performance beats chance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_xgb_expanding_cv import (
    expanding_folds,
    fit_with_early_stopping,
    load_matrix,
    split_internal_validation,
)


def strategy_pnl(
    pred: np.ndarray,
    actual: np.ndarray,
    cost_bps: float,
    entry_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Return (positions, net_pnl_per_bar, stats).

    Position switches to sign(pred) only when abs(pred) > entry_threshold;
    otherwise the previous position is held. cost_bps is charged on flips.
    entry_threshold is in fractional return units (0.0002 == 0.02%).
    """
    n = len(pred)
    pos = np.zeros(n, dtype=float)
    prev = 0.0
    n_signals = 0
    for i in range(n):
        if abs(pred[i]) > entry_threshold:
            prev = float(np.sign(pred[i]))
            n_signals += 1
        pos[i] = prev
    gross = pos * actual
    flips = np.abs(np.diff(pos, prepend=0.0))
    cost = flips * (cost_bps * 1e-4)
    net = gross - cost
    stats = {
        "n_signal_bars": int(n_signals),
        "n_flips": int((flips > 0).sum()),
        "entry_threshold": float(entry_threshold),
        "pct_in_market": float((pos != 0).mean()) if n else 0.0,
    }
    return pos, net, stats


def equity_metrics(pnl: np.ndarray) -> dict:
    eq = np.cumsum(pnl)
    total = float(eq[-1]) if len(eq) else 0.0
    mu = float(np.mean(pnl)) if len(pnl) else 0.0
    sd = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
    # per-minute Sharpe annualized roughly with 390*252 bars/year
    sharpe = float(mu / sd * np.sqrt(390 * 252)) if sd > 0 else float("nan")
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([0.0])
    dd = eq - peak
    max_dd = float(dd.min()) if len(dd) else 0.0
    hit = float((pnl > 0).mean()) if len(pnl) else float("nan")
    return {
        "total_return": total,
        "mean_bar_pnl": mu,
        "std_bar_pnl": sd,
        "sharpe_ann": sharpe,
        "max_drawdown": max_dd,
        "hit_rate": hit,
        "n_bars": int(len(pnl)),
    }


def block_bootstrap_totals(
    pnl: np.ndarray,
    n_sims: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(pnl)
    if n == 0:
        return np.zeros(n_sims)
    if block_size < 1:
        block_size = 1
    n_blocks = int(np.ceil(n / block_size))
    totals = np.empty(n_sims, dtype=float)
    for i in range(n_sims):
        starts = rng.integers(0, n, size=n_blocks)
        pieces = []
        for s in starts:
            pieces.append(pnl[s : min(s + block_size, n)])
            if s + block_size > n:
                # wrap remnant from start to keep length roughly n
                need = block_size - (n - s)
                pieces.append(pnl[:need])
        path = np.concatenate(pieces)[:n]
        totals[i] = path.sum()
    return totals


def permutation_totals(
    actual: np.ndarray,
    positions: np.ndarray,
    cost_bps: float,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle positions independently of returns (null of no timing skill)."""
    totals = np.empty(n_sims, dtype=float)
    for i in range(n_sims):
        perm_pos = rng.permutation(positions)
        gross = perm_pos * actual
        flips = np.abs(np.diff(perm_pos, prepend=0.0))
        net = gross - flips * (cost_bps * 1e-4)
        totals[i] = net.sum()
    return totals


def build_oos_predictions(
    features_path: Path,
    params_path: Path,
    val_frac: float,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> pd.DataFrame:
    meta = json.loads(params_path.read_text(encoding="utf-8"))
    best_params = meta["best_params"]
    features = meta["features"]
    df = load_matrix(features_path)
    dates = sorted(df["session_date"].unique())
    folds = expanding_folds(dates)
    rows = []
    for fold_id, (train_dates, test_date) in enumerate(folds, start=1):
        train_df = df[df["session_date"].isin(train_dates)]
        test_df = df[df["session_date"] == test_date]
        fit_df, val_df = split_internal_validation(train_df, val_frac)
        x_fit = fit_df.dropna(subset=features + ["target_next_midquote_return"])[features].to_numpy(
            dtype=np.float32
        )
        y_fit = fit_df.dropna(subset=features + ["target_next_midquote_return"])[
            "target_next_midquote_return"
        ].to_numpy(dtype=np.float64)
        x_val = val_df.dropna(subset=features + ["target_next_midquote_return"])[features].to_numpy(
            dtype=np.float32
        )
        y_val = val_df.dropna(subset=features + ["target_next_midquote_return"])[
            "target_next_midquote_return"
        ].to_numpy(dtype=np.float64)
        model, _, _ = fit_with_early_stopping(
            best_params, seed, n_estimators, early_stopping_rounds, x_fit, y_fit, x_val, y_val
        )
        test_clean = test_df.dropna(subset=features + ["target_next_midquote_return"]).copy()
        x_test = test_clean[features].to_numpy(dtype=np.float32)
        pred = model.predict(x_test)
        test_clean = test_clean.copy()
        test_clean["pred_next_midquote_return"] = pred
        test_clean["actual_next_midquote_return"] = test_clean["target_next_midquote_return"]
        test_clean["fold"] = fold_id
        test_clean["test_session"] = str(test_date)
        rows.append(
            test_clean[
                [
                    "timestamp",
                    "fold",
                    "test_session",
                    "pred_next_midquote_return",
                    "actual_next_midquote_return",
                ]
            ]
        )
        print(f"[OOS fold {fold_id}] test={test_date} n={len(test_clean):,}")
    return pd.concat(rows, ignore_index=True)


def run(
    features_path: Path,
    params_path: Path,
    pred_csv: Path | None,
    out_dir: Path,
    n_sims: int,
    block_size: int,
    cost_bps: float,
    seed: int,
    val_frac: float,
    n_estimators: int,
    early_stopping_rounds: int,
    rebuild_oos: bool,
    entry_threshold: float = 0.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if rebuild_oos or pred_csv is None or not pred_csv.exists():
        print("Building expanding-window OOS predictions for Monte Carlo...")
        pred_df = build_oos_predictions(
            features_path,
            params_path,
            val_frac,
            seed,
            n_estimators,
            early_stopping_rounds,
        )
        pred_df.to_csv(out_dir / "oos_predictions.csv", index=False)
    else:
        pred_df = pd.read_csv(pred_csv)
        if "actual_next_midquote_return" not in pred_df.columns:
            raise RuntimeError("Prediction CSV missing actual_next_midquote_return")

    pred_df = pred_df.dropna(
        subset=["pred_next_midquote_return", "actual_next_midquote_return"]
    ).reset_index(drop=True)
    yp = pred_df["pred_next_midquote_return"].to_numpy(dtype=float)
    ya = pred_df["actual_next_midquote_return"].to_numpy(dtype=float)
    pos, pnl, strat_stats = strategy_pnl(yp, ya, cost_bps, entry_threshold=entry_threshold)
    observed = equity_metrics(pnl)
    eq = np.cumsum(pnl)

    print(
        f"Strategy: cost={cost_bps}bp, entry_threshold={entry_threshold:.6f} "
        f"({entry_threshold * 100:.4f}%), signals={strat_stats['n_signal_bars']}, "
        f"flips={strat_stats['n_flips']}, in_market={strat_stats['pct_in_market']:.1%}"
    )

    boot = block_bootstrap_totals(pnl, n_sims, block_size, rng)
    null = permutation_totals(ya, pos, cost_bps, n_sims, rng)
    obs_total = observed["total_return"]
    p_boot_worse = float((boot <= obs_total).mean())
    p_null_better = float((null >= obs_total).mean())

    summary = {
        "n_bars": int(len(pnl)),
        "n_sims": n_sims,
        "block_size": block_size,
        "cost_bps": cost_bps,
        "entry_threshold": entry_threshold,
        "strategy_stats": strat_stats,
        "observed": observed,
        "bootstrap": {
            "mean_total": float(boot.mean()),
            "std_total": float(boot.std(ddof=1)),
            "p05": float(np.quantile(boot, 0.05)),
            "p50": float(np.quantile(boot, 0.50)),
            "p95": float(np.quantile(boot, 0.95)),
            "frac_positive": float((boot > 0).mean()),
            "prob_sim_le_observed": p_boot_worse,
        },
        "permutation_null": {
            "mean_total": float(null.mean()),
            "std_total": float(null.std(ddof=1)),
            "p05": float(np.quantile(null, 0.05)),
            "p50": float(np.quantile(null, 0.50)),
            "p95": float(np.quantile(null, 0.95)),
            "frac_positive": float((null > 0).mean()),
            "p_value_one_sided": p_null_better,
        },
        "note": (
            "Position switches to sign(pred) only when abs(pred) > entry_threshold; "
            "otherwise previous position is held. Block bootstrap resamples PnL paths; "
            "permutation null shuffles positions against fixed returns."
        ),
    }
    (out_dir / "monte_carlo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"bootstrap_total": boot, "permutation_total": null}).to_csv(
        out_dir / "monte_carlo_totals.csv", index=False
    )

    # plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(eq, lw=1.2, color="#4C78A8")
    ax.set_title("Observed equity curve (cumsum net PnL)")
    ax.set_xlabel("Minute index (OOS concat)")
    ax.set_ylabel("Cumulative return")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.hist(boot, bins=40, color="#4C78A8", alpha=0.85, label="Block bootstrap")
    ax.axvline(obs_total, color="#E15759", lw=1.5, label="Observed")
    ax.set_title(f"Bootstrap total PnL (n={n_sims}, block={block_size})")
    ax.set_xlabel("Total return")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 0]
    ax.hist(null, bins=40, color="#F28E2B", alpha=0.85, label="Permutation null")
    ax.axvline(obs_total, color="#E15759", lw=1.5, label="Observed")
    ax.set_title(f"Null total PnL (p={p_null_better:.4f})")
    ax.set_xlabel("Total return")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 1]
    # sample equity paths from bootstrap
    for _ in range(40):
        starts = rng.integers(0, len(pnl), size=int(np.ceil(len(pnl) / block_size)))
        pieces = []
        for s in starts:
            pieces.append(pnl[s : min(s + block_size, len(pnl))])
            if s + block_size > len(pnl):
                pieces.append(pnl[: block_size - (len(pnl) - s)])
        path = np.cumsum(np.concatenate(pieces)[: len(pnl)])
        ax.plot(path, color="#4C78A8", alpha=0.15, lw=0.8)
    ax.plot(eq, color="#E15759", lw=1.5, label="Observed")
    ax.set_title("Sample bootstrap equity paths")
    ax.set_xlabel("Minute index")
    ax.set_ylabel("Cumulative return")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    png = out_dir / "monte_carlo_backtest.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)

    print("\n=== Observed strategy ===")
    for k, v in observed.items():
        print(f"  {k}: {v}")
    print("\n=== Block bootstrap ===")
    print(json.dumps(summary["bootstrap"], indent=2))
    print("\n=== Permutation null ===")
    print(json.dumps(summary["permutation_null"], indent=2))
    print(f"\nSaved {png}")
    print(f"Saved {out_dir / 'monte_carlo_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo backtest for SPCX XGBoost signals")
    parser.add_argument("--features", type=Path, default=Path("data/SPCX_minute_features.csv"))
    parser.add_argument(
        "--params",
        type=Path,
        default=Path("results/xgb_final_lr001/final_summary.json"),
    )
    parser.add_argument(
        "--pred-csv",
        type=Path,
        default=None,
        help="Optional existing prediction CSV; default rebuilds OOS folds",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/monte_carlo"))
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--block-size", type=int, default=15)
    parser.add_argument("--cost-bps", type=float, default=0.0, help="Cost per position flip in bps")
    parser.add_argument(
        "--entry-threshold",
        type=float,
        default=0.0,
        help="Switch position only if abs(pred) exceeds this fractional return "
        "(e.g. 0.0002 = 0.02 percent)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=20)
    parser.add_argument(
        "--rebuild-oos",
        action="store_true",
        help="Force rebuild expanding-window OOS predictions",
    )
    args = parser.parse_args()
    run(
        args.features,
        args.params,
        args.pred_csv,
        args.out_dir,
        args.n_sims,
        args.block_size,
        args.cost_bps,
        args.seed,
        args.val_frac,
        args.n_estimators,
        args.early_stopping_rounds,
        args.rebuild_oos or args.pred_csv is None,
        entry_threshold=args.entry_threshold,
    )


if __name__ == "__main__":
    main()
