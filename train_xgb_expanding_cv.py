"""
XGBoost short-horizon prediction with expanding-window time-series CV and grid search.

Design
------
- Unit of time: 1-minute bars built from Level-1 trades/quotes.
- Expanding window: fold k trains on sessions 1..k and tests on session k+1
  (fixed 1-day test window).
- Grid search: within each fold's training block, the last `val_frac` of minutes
  (time-ordered) form an internal validation set. Each hyperparameter combination
  is scored by validation MSE; the combination with the best mean validation MSE
  across folds is selected.
- Early stopping: boosting stops if validation RMSE does not improve for
  `early_stopping_rounds` consecutive rounds. `n_estimators` is only an upper bound.
- After selection, each fold is refit with the same early-stopping protocol
  (fit/validation split inside the training block) and evaluated on the test day.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

EXCLUDE_COLS = {
    "timestamp",
    "session_date",
    "target_next_midquote_return",
    "midquote_last",
    "midquote_first",
    "midquote_mean",
    "trade_price_last",
    "trade_price_first",
    "trade_price_high",
    "trade_price_low",
    "trade_vwap",
}


def load_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["session_date"] = pd.to_datetime(df["session_date"]).dt.date
    return df.sort_values("timestamp").reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in EXCLUDE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def expanding_folds(dates: list) -> list[tuple[list, object]]:
    """Return (train_dates, test_date) for expanding windows with a 1-day test window."""
    folds = []
    for i in range(1, len(dates)):
        folds.append((dates[:i], dates[i]))
    return folds


def split_internal_validation(
    train_df: pd.DataFrame, val_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    n = len(train_df)
    n_val = max(1, int(round(n * val_frac)))
    n_fit = n - n_val
    if n_fit < 10:
        raise RuntimeError(f"Training block too small after validation split: n={n}")
    fit_df = train_df.iloc[:n_fit]
    val_df = train_df.iloc[n_fit:]
    return fit_df, val_df


def xy(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    clean = df.dropna(subset=features + ["target_next_midquote_return"])
    x = clean[features].to_numpy(dtype=np.float32)
    y = clean["target_next_midquote_return"].to_numpy(dtype=np.float64)
    return x, y


def grid_configs() -> list[dict]:
    # n_estimators is handled separately as an early-stopping upper bound
    grid = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    }
    keys = list(grid.keys())
    combos = []
    for values in itertools.product(*(grid[k] for k in keys)):
        combos.append(dict(zip(keys, values)))
    return combos


def make_model(
    params: dict,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        **params,
    )


def fit_with_early_stopping(
    params: dict,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[XGBRegressor, float, int]:
    model = make_model(params, seed, n_estimators, early_stopping_rounds)
    model.fit(
        x_fit,
        y_fit,
        eval_set=[(x_val, y_val)],
        verbose=False,
    )
    pred = model.predict(x_val)
    mse = float(mean_squared_error(y_val, pred))
    best_iteration = int(getattr(model, "best_iteration", n_estimators - 1)) + 1
    return model, mse, best_iteration


def run(
    features_path: Path,
    out_dir: Path,
    val_frac: float,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> dict:
    df = load_matrix(features_path)
    features = feature_columns(df)
    dates = sorted(df["session_date"].unique())
    folds = expanding_folds(dates)
    configs = grid_configs()

    print(f"Sessions ({len(dates)}): {dates}")
    print(f"Expanding folds: {len(folds)}")
    print(f"Grid size: {len(configs)}")
    print(f"Features: {len(features)}")
    print(f"Internal validation fraction: {val_frac:.0%} (tail of training block)")
    print(
        f"Early stopping: rounds={early_stopping_rounds}, "
        f"n_estimators upper bound={n_estimators}"
    )

    val_mse_sum = np.zeros(len(configs), dtype=np.float64)
    best_iter_sum = np.zeros(len(configs), dtype=np.float64)
    fold_val_records: list[dict] = []

    for fold_id, (train_dates, test_date) in enumerate(folds, start=1):
        train_df = df[df["session_date"].isin(train_dates)]
        fit_df, val_df = split_internal_validation(train_df, val_frac)
        x_fit, y_fit = xy(fit_df, features)
        x_val, y_val = xy(val_df, features)
        print(
            f"[fold {fold_id}] train={train_dates} test={test_date} "
            f"fit={len(y_fit):,} val={len(y_val):,}"
        )

        for cfg_id, params in enumerate(configs):
            _, mse, best_iteration = fit_with_early_stopping(
                params,
                seed,
                n_estimators,
                early_stopping_rounds,
                x_fit,
                y_fit,
                x_val,
                y_val,
            )
            val_mse_sum[cfg_id] += mse
            best_iter_sum[cfg_id] += best_iteration
            fold_val_records.append(
                {
                    "fold": fold_id,
                    "config_id": cfg_id,
                    "val_mse": mse,
                    "best_iteration": best_iteration,
                    **params,
                }
            )

    mean_val_mse = val_mse_sum / len(folds)
    mean_best_iteration = best_iter_sum / len(folds)
    best_id = int(np.argmin(mean_val_mse))
    best_params = configs[best_id]
    best_mean_val_mse = float(mean_val_mse[best_id])
    best_mean_iteration = float(mean_best_iteration[best_id])

    print("\nBest params by mean internal-validation MSE:")
    print(json.dumps(best_params, indent=2))
    print(f"Mean validation MSE: {best_mean_val_mse:.8e}")
    print(f"Mean best_iteration (trees used): {best_mean_iteration:.1f}")

    test_rows: list[dict] = []
    for fold_id, (train_dates, test_date) in enumerate(folds, start=1):
        train_df = df[df["session_date"].isin(train_dates)]
        test_df = df[df["session_date"] == test_date]
        fit_df, val_df = split_internal_validation(train_df, val_frac)
        x_fit, y_fit = xy(fit_df, features)
        x_val, y_val = xy(val_df, features)
        x_test, y_test = xy(test_df, features)

        model, _, best_iteration = fit_with_early_stopping(
            best_params,
            seed,
            n_estimators,
            early_stopping_rounds,
            x_fit,
            y_fit,
            x_val,
            y_val,
        )
        pred = model.predict(x_test)
        mse = float(mean_squared_error(y_test, pred))
        rmse = float(np.sqrt(mse))
        test_rows.append(
            {
                "fold": fold_id,
                "train_sessions": ",".join(str(d) for d in train_dates),
                "test_session": str(test_date),
                "n_fit": int(len(y_fit)),
                "n_val": int(len(y_val)),
                "n_test": int(len(y_test)),
                "best_iteration": best_iteration,
                "test_mse": mse,
                "test_rmse": rmse,
            }
        )
        print(
            f"[test fold {fold_id}] test={test_date} "
            f"trees={best_iteration} MSE={mse:.8e} RMSE={rmse:.8e} "
            f"n_test={len(y_test):,}"
        )

    test_metrics = pd.DataFrame(test_rows)
    summary = {
        "sessions": [str(d) for d in dates],
        "n_folds": len(folds),
        "n_features": len(features),
        "features": features,
        "val_frac": val_frac,
        "n_estimators_upper_bound": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "grid_size": len(configs),
        "best_params": best_params,
        "best_mean_val_mse": best_mean_val_mse,
        "best_mean_iteration": best_mean_iteration,
        "mean_test_mse": float(test_metrics["test_mse"].mean()),
        "mean_test_rmse": float(test_metrics["test_rmse"].mean()),
        "mean_test_best_iteration": float(test_metrics["best_iteration"].mean()),
        "fold_tests": test_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_val_records).to_csv(out_dir / "grid_val_mse_by_fold.csv", index=False)
    ranking = pd.DataFrame(configs)
    ranking["config_id"] = range(len(configs))
    ranking["mean_val_mse"] = mean_val_mse
    ranking["mean_best_iteration"] = mean_best_iteration
    ranking = ranking.sort_values("mean_val_mse").reset_index(drop=True)
    ranking.to_csv(out_dir / "grid_mean_val_mse.csv", index=False)
    test_metrics.to_csv(out_dir / "expanding_test_metrics.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nWrote results -> {out_dir.resolve()}")
    print(f"Mean test MSE:  {summary['mean_test_mse']:.8e}")
    print(f"Mean test RMSE: {summary['mean_test_rmse']:.8e}")
    print(f"Mean trees used on test refits: {summary['mean_test_best_iteration']:.1f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Expanding-window XGBoost grid search for SPCX 1-minute returns"
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/SPCX_minute_features.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/xgb_expanding_grid_es"),
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="Tail fraction of each training block used as internal validation",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=500,
        help="Maximum boosting rounds (upper bound for early stopping)",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=20,
        help="Stop if validation metric does not improve for this many rounds",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(
        args.features,
        args.out_dir,
        args.val_frac,
        args.seed,
        args.n_estimators,
        args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
