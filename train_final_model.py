"""
Final SPCX XGBoost fit with selected hyperparameters, model artifact export,
and baseline comparison (zero forecast vs persistence of the last midquote return).

Evaluation uses the same expanding-window, fixed 1-day test protocol as tuning.
The deployment model is then fit on all available sessions with early stopping
against an internal validation tail.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from train_xgb_expanding_cv import (
    expanding_folds,
    feature_columns,
    fit_with_early_stopping,
    load_matrix,
    split_internal_validation,
    xy,
)


def mse_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return mse, float(np.sqrt(mse))


def run(
    features_path: Path,
    params_path: Path,
    out_dir: Path,
    val_frac: float,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> dict:
    summary_src = json.loads(params_path.read_text(encoding="utf-8"))
    best_params = summary_src["best_params"]
    features_from_tuning = summary_src.get("features")

    df = load_matrix(features_path)
    features = features_from_tuning or feature_columns(df)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing feature columns: {missing}")

    dates = sorted(df["session_date"].unique())
    folds = expanding_folds(dates)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Best params: {json.dumps(best_params)}")
    print(f"Sessions ({len(dates)}): {dates}")
    print(f"Expanding test folds: {len(folds)}")

    fold_rows: list[dict] = []
    for fold_id, (train_dates, test_date) in enumerate(folds, start=1):
        train_df = df[df["session_date"].isin(train_dates)]
        test_df = df[df["session_date"] == test_date]
        fit_df, val_df = split_internal_validation(train_df, val_frac)
        x_fit, y_fit = xy(fit_df, features)
        x_val, y_val = xy(val_df, features)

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

        # Align baselines to the same cleaned test rows used by xy()
        test_clean = test_df.dropna(subset=features + ["target_next_midquote_return", "midquote_return"])
        x_test = test_clean[features].to_numpy(dtype=np.float32)
        y_test = test_clean["target_next_midquote_return"].to_numpy(dtype=np.float64)
        pred = model.predict(x_test)

        zero_pred = np.zeros_like(y_test)
        persistence_pred = test_clean["midquote_return"].to_numpy(dtype=np.float64)

        xgb_mse, xgb_rmse = mse_rmse(y_test, pred)
        zero_mse, zero_rmse = mse_rmse(y_test, zero_pred)
        pers_mse, pers_rmse = mse_rmse(y_test, persistence_pred)

        row = {
            "fold": fold_id,
            "train_sessions": ",".join(str(d) for d in train_dates),
            "test_session": str(test_date),
            "n_test": int(len(y_test)),
            "best_iteration": int(best_iteration),
            "xgb_mse": xgb_mse,
            "xgb_rmse": xgb_rmse,
            "zero_mse": zero_mse,
            "zero_rmse": zero_rmse,
            "persistence_mse": pers_mse,
            "persistence_rmse": pers_rmse,
            "beat_zero": bool(xgb_mse < zero_mse),
            "beat_persistence": bool(xgb_mse < pers_mse),
        }
        fold_rows.append(row)
        print(
            f"[fold {fold_id}] test={test_date} trees={best_iteration} "
            f"xgb_mse={xgb_mse:.8e} zero_mse={zero_mse:.8e} "
            f"persistence_mse={pers_mse:.8e} "
            f"beat_zero={row['beat_zero']} beat_persistence={row['beat_persistence']}"
        )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "baseline_comparison_expanding.csv", index=False)

    # Deployment model: all sessions, early stopping on internal validation tail
    fit_df, val_df = split_internal_validation(df, val_frac)
    x_fit, y_fit = xy(fit_df, features)
    x_val, y_val = xy(val_df, features)
    final_model, final_val_mse, final_trees = fit_with_early_stopping(
        best_params,
        seed,
        n_estimators,
        early_stopping_rounds,
        x_fit,
        y_fit,
        x_val,
        y_val,
    )

    model_path = out_dir / "spcx_xgb_final.json"
    final_model.save_model(model_path)

    # Also freeze a booster with exactly best_iteration trees for inference without ES state
    frozen = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
        n_estimators=final_trees,
        **best_params,
    )
    # Refit on fit+val (all data) with fixed tree count from early stopping
    x_all, y_all = xy(df, features)
    frozen.fit(x_all, y_all, verbose=False)
    frozen_path = out_dir / "spcx_xgb_final_frozen.json"
    frozen.save_model(frozen_path)

    summary = {
        "best_params": best_params,
        "val_frac": val_frac,
        "n_estimators_upper_bound": n_estimators,
        "early_stopping_rounds": early_stopping_rounds,
        "features": features,
        "sessions": [str(d) for d in dates],
        "final_model": {
            "path": str(model_path.resolve()),
            "frozen_path": str(frozen_path.resolve()),
            "n_fit": int(len(y_fit)),
            "n_val": int(len(y_val)),
            "n_all_for_frozen": int(len(y_all)),
            "best_iteration": int(final_trees),
            "val_mse": float(final_val_mse),
        },
        "expanding_comparison": {
            "mean_xgb_mse": float(fold_df["xgb_mse"].mean()),
            "mean_xgb_rmse": float(fold_df["xgb_rmse"].mean()),
            "mean_zero_mse": float(fold_df["zero_mse"].mean()),
            "mean_zero_rmse": float(fold_df["zero_rmse"].mean()),
            "mean_persistence_mse": float(fold_df["persistence_mse"].mean()),
            "mean_persistence_rmse": float(fold_df["persistence_rmse"].mean()),
            "folds_beat_zero": int(fold_df["beat_zero"].sum()),
            "folds_beat_persistence": int(fold_df["beat_persistence"].sum()),
            "n_folds": int(len(fold_df)),
            "folds": fold_rows,
        },
    }
    (out_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Expanding-window mean metrics ===")
    print(f"XGBoost      MSE={summary['expanding_comparison']['mean_xgb_mse']:.8e} "
          f"RMSE={summary['expanding_comparison']['mean_xgb_rmse']:.8e}")
    print(f"Zero         MSE={summary['expanding_comparison']['mean_zero_mse']:.8e} "
          f"RMSE={summary['expanding_comparison']['mean_zero_rmse']:.8e}")
    print(f"Persistence  MSE={summary['expanding_comparison']['mean_persistence_mse']:.8e} "
          f"RMSE={summary['expanding_comparison']['mean_persistence_rmse']:.8e}")
    print(
        f"Beats zero: {summary['expanding_comparison']['folds_beat_zero']}/{summary['expanding_comparison']['n_folds']} folds; "
        f"beats persistence: {summary['expanding_comparison']['folds_beat_persistence']}/{summary['expanding_comparison']['n_folds']} folds"
    )
    print(f"\nSaved early-stopped model -> {model_path.resolve()} (trees={final_trees})")
    print(f"Saved frozen full-sample model -> {frozen_path.resolve()} (trees={final_trees})")
    print(f"Summary -> {(out_dir / 'final_summary.json').resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train final SPCX XGBoost model and compare baselines"
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/SPCX_minute_features.csv"),
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=Path("results/xgb_expanding_grid_es/summary.json"),
        help="Tuning summary JSON containing best_params",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/xgb_final"),
    )
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(
        args.features,
        args.params,
        args.out_dir,
        args.val_frac,
        args.seed,
        args.n_estimators,
        args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
