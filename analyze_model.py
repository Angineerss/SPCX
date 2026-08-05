"""
Feature importance and directional accuracy for the final SPCX XGBoost model.

Importance uses gain (average loss reduction) from the frozen booster.
Directional accuracy uses expanding-window folds with the same fit protocol
as final training, compared against persistence of the last midquote return.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from train_xgb_expanding_cv import (
    expanding_folds,
    fit_with_early_stopping,
    load_matrix,
    split_internal_validation,
)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Sign agreement on non-zero realized moves."""
    mask = y_true != 0
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "accuracy": float("nan"), "pred_nonzero_rate": float("nan")}
    yt = np.sign(y_true[mask])
    yp = np.sign(y_pred[mask])
    # Predicted exact zero counts as miss on a non-zero move
    hit = yt == yp
    return {
        "n": n,
        "accuracy": float(hit.mean()),
        "pred_nonzero_rate": float((y_pred[mask] != 0).mean()),
        "pred_up_rate": float((y_pred[mask] > 0).mean()),
        "actual_up_rate": float((y_true[mask] > 0).mean()),
    }


def importance_table(model: XGBRegressor, features: list[str]) -> pd.DataFrame:
    booster = model.get_booster()
    gain = booster.get_score(importance_type="gain")
    weight = booster.get_score(importance_type="weight")
    cover = booster.get_score(importance_type="cover")

    rows = []
    for i, name in enumerate(features):
        key = f"f{i}"
        rows.append(
            {
                "feature": name,
                "gain": float(gain.get(key, 0.0)),
                "weight": float(weight.get(key, 0.0)),
                "cover": float(cover.get(key, 0.0)),
                "sklearn_importance": float(model.feature_importances_[i]),
            }
        )
    out = pd.DataFrame(rows)
    total_gain = out["gain"].sum()
    out["gain_share"] = np.where(total_gain > 0, out["gain"] / total_gain, 0.0)
    return out.sort_values("gain", ascending=False).reset_index(drop=True)


def run(
    features_path: Path,
    summary_path: Path,
    frozen_model_path: Path,
    out_dir: Path,
    val_frac: float,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
) -> None:
    meta = json.loads(summary_path.read_text(encoding="utf-8"))
    features: list[str] = meta["features"]
    best_params: dict = meta["best_params"]

    model = XGBRegressor()
    model.load_model(frozen_model_path)
    # feature_importances_ needs n_features; load_model alone may be enough after predict shape
    # Rebuild importances via booster scores mapped to feature list
    # Ensure sklearn vector length matches by setting booster feature names if needed
    imp = importance_table(model, features)

    df = load_matrix(features_path)
    dates = sorted(df["session_date"].unique())
    folds = expanding_folds(dates)

    fold_rows: list[dict] = []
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

        fold_model, _, trees = fit_with_early_stopping(
            best_params,
            seed,
            n_estimators,
            early_stopping_rounds,
            x_fit,
            y_fit,
            x_val,
            y_val,
        )

        test_clean = test_df.dropna(
            subset=features + ["target_next_midquote_return", "midquote_return"]
        )
        x_test = test_clean[features].to_numpy(dtype=np.float32)
        y_test = test_clean["target_next_midquote_return"].to_numpy(dtype=np.float64)
        pred = fold_model.predict(x_test)
        persistence = test_clean["midquote_return"].to_numpy(dtype=np.float64)
        zero = np.zeros_like(y_test)

        xgb_da = directional_accuracy(y_test, pred)
        pers_da = directional_accuracy(y_test, persistence)
        zero_da = directional_accuracy(y_test, zero)

        fold_rows.append(
            {
                "fold": fold_id,
                "test_session": str(test_date),
                "n_test_nonzero": xgb_da["n"],
                "trees": trees,
                "xgb_dir_acc": xgb_da["accuracy"],
                "persistence_dir_acc": pers_da["accuracy"],
                "zero_dir_acc": zero_da["accuracy"],
                "xgb_pred_nonzero_rate": xgb_da["pred_nonzero_rate"],
                "actual_up_rate": xgb_da["actual_up_rate"],
                "beat_persistence_dir": bool(xgb_da["accuracy"] > pers_da["accuracy"]),
            }
        )
        print(
            f"[fold {fold_id}] test={test_date} "
            f"xgb_dir={xgb_da['accuracy']:.3f} "
            f"persistence_dir={pers_da['accuracy']:.3f} "
            f"zero_dir={zero_da['accuracy']:.3f} "
            f"n={xgb_da['n']}"
        )

    fold_df = pd.DataFrame(fold_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    imp_path = out_dir / "feature_importance.csv"
    da_path = out_dir / "directional_accuracy.csv"
    imp.to_csv(imp_path, index=False)
    fold_df.to_csv(da_path, index=False)

    top = imp.head(15)
    summary = {
        "top_features_by_gain": top[["feature", "gain", "gain_share", "weight"]].to_dict(
            orient="records"
        ),
        "directional_accuracy": {
            "mean_xgb": float(fold_df["xgb_dir_acc"].mean()),
            "mean_persistence": float(fold_df["persistence_dir_acc"].mean()),
            "mean_zero": float(fold_df["zero_dir_acc"].mean()),
            "folds_beat_persistence": int(fold_df["beat_persistence_dir"].sum()),
            "n_folds": int(len(fold_df)),
            "folds": fold_rows,
        },
    }
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Top features by gain ===")
    print(top[["feature", "gain", "gain_share", "weight"]].to_string(index=False))
    print("\n=== Directional accuracy (sign match on non-zero moves) ===")
    print(
        f"XGBoost     mean={summary['directional_accuracy']['mean_xgb']:.3f} "
        f"({summary['directional_accuracy']['mean_xgb']*100:.1f}%)"
    )
    print(
        f"Persistence mean={summary['directional_accuracy']['mean_persistence']:.3f} "
        f"({summary['directional_accuracy']['mean_persistence']*100:.1f}%)"
    )
    print(
        f"Zero        mean={summary['directional_accuracy']['mean_zero']:.3f} "
        f"(always predicts flat → misses all non-zero moves)"
    )
    print(
        f"Beats persistence on direction: "
        f"{summary['directional_accuracy']['folds_beat_persistence']}/"
        f"{summary['directional_accuracy']['n_folds']} folds"
    )
    print(f"\nWrote {imp_path}")
    print(f"Wrote {da_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Feature importance and directional accuracy")
    parser.add_argument("--features", type=Path, default=Path("data/SPCX_minute_features.csv"))
    parser.add_argument(
        "--summary", type=Path, default=Path("results/xgb_final/final_summary.json")
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("results/xgb_final/spcx_xgb_final_frozen.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/xgb_analysis"))
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(
        args.features,
        args.summary,
        args.model,
        args.out_dir,
        args.val_frac,
        args.seed,
        args.n_estimators,
        args.early_stopping_rounds,
    )


if __name__ == "__main__":
    main()
