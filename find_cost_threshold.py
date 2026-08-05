"""Find cost (bps) where block-bootstrap paths first become non-positive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from monte_carlo_backtest import (
    block_bootstrap_totals,
    equity_metrics,
    strategy_pnl,
)

N_SIMS = 2000
BLOCK = 15
SEED = 42


def eval_cost(yp: np.ndarray, ya: np.ndarray, cost_bps: float) -> dict:
    rng = np.random.default_rng(SEED)
    _pos, pnl = strategy_pnl(yp, ya, cost_bps)[:2]
    obs = equity_metrics(pnl)
    boot = block_bootstrap_totals(pnl, N_SIMS, BLOCK, rng)
    n_nonpos = int((boot <= 0).sum())
    return {
        "cost_bps": float(cost_bps),
        "obs_total": float(obs["total_return"]),
        "obs_max_dd": float(obs["max_drawdown"]),
        "boot_mean": float(boot.mean()),
        "boot_p05": float(np.quantile(boot, 0.05)),
        "boot_min": float(boot.min()),
        "frac_positive": float((boot > 0).mean()),
        "n_nonpositive": n_nonpos,
    }


def main() -> None:
    pred = pd.read_csv("results/monte_carlo/oos_predictions.csv")
    pred = pred.dropna(subset=["pred_next_midquote_return", "actual_next_midquote_return"])
    yp = pred["pred_next_midquote_return"].to_numpy(dtype=float)
    ya = pred["actual_next_midquote_return"].to_numpy(dtype=float)

    print("=== Coarse sweep (integer bp) ===")
    costs = list(range(1, 21)) + list(range(25, 101, 5)) + list(range(110, 401, 10))
    rows: list[dict] = []
    first_nonpos: dict | None = None
    last_all_pos: dict | None = None

    for c in costs:
        r = eval_cost(yp, ya, float(c))
        rows.append(r)
        if r["n_nonpositive"] == 0:
            last_all_pos = r
        elif first_nonpos is None:
            first_nonpos = r
            print(
                f"cost={c:3d}bp  obs={r['obs_total']:+.4f}  "
                f"boot_min={r['boot_min']:+.4f}  "
                f"frac_pos={r['frac_positive']:.4f}  n<=0={r['n_nonpositive']}  <-- FIRST"
            )
            # keep scanning a bit past the threshold
        if c <= 30 or c % 20 == 0 or (first_nonpos and c <= first_nonpos["cost_bps"] + 40):
            if first_nonpos is None or c != int(first_nonpos["cost_bps"]):
                print(
                    f"cost={c:3d}bp  obs={r['obs_total']:+.4f}  "
                    f"boot_min={r['boot_min']:+.4f}  "
                    f"frac_pos={r['frac_positive']:.4f}  n<=0={r['n_nonpositive']}"
                )
        if first_nonpos and c >= first_nonpos["cost_bps"] + 50:
            break

    if first_nonpos is None:
        # escalate further
        print("Not found up to coarse grid; extending...")
        c = costs[-1] + 10
        while c <= 2000:
            r = eval_cost(yp, ya, float(c))
            rows.append(r)
            print(
                f"cost={c:4d}bp  obs={r['obs_total']:+.4f}  "
                f"boot_min={r['boot_min']:+.4f}  "
                f"frac_pos={r['frac_positive']:.4f}  n<=0={r['n_nonpositive']}"
            )
            if r["n_nonpositive"] == 0:
                last_all_pos = r
            else:
                first_nonpos = r
                break
            c += 10

    assert last_all_pos is not None and first_nonpos is not None

    print("\n=== Binary refine to 0.1 bp ===")
    lo = last_all_pos["cost_bps"]
    hi = first_nonpos["cost_bps"]
    prev_f = last_all_pos
    first_f = first_nonpos
    while hi - lo > 0.1:
        mid = round((lo + hi) / 2, 2)
        r = eval_cost(yp, ya, mid)
        print(
            f"cost={mid:6.2f}bp  obs={r['obs_total']:+.4f}  "
            f"boot_min={r['boot_min']:+.4f}  "
            f"frac_pos={r['frac_positive']:.4f}  n<=0={r['n_nonpositive']}"
        )
        if r["n_nonpositive"] > 0:
            hi = mid
            first_f = r
        else:
            lo = mid
            prev_f = r

    print("\n=== Boundary summary ===")
    print("Last all-positive:", json.dumps(prev_f, indent=2))
    print("First with path <= 0:", json.dumps(first_f, indent=2))

    out = {
        "n_sims": N_SIMS,
        "block_size": BLOCK,
        "seed": SEED,
        "criterion": "at least one block-bootstrap path has total return <= 0",
        "last_all_positive": prev_f,
        "first_nonpositive": first_f,
        "nearby_integer": [
            eval_cost(yp, ya, float(c))
            for c in range(int(prev_f["cost_bps"]) - 1, int(first_f["cost_bps"]) + 3)
            if c >= 1
        ],
    }
    path = Path("results/monte_carlo_cost_threshold.json")
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
