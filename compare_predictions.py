"""Compare predicted vs actual SPCX next-minute returns/prices."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRED = Path("results/predictions/SPCX_predictions_2026-08-04.csv")
OUT_DIR = Path("results/predictions")
CANVAS = Path(
    r"C:\Users\USER\.cursor\projects\c-Users-USER-Projects-cursor-data-collecting\canvases\spcx-pred-vs-actual.canvas.tsx"
)


def main() -> None:
    df = pd.read_csv(PRED)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    ev = df.dropna(subset=["actual_next_midquote_return", "pred_next_midquote_return"]).copy()

    yp = ev["pred_next_midquote_return"].to_numpy(dtype=float)
    ya = ev["actual_next_midquote_return"].to_numpy(dtype=float)
    err = yp - ya
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    corr = float(np.corrcoef(yp, ya)[0, 1])
    z_mse = float(np.mean(ya**2))
    z_rmse = float(np.sqrt(z_mse))

    ev["mid_ret"] = ev["midquote_last"].pct_change()
    m = ev["mid_ret"].notna().to_numpy()
    pers = ev["mid_ret"].to_numpy(dtype=float)
    p_mse = float(np.mean((pers[m] - ya[m]) ** 2))
    p_rmse = float(np.sqrt(p_mse))

    nz = ya != 0
    dir_acc = float((np.sign(yp[nz]) == np.sign(ya[nz])).mean())
    pers_dir = float((np.sign(pers[m][ya[m] != 0]) == np.sign(ya[m][ya[m] != 0])).mean())

    pe = (ev["pred_next_midquote"] - ev["actual_next_midquote"]).dropna()
    price_mae = float(pe.abs().mean())
    price_rmse = float(np.sqrt((pe**2).mean()))

    # direction confusion on non-zero actuals
    conf = {"pred_up_act_up": 0, "pred_up_act_down": 0, "pred_down_act_up": 0, "pred_down_act_down": 0, "pred_flat": 0}
    for p, a in zip(np.sign(yp[nz]), np.sign(ya[nz])):
        if p == 0:
            conf["pred_flat"] += 1
        elif p > 0 and a > 0:
            conf["pred_up_act_up"] += 1
        elif p > 0 and a < 0:
            conf["pred_up_act_down"] += 1
        elif p < 0 and a > 0:
            conf["pred_down_act_up"] += 1
        else:
            conf["pred_down_act_down"] += 1

    hourly = []
    ev["hour"] = ev["timestamp"].dt.hour
    for h, g in ev.groupby("hour"):
        ypp = g["pred_next_midquote_return"].to_numpy(dtype=float)
        yaa = g["actual_next_midquote_return"].to_numpy(dtype=float)
        e = ypp - yaa
        nnz = yaa != 0
        hourly.append(
            {
                "hour": f"{int(h):02d}:00",
                "n": int(len(g)),
                "rmse": float(np.sqrt(np.mean(e**2))),
                "mae": float(np.mean(np.abs(e))),
                "corr": float(np.corrcoef(ypp, yaa)[0, 1]) if len(g) > 2 else float("nan"),
                "dir_acc": float((np.sign(ypp[nnz]) == np.sign(yaa[nnz])).mean()) if nnz.any() else float("nan"),
                "zero_rmse": float(np.sqrt(np.mean(yaa**2))),
            }
        )

    summary = {
        "session": "2026-08-04",
        "n": int(len(ev)),
        "note": "Session was in the training sample; not pure out-of-sample.",
        "return_metrics": {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "corr": corr,
            "pred_std": float(yp.std()),
            "actual_std": float(ya.std()),
            "shrinkage_ratio": float(yp.std() / ya.std()),
            "zero_mse": z_mse,
            "zero_rmse": z_rmse,
            "mse_improvement_vs_zero_pct": float((1 - mse / z_mse) * 100),
            "persistence_mse": p_mse,
            "persistence_rmse": p_rmse,
            "dir_acc": dir_acc,
            "persistence_dir_acc": pers_dir,
        },
        "price_metrics": {"mae": price_mae, "rmse": price_rmse},
        "direction_confusion": conf,
        "hourly": hourly,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(hourly).to_csv(OUT_DIR / "comparison_by_hour.csv", index=False)

    # comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(ya * 100, yp * 100, s=10, alpha=0.45, c="#4C78A8")
    lim = max(abs(ya).max(), abs(yp).max()) * 100 * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="y = x")
    ax.set_xlabel("Actual next return (%)")
    ax.set_ylabel("Predicted next return (%)")
    ax.set_title(f"Predicted vs actual return (corr={corr:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.hist(err * 100, bins=40, color="#4C78A8", alpha=0.85)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("Prediction error (pred - actual), %")
    ax.set_ylabel("Count")
    ax.set_title(f"Return error distribution (MAE={mae*100:.3f}%)")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1, 0]
    hours = [h["hour"] for h in hourly]
    ax.plot(hours, [h["rmse"] * 100 for h in hourly], "o-", label="Model RMSE (%)")
    ax.plot(hours, [h["zero_rmse"] * 100 for h in hourly], "s--", label="Zero-baseline RMSE (%)")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("RMSE (%)")
    ax.set_title("Hourly return RMSE vs zero baseline")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    labels = ["Up/Up", "Up/Down", "Down/Up", "Down/Down"]
    vals = [
        conf["pred_up_act_up"],
        conf["pred_up_act_down"],
        conf["pred_down_act_up"],
        conf["pred_down_act_down"],
    ]
    colors = ["#59A14F", "#E15759", "#E15759", "#59A14F"]
    ax.bar(labels, vals, color=colors)
    ax.set_title(f"Direction confusion (acc={dir_acc*100:.1f}%)")
    ax.set_ylabel("Count (non-zero actuals)")
    ax.grid(True, axis="y", alpha=0.3)

    png = OUT_DIR / "SPCX_pred_vs_actual_2026-08-04.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    print(f"Saved {png}")

    # canvas
    rm = summary["return_metrics"]
    pm = summary["price_metrics"]
    tsx = f"""import {{
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  LineChart,
  Stack,
  Stat,
  Table,
  Text,
}} from "cursor/canvas";

const SESSION = "2026-08-04";
const N = {summary["n"]};
const RM = {json.dumps(rm)};
const PM = {json.dumps(pm)};
const CONF = {json.dumps(conf)};
const HOURLY = {json.dumps(hourly)};

export default function SpcxPredVsActual() {{
  return (
    <Stack gap={{20}} style={{{{ padding: 20 }}}}>
      <Stack gap={{6}}>
        <H1>SPCX prediction vs actual</H1>
        <Text tone="secondary" size="small">
          Session {{SESSION}} (ET) · n={{N}} minutes with realized next midquote · XGBoost lr=0.01
        </Text>
      </Stack>

      <Callout tone="warning" title="Not pure out-of-sample">
        2026-08-04 was included in training. Treat these numbers as in-sample / sanity-check
        comparison until a true holdout session (e.g. 2026-08-05+) is scored.
      </Callout>

      <H2>Overall</H2>
      <Grid columns={{4}} gap={{12}}>
        <Stat label="Return RMSE" value={{RM.rmse.toExponential(3)}} />
        <Stat label="Return MAE" value={{RM.mae.toExponential(3)}} />
        <Stat label="Corr(pred, actual)" value={{RM.corr.toFixed(3)}} tone="success" />
        <Stat label="Directional accuracy" value={{`${{(RM.dir_acc * 100).toFixed(1)}}%`}} tone="success" />
      </Grid>
      <Grid columns={{4}} gap={{12}}>
        <Stat label="vs Zero RMSE" value={{`${{((1 - RM.rmse / RM.zero_rmse) * 100).toFixed(1)}}% better`}} />
        <Stat label="MSE improvement vs zero" value={{`${{RM.mse_improvement_vs_zero_pct.toFixed(1)}}%`}} />
        <Stat label="Price MAE" value={{`$${{PM.mae.toFixed(3)}}`}} />
        <Stat label="Price RMSE" value={{`$${{PM.rmse.toFixed(3)}}`}} />
      </Grid>

      <Callout tone="info" title="Scale mismatch">
        Predicted return std is {{(RM.shrinkage_ratio * 100).toFixed(1)}}% of actual std
        ({{RM.pred_std.toExponential(3)}} vs {{RM.actual_std.toExponential(3)}}).
        The model tracks direction/correlation well but shrinks magnitude toward zero.
      </Callout>

      <Card>
        <CardHeader title="Baseline comparison (return)" />
        <CardBody>
          <Table
            headers={{{["Model", "MSE", "RMSE", "Dir. accuracy"]}}}
            rows={{[
              [
                "XGBoost",
                RM.mse.toExponential(3),
                RM.rmse.toExponential(3),
                `${{(RM.dir_acc * 100).toFixed(1)}}%`,
              ],
              [
                "Zero forecast",
                RM.zero_mse.toExponential(3),
                RM.zero_rmse.toExponential(3),
                "n/a (always flat)",
              ],
              [
                "Persistence (last mid return)",
                RM.persistence_mse.toExponential(3),
                RM.persistence_rmse.toExponential(3),
                `${{(RM.persistence_dir_acc * 100).toFixed(1)}}%`,
              ],
            ]}}
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Hourly RMSE"
          subtitle="Model vs zero-baseline RMSE of next-minute midquote return"
        />
        <CardBody>
          <LineChart
            categories={{HOURLY.map((h) => h.hour)}}
            series={{[
              {{
                name: "Model RMSE (%)",
                data: HOURLY.map((h) => Number((h.rmse * 100).toFixed(4))),
                tone: "info",
              }},
              {{
                name: "Zero RMSE (%)",
                data: HOURLY.map((h) => Number((h.zero_rmse * 100).toFixed(4))),
                tone: "neutral",
              }},
            ]}}
            height={{240}}
            beginAtZero={{false}}
            valueSuffix="%"
          />
          <Text tone="secondary" size="small" style={{{{ marginTop: 8 }}}}>
            X-axis: hour (ET) · Y-axis: RMSE of return (%)
          </Text>
        </CardBody>
      </Card>

      <Card>
        <CardHeader title="Hourly detail" />
        <CardBody>
          <Table
            headers={{{["Hour", "n", "RMSE", "MAE", "Corr", "Dir.acc", "Zero RMSE"]}}}
            rows={{HOURLY.map((h) => [
              h.hour,
              String(h.n),
              h.rmse.toExponential(3),
              h.mae.toExponential(3),
              h.corr.toFixed(3),
              `${{(h.dir_acc * 100).toFixed(1)}}%`,
              h.zero_rmse.toExponential(3),
            ])}}
          />
        </CardBody>
      </Card>

      <Card>
        <CardHeader title="Direction confusion (non-zero actual moves)" />
        <CardBody>
          <BarChart
            categories={{["Up/Up", "Up/Down", "Down/Up", "Down/Down"]}}
            series={{[
              {{
                name: "Count",
                data: [
                  CONF.pred_up_act_up,
                  CONF.pred_up_act_down,
                  CONF.pred_down_act_up,
                  CONF.pred_down_act_down,
                ],
              }},
            ]}}
            height={{220}}
          />
          <Text tone="secondary" size="small" style={{{{ marginTop: 8 }}}}>
            Labels are predicted/actual direction. Correct cells: Up/Up and Down/Down.
          </Text>
        </CardBody>
      </Card>
    </Stack>
  );
}}
"""
    CANVAS.write_text(tsx, encoding="utf-8")
    print(f"Saved canvas -> {CANVAS}")
    print(json.dumps(summary["return_metrics"], indent=2))
    print("price", summary["price_metrics"])
    print("conf", conf)


if __name__ == "__main__":
    main()
