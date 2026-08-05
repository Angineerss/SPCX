"""Build prediction PNG + Cursor canvas from SPCX_predictions CSV."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRED_CSV = ROOT / "results/predictions/SPCX_predictions_2026-08-04.csv"
OUT_PNG = ROOT / "results/predictions/SPCX_predictions_2026-08-04.png"
COMPACT = ROOT / "results/predictions/viz_data_compact.json"
CANVAS = Path(
    r"C:\Users\USER\.cursor\projects\c-Users-USER-Projects-cursor-data-collecting\canvases\spcx-prediction-viz.canvas.tsx"
)


def thin_indices(n: int, target: int = 48) -> list[int]:
    if n <= target:
        return list(range(n))
    step = max(1, n // target)
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def main() -> None:
    df = pd.read_csv(PRED_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["time"] = df["timestamp"].dt.strftime("%H:%M")

    evalable = df.dropna(subset=["actual_next_midquote_return"]).copy()
    mse = float(
        ((evalable["pred_next_midquote_return"] - evalable["actual_next_midquote_return"]) ** 2).mean()
    )
    rmse = float(np.sqrt(mse))
    mask = evalable["actual_next_midquote_return"] != 0
    dir_acc = float((evalable.loc[mask, "dir_hit"] == True).mean())  # noqa: E712

    # PNG
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    ax = axes[0]
    ax.plot(df["timestamp"], df["midquote_last"], label="midquote_last", lw=1.2)
    ax.plot(df["timestamp"], df["pred_next_midquote"], label="pred_next_midquote", lw=1.0, alpha=0.85)
    ax.plot(df["timestamp"], df["actual_next_midquote"], label="actual_next_midquote", lw=1.0, alpha=0.75)
    ax.set_title("SPCX midquote vs predicted/actual next midquote (2026-08-04)")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(evalable["timestamp"], evalable["pred_next_midquote_return"] * 100, label="pred return (%)", lw=1.0)
    ax.plot(
        evalable["timestamp"],
        evalable["actual_next_midquote_return"] * 100,
        label="actual return (%)",
        lw=1.0,
        alpha=0.8,
    )
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_title("Next-minute midquote return: predicted vs actual")
    ax.set_ylabel("Return (%)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ev2 = evalable.copy()
    ev2["hour"] = ev2["timestamp"].dt.hour
    hours, accs = [], []
    for h, g in ev2.groupby("hour"):
        m = g["actual_next_midquote_return"] != 0
        if int(m.sum()) == 0:
            continue
        hours.append(int(h))
        accs.append(float((g.loc[m, "dir_hit"] == True).mean() * 100))  # noqa: E712
    ax.bar([f"{h:02d}:00" for h in hours], accs, color="#4C78A8")
    ax.axhline(50, color="gray", ls="--", lw=0.8, label="50%")
    ax.set_title("Directional accuracy by hour (non-zero moves)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylim(0, 100)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"Saved PNG -> {OUT_PNG}")

    # Canvas data (prefer compact json if present, else build)
    if COMPACT.exists():
        d = json.loads(COMPACT.read_text(encoding="utf-8"))
    else:
        d = {
            "session": "2026-08-04",
            "n": int(len(evalable)),
            "mse": mse,
            "rmse": rmse,
            "dir_acc": dir_acc,
            "latest": {
                "time": str(df.iloc[-1]["time"]),
                "mid": float(df.iloc[-1]["midquote_last"]),
                "pred_mid": float(df.iloc[-1]["pred_next_midquote"]),
                "pred_ret": float(df.iloc[-1]["pred_next_midquote_return"]),
            },
            "price": [
                {
                    "t": r.time,
                    "mid": round(float(r.midquote_last), 3),
                    "pred": round(float(r.pred_next_midquote), 3),
                    "actual": None
                    if pd.isna(r.actual_next_midquote)
                    else round(float(r.actual_next_midquote), 3),
                }
                for _, r in df.iloc[::4].iterrows()
            ],
            "returns": [
                {
                    "t": r.time,
                    "pred": round(float(r.pred_next_midquote_return) * 100, 4),
                    "actual": round(float(r.actual_next_midquote_return) * 100, 4),
                }
                for _, r in evalable.iloc[::4].iterrows()
            ],
            "hourly": [
                {
                    "hour": f"{h:02d}:00",
                    "dir_acc": acc,
                }
                for h, acc in zip(hours, accs)
            ],
        }

    price_with_actual = [p for p in d["price"] if p.get("actual") is not None]
    idx_p = thin_indices(len(price_with_actual), 48)
    idx_r = thin_indices(len(d["returns"]), 48)

    cats_pa = [price_with_actual[i]["t"] for i in idx_p]
    mid_t = [price_with_actual[i]["mid"] for i in idx_p]
    pred_t = [price_with_actual[i]["pred"] for i in idx_p]
    act_t = [price_with_actual[i]["actual"] for i in idx_p]

    cats_ret = [d["returns"][i]["t"] for i in idx_r]
    ret_pred = [d["returns"][i]["pred"] for i in idx_r]
    ret_act = [d["returns"][i]["actual"] for i in idx_r]

    hourly_cats = [h["hour"] for h in d["hourly"]]
    hourly_vals = [h["dir_acc"] for h in d["hourly"]]
    latest = d["latest"]

    tsx = f"""import {{
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Divider,
  Grid,
  H1,
  LineChart,
  Row,
  Stack,
  Stat,
  Text,
}} from "cursor/canvas";

const SESSION = {json.dumps(d["session"])};
const N = {int(d["n"])};
const MSE = {float(d["mse"])};
const RMSE = {float(d["rmse"])};
const DIR_ACC = {float(d["dir_acc"])};
const LATEST = {json.dumps(latest)};

const PRICE_CATEGORIES = {json.dumps(cats_pa)};
const PRICE_MID = {json.dumps(mid_t)};
const PRICE_PRED = {json.dumps(pred_t)};
const PRICE_ACTUAL = {json.dumps(act_t)};

const RET_CATEGORIES = {json.dumps(cats_ret)};
const RET_PRED = {json.dumps(ret_pred)};
const RET_ACTUAL = {json.dumps(ret_act)};

const HOUR_CATEGORIES = {json.dumps(hourly_cats)};
const HOUR_DIR_ACC = {json.dumps(hourly_vals)};

export default function SpcxPredictionViz() {{
  return (
    <Stack gap={{20}} style={{{{ padding: 20 }}}}>
      <Stack gap={{6}}>
        <H1>SPCX next-minute prediction</H1>
        <Text tone="secondary" size="small">
          Source: Alpaca IEX Level-1 → 1-minute features → XGBoost (lr=0.01 frozen model) · Session {{SESSION}} (ET)
        </Text>
      </Stack>

      <Callout tone="warning" title="Sample caveat">
        2026-08-05 regular-session data was not available at run time, so this view scores 2026-08-04.
        That date was included in model training, so metrics are not a pure out-of-sample test.
      </Callout>

      <Grid columns={{4}} gap={{12}}>
        <Stat label="Scorable minutes" value={{String(N)}} />
        <Stat label="RMSE (return)" value={{RMSE.toExponential(3)}} />
        <Stat
          label="Directional accuracy"
          value={{`${{(DIR_ACC * 100).toFixed(1)}}%`}}
          tone="success"
        />
        <Stat
          label="Latest pred. midquote"
          value={{LATEST.pred_mid.toFixed(2)}}
          tone={{LATEST.pred_ret < 0 ? "danger" : "success"}}
        />
      </Grid>

      <Card>
        <CardHeader
          title="Midquote path"
          subtitle="Last midquote vs predicted and realized next midquote"
        />
        <CardBody>
          <LineChart
            categories={{PRICE_CATEGORIES}}
            series={{[
              {{ name: "midquote_last", data: PRICE_MID }},
              {{ name: "pred_next_midquote", data: PRICE_PRED, tone: "info" }},
              {{ name: "actual_next_midquote", data: PRICE_ACTUAL, tone: "success" }},
            ]}}
            height={{280}}
            beginAtZero={{false}}
          />
          <Text tone="secondary" size="small" style={{{{ marginTop: 8 }}}}>
            X-axis: time (ET, downsampled) · Y-axis: price (USD)
          </Text>
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Next-minute return"
          subtitle="Predicted vs actual midquote return"
        />
        <CardBody>
          <LineChart
            categories={{RET_CATEGORIES}}
            series={{[
              {{ name: "pred return (%)", data: RET_PRED, tone: "info" }},
              {{ name: "actual return (%)", data: RET_ACTUAL, tone: "neutral" }},
            ]}}
            height={{260}}
            beginAtZero={{false}}
            valueSuffix="%"
            referenceLines={{[{{ value: 0, label: "0" }}]}}
          />
          <Text tone="secondary" size="small" style={{{{ marginTop: 8 }}}}>
            X-axis: time (ET, downsampled) · Y-axis: return (%)
          </Text>
        </CardBody>
      </Card>

      <Card>
        <CardHeader
          title="Directional accuracy by hour"
          subtitle="Sign match on non-zero realized moves"
        />
        <CardBody>
          <BarChart
            categories={{HOUR_CATEGORIES}}
            series={{[{{ name: "Directional accuracy (%)", data: HOUR_DIR_ACC, tone: "info" }}]}}
            height={{220}}
            yMin={{0}}
            yMax={{100}}
            valueSuffix="%"
            referenceLines={{[{{ value: 50, label: "50%" }}]}}
          />
          <Text tone="secondary" size="small" style={{{{ marginTop: 8 }}}}>
            X-axis: hour (ET) · Y-axis: accuracy (%)
          </Text>
        </CardBody>
      </Card>

      <Divider />
      <Row gap={{16}} style={{{{ flexWrap: "wrap" }}}}>
        <Text tone="secondary" size="small">
          Latest minute {{LATEST.time}}: mid={{LATEST.mid.toFixed(2)}} → pred return{{" "}}
          {{(LATEST.pred_ret * 100).toFixed(3)}}% → pred mid={{LATEST.pred_mid.toFixed(2)}}
        </Text>
        <Text tone="secondary" size="small">MSE={{MSE.toExponential(3)}}</Text>
      </Row>
      <Text tone="secondary" size="small">
        Static PNG: results/predictions/SPCX_predictions_2026-08-04.png
      </Text>
    </Stack>
  );
}}
"""
    CANVAS.parent.mkdir(parents=True, exist_ok=True)
    CANVAS.write_text(tsx, encoding="utf-8")
    print(f"Saved canvas -> {CANVAS}")


if __name__ == "__main__":
    main()
