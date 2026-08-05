"""
Build 1-minute Level-1 features for SPCX from Alpaca trades and quotes.

Uses market-microstructure quantities (midquote, quoted spread, depth imbalance,
trade VWAP, etc.), then forms a next-minute midquote-return target for supervised learning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ET = "America/New_York"


def _to_et_minute(ts: pd.Series) -> pd.Series:
    s = pd.to_datetime(ts, utc=True, format="ISO8601")
    return s.dt.tz_convert(ET).dt.floor("min")


def aggregate_trades(path: Path) -> pd.DataFrame:
    trades = pd.read_csv(path, usecols=["timestamp", "price", "size"])
    trades["minute"] = _to_et_minute(trades["timestamp"])
    trades["notional"] = trades["price"] * trades["size"]

    g = trades.groupby("minute", sort=True)
    out = pd.DataFrame(
        {
            "trade_count": g.size(),
            "trade_volume": g["size"].sum(),
            "trade_vwap": g["notional"].sum() / g["size"].sum(),
            "trade_price_last": g["price"].last(),
            "trade_price_first": g["price"].first(),
            "trade_price_high": g["price"].max(),
            "trade_price_low": g["price"].min(),
        }
    )
    out["trade_range"] = (out["trade_price_high"] - out["trade_price_low"]) / out["trade_vwap"]
    out["trade_return"] = out["trade_price_last"].pct_change()
    return out


def aggregate_quotes(path: Path) -> pd.DataFrame:
    quotes = pd.read_csv(
        path,
        usecols=["timestamp", "bid_price", "bid_size", "ask_price", "ask_size"],
    )
    quotes["minute"] = _to_et_minute(quotes["timestamp"])
    quotes["midquote"] = (quotes["bid_price"] + quotes["ask_price"]) / 2.0
    quotes["quoted_spread"] = quotes["ask_price"] - quotes["bid_price"]
    quotes["relative_spread"] = quotes["quoted_spread"] / quotes["midquote"]
    depth = quotes["bid_size"] + quotes["ask_size"]
    quotes["depth_imbalance"] = np.where(
        depth > 0,
        (quotes["bid_size"] - quotes["ask_size"]) / depth,
        np.nan,
    )

    g = quotes.groupby("minute", sort=True)
    out = pd.DataFrame(
        {
            "quote_count": g.size(),
            "midquote_last": g["midquote"].last(),
            "midquote_first": g["midquote"].first(),
            "midquote_mean": g["midquote"].mean(),
            "quoted_spread_mean": g["quoted_spread"].mean(),
            "relative_spread_mean": g["relative_spread"].mean(),
            "depth_imbalance_mean": g["depth_imbalance"].mean(),
            "depth_imbalance_last": g["depth_imbalance"].last(),
            "bid_size_last": g["bid_size"].last(),
            "ask_size_last": g["ask_size"].last(),
        }
    )
    out["midquote_return"] = out["midquote_last"].pct_change()
    out["midquote_range"] = (g["midquote"].max() - g["midquote"].min()) / out["midquote_mean"]
    return out


def add_lags(df: pd.DataFrame, cols: list[str], lags: list[int]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        for lag in lags:
            out[f"{col}_lag{lag}"] = out[col].shift(lag)
    return out


def build_feature_matrix(
    trades_path: Path,
    quotes_path: Path,
    session_filter: str = "rth",
) -> pd.DataFrame:
    trades = aggregate_trades(trades_path)
    quotes = aggregate_quotes(quotes_path)
    df = quotes.join(trades, how="outer").sort_index()

    minutes = df.index
    tod = minutes.time
    if session_filter == "rth":
        mask = (tod >= pd.Timestamp("09:30").time()) & (tod <= pd.Timestamp("15:59").time())
    elif session_filter == "premarket":
        mask = (tod >= pd.Timestamp("04:00").time()) & (tod < pd.Timestamp("09:30").time())
    elif session_filter == "afterhours":
        mask = (tod >= pd.Timestamp("16:00").time()) & (tod < pd.Timestamp("20:00").time())
    elif session_filter == "extended":
        mask = (tod >= pd.Timestamp("04:00").time()) & (tod < pd.Timestamp("20:00").time())
    else:
        raise ValueError(f"Unsupported session_filter: {session_filter}")
    df = df.loc[mask].copy()

    lag_base = [
        "midquote_return",
        "trade_return",
        "trade_volume",
        "trade_count",
        "quote_count",
        "relative_spread_mean",
        "depth_imbalance_mean",
        "depth_imbalance_last",
        "quoted_spread_mean",
        "trade_range",
        "midquote_range",
    ]
    for c in lag_base:
        if c not in df.columns:
            df[c] = np.nan

    df = add_lags(df, lag_base, lags=[1, 2, 3, 5])

    # Rolling realized-vol proxy from midquote returns (past only)
    df["realized_vol_5"] = df["midquote_return"].rolling(5).std()
    df["realized_vol_15"] = df["midquote_return"].rolling(15).std()
    df["volume_ma_ratio_5"] = df["trade_volume"] / df["trade_volume"].rolling(5).mean()

    # Supervised target: next-minute midquote return
    df["target_next_midquote_return"] = df["midquote_return"].shift(-1)
    df["session_date"] = df.index.tz_convert(ET).date

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 1-minute SPCX Level-1 feature matrix")
    parser.add_argument(
        "--trades",
        type=Path,
        default=Path("data/alpaca_l1/SPCX_trades_2026-07-28_2026-08-04.csv"),
    )
    parser.add_argument(
        "--quotes",
        type=Path,
        default=Path("data/alpaca_l1/SPCX_quotes_2026-07-28_2026-08-04.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/SPCX_minute_features.csv"),
    )
    args = parser.parse_args()

    df = build_feature_matrix(args.trades, args.quotes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = df.reset_index().rename(columns={"minute": "timestamp"})
    out.to_csv(args.out, index=False)

    dates = sorted(df["session_date"].unique())
    usable = df.dropna(subset=["target_next_midquote_return"])
    print(f"Saved {len(out):,} minute rows -> {args.out.resolve()}")
    print(f"Sessions: {dates[0]} .. {dates[-1]} ({len(dates)} days)")
    print(f"Rows with target: {len(usable):,}")
    print(f"Feature columns: {usable.shape[1]}")


if __name__ == "__main__":
    main()
