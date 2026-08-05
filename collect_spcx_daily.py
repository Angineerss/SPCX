"""Collect SPCX (SpaceX) daily OHLCV bars via Yahoo Finance."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKER = "SPCX"
DEFAULT_OUT = Path("data") / "SPCX_daily.csv"


def fetch_daily(ticker: str, start: str | None, end: str | None) -> pd.DataFrame:
    kwargs: dict = {
        "interval": "1d",
        "auto_adjust": False,
        "actions": False,
    }
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = "max"
    if end:
        kwargs["end"] = end

    df = yf.Ticker(ticker).history(**kwargs)
    if df.empty:
        raise RuntimeError(f"No daily data returned for {ticker}. Check the ticker symbol.")

    df = df.reset_index()
    # Normalize timezone-aware dates to plain calendar dates
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None).dt.normalize()
    df = df.rename(columns={date_col: "Date"})

    keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
    df[price_cols] = df[price_cols].round(4)
    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].astype("int64")
    df.insert(0, "Ticker", ticker)
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect SPCX daily OHLCV data")
    parser.add_argument("--ticker", default=TICKER, help="Yahoo Finance ticker (default: SPCX)")
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD (default: max available)")
    parser.add_argument("--end", default=None, help="End date YYYY-MM-DD (exclusive on Yahoo side)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output CSV path")
    args = parser.parse_args()

    df = fetch_daily(args.ticker, args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Saved {len(df)} rows -> {args.out.resolve()}")
    print(f"Range: {df['Date'].min().date()} ~ {df['Date'].max().date()}")
    print(df.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
