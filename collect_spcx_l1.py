"""
Collect SPCX Level-1 market data from Alpaca.

Level-1 market data:
  - trades: executed transactions (price and size)
  - quotes: best bid and best ask (top of book), not full depth (Level-2/3)

Free Alpaca Basic plan uses the IEX feed (single-exchange BBO and prints).
Historical SIP may be available when the end timestamp is at least 15 minutes old;
use --feed sip only if your account entitlements allow it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockQuotesRequest, StockTradesRequest
from dotenv import load_dotenv

TICKER = "SPCX"
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

TRADE_COLS = [
    "symbol",
    "timestamp",
    "price",
    "size",
    "exchange",
    "conditions",
    "tape",
    "id",
]
QUOTE_COLS = [
    "symbol",
    "timestamp",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "bid_exchange",
    "ask_exchange",
    "conditions",
    "tape",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def _load_credentials() -> tuple[str, str]:
    load_dotenv(override=True)
    key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError(
            "Missing Alpaca credentials. Set ALPACA_API_KEY and ALPACA_SECRET_KEY "
            "in a .env file (see .env.example)."
        )
    return key.strip(), secret.strip()


def _parse_et_window(day: str, session: str) -> tuple[datetime, datetime]:
    """
    Session windows in America/New_York, returned as UTC-aware datetimes.

    - rth: regular trading hours 09:30–16:00
    - premarket: 04:00–09:30
    - afterhours: 16:00–20:00
    - extended: 04:00–20:00 (pre + rth + after)
    """
    d = datetime.strptime(day, "%Y-%m-%d").date()
    windows = {
        "rth": ((9, 30), (16, 0)),
        "premarket": ((4, 0), (9, 30)),
        "afterhours": ((16, 0), (20, 0)),
        "extended": ((4, 0), (20, 0)),
    }
    if session not in windows:
        raise ValueError(f"Unsupported session: {session}. Use {sorted(windows)}")
    (sh, sm), (eh, em) = windows[session]
    start = datetime(d.year, d.month, d.day, sh, sm, tzinfo=ET).astimezone(UTC)
    end = datetime(d.year, d.month, d.day, eh, em, tzinfo=ET).astimezone(UTC)
    return start, end


def _parse_et_day(day: str) -> tuple[datetime, datetime]:
    """Backward-compatible alias for regular trading hours. """
    return _parse_et_window(day, "rth")


def _feed(name: str) -> DataFeed:
    mapping = {
        "iex": DataFeed.IEX,
        "sip": DataFeed.SIP,
        "delayed_sip": DataFeed.DELAYED_SIP,
    }
    try:
        return mapping[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported feed: {name}. Use iex|sip|delayed_sip.") from exc


def _join_conditions(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return value


def _normalize_trades(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=TRADE_COLS)
    out = df.reset_index()
    if "symbol" not in out.columns:
        out.insert(0, "symbol", symbol)
    for col in TRADE_COLS:
        if col not in out.columns:
            out[col] = pd.NA
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["conditions"] = out["conditions"].map(_join_conditions)
    return out[TRADE_COLS].sort_values(["timestamp", "id"]).drop_duplicates().reset_index(drop=True)


def _normalize_quotes(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=QUOTE_COLS)
    out = df.reset_index()
    if "symbol" not in out.columns:
        out.insert(0, "symbol", symbol)
    for col in QUOTE_COLS:
        if col not in out.columns:
            out[col] = pd.NA
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["conditions"] = out["conditions"].map(_join_conditions)
    return out[QUOTE_COLS].sort_values("timestamp").drop_duplicates().reset_index(drop=True)


def _iter_windows(start: datetime, end: datetime, minutes: int) -> list[tuple[datetime, datetime]]:
    windows: list[tuple[datetime, datetime]] = []
    cur = start
    step = timedelta(minutes=minutes)
    while cur < end:
        nxt = min(cur + step, end)
        windows.append((cur, nxt))
        cur = nxt
    return windows


def _fetch_trades_window(
    client: StockHistoricalDataClient,
    symbol: str,
    start: datetime,
    end: datetime,
    feed: DataFeed,
) -> pd.DataFrame:
    req = StockTradesRequest(
        symbol_or_symbols=symbol,
        start=start,
        end=end,
        feed=feed,
    )
    result = client.get_stock_trades(req)
    df = result.df if hasattr(result, "df") else pd.DataFrame()
    return df if df is not None else pd.DataFrame()


def _fetch_quotes_window(
    client: StockHistoricalDataClient,
    symbol: str,
    start: datetime,
    end: datetime,
    feed: DataFeed,
) -> pd.DataFrame:
    req = StockQuotesRequest(
        symbol_or_symbols=symbol,
        start=start,
        end=end,
        feed=feed,
    )
    result = client.get_stock_quotes(req)
    df = result.df if hasattr(result, "df") else pd.DataFrame()
    return df if df is not None else pd.DataFrame()


def fetch_trades_day(
    client: StockHistoricalDataClient,
    symbol: str,
    day: str,
    feed: DataFeed,
    chunk_minutes: int,
    sleep_s: float,
    session: str = "rth",
) -> pd.DataFrame:
    start, end = _parse_et_window(day, session)
    frames: list[pd.DataFrame] = []
    for w_start, w_end in _iter_windows(start, end, chunk_minutes):
        df = _fetch_trades_window(client, symbol, w_start, w_end, feed)
        if df is not None and not df.empty:
            frames.append(df)
        time.sleep(sleep_s)
    if not frames:
        return _normalize_trades(pd.DataFrame(), symbol)
    return _normalize_trades(pd.concat(frames), symbol)


def fetch_quotes_day(
    client: StockHistoricalDataClient,
    symbol: str,
    day: str,
    feed: DataFeed,
    chunk_minutes: int,
    sleep_s: float,
    session: str = "rth",
) -> pd.DataFrame:
    start, end = _parse_et_window(day, session)
    frames: list[pd.DataFrame] = []
    for w_start, w_end in _iter_windows(start, end, chunk_minutes):
        df = _fetch_quotes_window(client, symbol, w_start, w_end, feed)
        if df is not None and not df.empty:
            frames.append(df)
        time.sleep(sleep_s)
    if not frames:
        return _normalize_quotes(pd.DataFrame(), symbol)
    return _normalize_quotes(pd.concat(frames), symbol)


def daterange(start_day: str, end_day: str) -> list[str]:
    start = datetime.strptime(start_day, "%Y-%m-%d").date()
    end = datetime.strptime(end_day, "%Y-%m-%d").date()
    if end < start:
        raise ValueError("end date must be on or after start date")
    days: list[str] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SPCX Level-1 trades and quotes from Alpaca"
    )
    parser.add_argument("--symbol", default=TICKER)
    parser.add_argument("--start", required=True, help="Start date YYYY-MM-DD (ET session)")
    parser.add_argument("--end", required=True, help="End date YYYY-MM-DD (ET session, inclusive)")
    parser.add_argument(
        "--feed",
        default="iex",
        choices=["iex", "sip", "delayed_sip"],
        help="Market data feed (default: iex for free Basic)",
    )
    parser.add_argument(
        "--session",
        default="rth",
        choices=["rth", "premarket", "afterhours", "extended"],
        help="Time window: rth 09:30-16:00, premarket 04:00-09:30, "
        "afterhours 16:00-20:00, extended 04:00-20:00",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=int,
        default=15,
        help="Session split size to stay under Alpaca 10k-row page cap",
    )
    parser.add_argument("--sleep", type=float, default=0.2, help="Pause between chunks (seconds)")
    parser.add_argument(
        "--kind",
        default="both",
        choices=["trades", "quotes", "both"],
        help="Level-1 series to download",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data") / "alpaca_l1")
    args = parser.parse_args()

    key, secret = _load_credentials()
    client = StockHistoricalDataClient(key, secret)
    feed = _feed(args.feed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trade_frames: list[pd.DataFrame] = []
    quote_frames: list[pd.DataFrame] = []

    days = daterange(args.start, args.end)
    log(
        f"Collecting {args.symbol} Level-1 via {args.feed} "
        f"session={args.session} for {len(days)} day(s)"
    )

    for day in days:
        log(f"[{day}] session={args.session}")
        if args.kind in ("trades", "both"):
            trades = fetch_trades_day(
                client,
                args.symbol,
                day,
                feed,
                args.chunk_minutes,
                args.sleep,
                session=args.session,
            )
            log(f"  trades: {len(trades):,}")
            if not trades.empty:
                trades.to_csv(
                    args.out_dir / f"{args.symbol}_trades_{args.session}_{day}.csv",
                    index=False,
                )
                trade_frames.append(trades)
        if args.kind in ("quotes", "both"):
            quotes = fetch_quotes_day(
                client,
                args.symbol,
                day,
                feed,
                args.chunk_minutes,
                args.sleep,
                session=args.session,
            )
            log(f"  quotes: {len(quotes):,}")
            if not quotes.empty:
                quotes.to_csv(
                    args.out_dir / f"{args.symbol}_quotes_{args.session}_{day}.csv",
                    index=False,
                )
                quote_frames.append(quotes)

    if trade_frames:
        all_trades = pd.concat(trade_frames, ignore_index=True)
        out = args.out_dir / f"{args.symbol}_trades_{args.session}_{args.start}_{args.end}.csv"
        all_trades.to_csv(out, index=False)
        log(f"Saved trades -> {out.resolve()} ({len(all_trades):,} rows)")
    if quote_frames:
        all_quotes = pd.concat(quote_frames, ignore_index=True)
        out = args.out_dir / f"{args.symbol}_quotes_{args.session}_{args.start}_{args.end}.csv"
        all_quotes.to_csv(out, index=False)
        log(f"Saved quotes -> {out.resolve()} ({len(all_quotes):,} rows)")

    if not trade_frames and not quote_frames:
        raise RuntimeError(
            "No Level-1 rows returned. Check symbol coverage, date range, "
            "session window, and feed entitlements "
            "(extended hours often need SIP; IEX may be sparse)."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
