"""
Data Ingestion Module
─────────────────────
Fetches intraday OHLCV and daily VIX data from yfinance.
All intraday data is normalised to US/Eastern and filtered to regular
trading hours (09:30–16:00) before being returned.
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataIngestion:
    def __init__(self, config):
        self.config = config

    # ──────────────────────────────────────────────────────────────────────────
    def fetch_intraday(self, symbol: str) -> pd.DataFrame:
        """
        Return a clean OHLCV DataFrame at self.config.interval resolution.
        yfinance caps 5-minute data at ~59 days; request accordingly.
        """
        end = datetime.now()
        start = end - timedelta(days=self.config.lookback_days)

        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval=self.config.interval,
            auto_adjust=True,
            prepost=False,
        )

        if df.empty:
            raise ValueError(f"yfinance returned no data for {symbol}")

        df.columns = [c.lower() for c in df.columns]
        df = df[["open", "high", "low", "close", "volume"]].copy()

        # Normalise to US/Eastern and keep regular trading hours only
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df.index = df.index.tz_convert("America/New_York")
        df = df.between_time("09:30", "16:00")

        # Drop bars with zero volume (pre-market artefacts that slip through)
        df = df[df["volume"] > 0].copy()

        logger.info(
            f"{symbol}: {len(df)} bars  "
            f"{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}"
        )
        return df

    # ──────────────────────────────────────────────────────────────────────────
    def fetch_vix_daily(self, days: int = 300) -> pd.Series:
        """
        Return a daily VIX close Series indexed by date (timezone-naive).
        Used to build the backtestable regime mask.
        """
        end = datetime.now()
        start = end - timedelta(days=days + 15)

        raw = yf.download(
            "^VIX", start=start, end=end, interval="1d",
            progress=False, auto_adjust=True,
        )
        # yfinance ≥0.2 may return MultiIndex columns for single ticker
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)

        series = raw["Close"].rename("vix").dropna()
        # Normalise index to timezone-naive date for easy daily lookup
        series.index = pd.to_datetime(series.index).normalize().tz_localize(None)
        return series

    # ──────────────────────────────────────────────────────────────────────────
    def fetch_multiple(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                data[sym] = self.fetch_intraday(sym)
            except Exception as exc:
                logger.warning(f"Skipping {sym}: {exc}")
        return data
