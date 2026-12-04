"""
Signal Generator Module
────────────────────────
Combines three alpha factors into a single position signal:
  1. Statistical mean reversion  — Z-score + Bollinger %B
  2. Institutional flow anchor   — price vs. intraday VWAP
  3. Volume confirmation         — vol_score > threshold

Output column 'signal': +1 = long, -1 = short, 0 = flat.

State machine guarantees:
  • No simultaneous long/short flip (must pass through flat first).
  • All positions forced flat after eod_flatten_time.
  • Optional daily regime mask zeros out signals on high-VIX days.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SignalGenerator:
    def __init__(self, config):
        self.cfg = config

    # ──────────────────────────────────────────────────────────────────────────
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute raw entry/exit booleans then run through state machine.
        Returns df with additional columns: signal, long_entry, short_entry.
        """
        c = self.cfg
        out = df.copy()

        close = df["close"]
        vwap = df["vwap"]
        zscore = df["zscore"]
        bb_pct = df["bb_pct"]
        vol_score = df["vol_score"]
        rsi = df["rsi"]
        adx_col = df["adx"]

        # ── Entry conditions ───────────────────────────────────────────────────
        # ADX < adx_max gates ALL entries: only trade in ranging/choppy markets.
        # Mean reversion systematically fails in strong trends (ADX > 25).
        ranging = adx_col < c.adx_max

        # LONG: price statistically cheap, below VWAP (expect reversion upward),
        #       near lower BB, RSI not overbought, volume spike confirms, not trending
        long_entry = (
            ranging
            & (zscore < -c.zscore_entry)
            & (close < vwap)
            & (bb_pct < 0.15)
            & (rsi < c.rsi_long_max)
            & (vol_score > c.vol_score_min)
        )

        # SHORT: mirror image — price statistically rich, above VWAP
        short_entry = (
            ranging
            & (zscore > c.zscore_entry)
            & (close > vwap)
            & (bb_pct > 0.85)
            & (rsi > c.rsi_short_min)
            & (vol_score > c.vol_score_min)
        )

        # ── Exit conditions ───────────────────────────────────────────────────
        # Exit when z-score mean-reverts toward zero or price crosses VWAP
        long_exit = (zscore > -c.zscore_exit) | (close >= vwap) | (bb_pct > 0.50)
        short_exit = (zscore < c.zscore_exit) | (close <= vwap) | (bb_pct < 0.50)

        # ── State machine ─────────────────────────────────────────────────────
        raw_signal = pd.Series(0, index=df.index, dtype=np.int8)
        raw_signal[long_entry] = 1
        raw_signal[short_entry] = -1

        signal = self._state_machine(raw_signal, long_exit, short_exit)

        out["signal"] = signal
        out["long_entry"] = long_entry.astype(np.int8)
        out["short_entry"] = short_entry.astype(np.int8)

        logger.debug(
            "Signal counts — long: %d  short: %d  flat: %d",
            (signal == 1).sum(), (signal == -1).sum(), (signal == 0).sum(),
        )
        return out

    # ──────────────────────────────────────────────────────────────────────────
    def _state_machine(
        self,
        raw: pd.Series,
        long_exit: pd.Series,
        short_exit: pd.Series,
    ) -> pd.Series:
        """
        Convert instantaneous raw signals into a persistent position array.
        Loop is unavoidable here — each bar's state depends on the previous bar.
        For 59 days of 5-minute bars (~23 k rows) this runs in < 0.1 s.
        """
        n = len(raw)
        position = np.zeros(n, dtype=np.int8)
        current = 0

        for i in range(n):
            if current == 0:
                if raw.iloc[i] == 1:
                    current = 1
                elif raw.iloc[i] == -1:
                    current = -1
            elif current == 1:
                if long_exit.iloc[i]:
                    current = 0
            else:  # current == -1
                if short_exit.iloc[i]:
                    current = 0
            position[i] = current

        return pd.Series(position, index=raw.index, dtype=np.int8, name="signal")

    # ──────────────────────────────────────────────────────────────────────────
    def apply_regime_mask(
        self, df: pd.DataFrame, regime_mask: pd.Series
    ) -> pd.DataFrame:
        """
        Zero out signals on days the regime filter says are unfavourable.
        regime_mask: boolean Series indexed by timezone-naive date.
        """
        out = df.copy()
        if regime_mask is None or regime_mask.empty:
            return out

        # Map each intraday bar's date to the daily regime boolean
        bar_dates = out.index.normalize().tz_localize(None)
        daily_ok = bar_dates.map(
            lambda d: bool(regime_mask.get(pd.Timestamp(d), True))
        )
        out.loc[~daily_ok, "signal"] = 0
        return out

    # ──────────────────────────────────────────────────────────────────────────
    def force_flat_eod(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Intraday day-trading rule: no overnight positions.
        Any signal after eod_flatten_time is set to 0.
        """
        out = df.copy()
        eod = pd.Timestamp(self.cfg.eod_flatten_time).time()
        out.loc[out.index.time >= eod, "signal"] = 0
        return out
