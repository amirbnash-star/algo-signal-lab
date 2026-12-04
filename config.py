from dataclasses import dataclass, field
from typing import List


@dataclass
class TradingConfig:
    # ── Universe ──────────────────────────────────────────────────────────────
    symbols: List[str] = field(default_factory=lambda: ["SPY"])

    # ── Data ──────────────────────────────────────────────────────────────────
    interval: str = "5m"      # yfinance interval; 5m data capped at ~59 days
    lookback_days: int = 59

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bb_window: int = 20
    bb_std: float = 2.0

    # ── Z-Score (mean-reversion entry/exit thresholds) ────────────────────────
    zscore_window: int = 20
    zscore_entry: float = 2.5    # |z| > this to open a position (2.5σ = fewer, cleaner trades)
    zscore_exit: float = 0.5     # |z| < this to close a position

    # ── ATR (stop-loss sizing) ────────────────────────────────────────────────
    atr_window: int = 14
    atr_stop_mult: float = 2.5   # stop = entry ± mult * ATR (wider = more room to breathe)

    # ── Volume confirmation ───────────────────────────────────────────────────
    vol_ma_window: int = 20
    vol_score_min: float = 1.2   # require at least 1.2× average volume on entry

    # ── RSI confirmation ──────────────────────────────────────────────────────
    rsi_window: int = 14
    rsi_long_max: float = 45.0   # only buy when RSI < this (not already overbought)
    rsi_short_min: float = 55.0  # only short when RSI > this

    # ── ADX trend filter (prevents mean-reversion trades in trending markets) ──
    adx_window: int = 14
    adx_max: float = 25.0        # only trade when ADX < this (low = ranging/choppy)

    # ── Trend EMA (visual anchor & optional slope filter) ─────────────────────
    trend_ema_window: int = 50

    # ── Regime filter ─────────────────────────────────────────────────────────
    vix_threshold: float = 25.0  # hard rule: no trading above this VIX level

    # ── Risk / position sizing ────────────────────────────────────────────────
    account_equity: float = 100_000.0
    risk_per_trade: float = 0.01    # fraction of equity to risk per trade (1%)
    max_position_pct: float = 0.10  # cap position at 10% of equity

    # ── Backtest transaction costs ────────────────────────────────────────────
    commission_rate: float = 0.001   # 0.10% per side (entry or exit)
    slippage_rate: float = 0.0005    # 0.05% per side (adverse)

    # ── Intraday EOD flatten ──────────────────────────────────────────────────
    eod_flatten_time: str = "15:30"  # force flat after this time (ET)
