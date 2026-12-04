"""
Technical Indicators Module
────────────────────────────
All functions are vectorised pandas / numpy operations.
Input: DataFrame with columns [open, high, low, close, volume].
Output: same DataFrame enriched with indicator columns.
"""
import numpy as np
import pandas as pd


# ── Bollinger Bands ───────────────────────────────────────────────────────────

def bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    sma = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=0)
    upper = sma + num_std * std
    lower = sma - num_std * std
    bandwidth = (upper - lower) / sma.replace(0, np.nan)
    # %B: 0 = at lower band, 1 = at upper band
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {"bb_mid": sma, "bb_upper": upper, "bb_lower": lower,
         "bb_width": bandwidth, "bb_pct": pct_b},
        index=close.index,
    )


# ── Z-Score ───────────────────────────────────────────────────────────────────

def zscore(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling z-score of price relative to its own recent mean/std."""
    mu = close.rolling(window, min_periods=window).mean()
    sigma = close.rolling(window, min_periods=window).std(ddof=0)
    return ((close - mu) / sigma.replace(0, np.nan)).rename("zscore")


# ── VWAP (resets daily) ───────────────────────────────────────────────────────

def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Intraday VWAP that resets at the start of each trading day.
    Formula: cumsum(typical_price × volume) / cumsum(volume)
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]

    # Group by calendar date to reset the cumulative sum each morning
    date_key = df.index.normalize()  # DatetimeIndex of dates
    cum_pv = pv.groupby(date_key).cumsum()
    cum_vol = df["volume"].groupby(date_key).cumsum()

    return (cum_pv / cum_vol.replace(0, np.nan)).rename("vwap")


def vwap_deviation(close: pd.Series, vwap_series: pd.Series) -> pd.Series:
    """Price distance from VWAP expressed as a percentage."""
    return ((close - vwap_series) / vwap_series.replace(0, np.nan) * 100).rename("vwap_dev")


# ── ATR (Wilder smoothing) ────────────────────────────────────────────────────

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Average True Range using Wilder's exponential smoothing (alpha = 1/window).
    True Range = max(H-L, |H-prev_C|, |L-prev_C|)
    """
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat(
        [h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False).mean().rename("atr")


# ── RSI ───────────────────────────────────────────────────────────────────────

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).rename("rsi")


# ── ADX (Average Directional Index — trend strength, not direction) ───────────

def adx(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    ADX measures trend strength on a 0–100 scale:
      < 25 = weak/ranging market  → mean reversion strategies work well
      > 25 = strong trend          → mean reversion strategies fail
    Uses Wilder's EMA smoothing, same as ATR.
    """
    h, l, c = df["high"], df["low"], df["close"]
    prev_h, prev_l, prev_c = h.shift(1), l.shift(1), c.shift(1)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    up_move   = h - prev_h
    down_move = prev_l - l
    plus_dm  = pd.Series(np.where((up_move > down_move) & (up_move > 0),   up_move,   0.0), index=h.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=h.index)

    alpha = 1.0 / window
    tr_s     = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm(alpha=alpha, adjust=False).mean()  / tr_s.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / tr_s.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False).mean().rename("adx")


# ── Trend EMA ─────────────────────────────────────────────────────────────────

def trend_ema(close: pd.Series, window: int = 50) -> pd.Series:
    """Slow EMA used as a macro trend anchor on the price chart."""
    return close.ewm(span=window, adjust=False).mean().rename("trend_ema")


# ── Volume Score ──────────────────────────────────────────────────────────────

def volume_score(volume: pd.Series, window: int = 20) -> pd.Series:
    """Ratio of current bar volume to its rolling average. Values > 1.5 signal institutional activity."""
    vol_ma = volume.rolling(window, min_periods=window).mean()
    return (volume / vol_ma.replace(0, np.nan)).rename("vol_score")


# ── Master builder ────────────────────────────────────────────────────────────

def compute_all(df: pd.DataFrame, config) -> pd.DataFrame:
    """Enrich a raw OHLCV DataFrame with all strategy indicators."""
    out = df.copy()

    bb = bollinger_bands(df["close"], config.bb_window, config.bb_std)
    out = pd.concat([out, bb], axis=1)

    out["zscore"] = zscore(df["close"], config.zscore_window)
    out["vwap"] = vwap(df)
    out["vwap_dev"] = vwap_deviation(df["close"], out["vwap"])
    out["atr"] = atr(df, config.atr_window)
    out["rsi"] = rsi(df["close"], config.rsi_window)
    out["vol_score"] = volume_score(df["volume"], config.vol_ma_window)
    out["adx"] = adx(df, config.adx_window)
    out["trend_ema"] = trend_ema(df["close"], config.trend_ema_window)

    return out
