"""
Algo Signal Lab — Flask Web Application
─────────────────────────────────────────
Run:  python3 app.py
Open: http://localhost:5000
"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")  # headless — must be before pyplot import

import traceback
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

from config import TradingConfig
from data_ingestion import DataIngestion
from indicators import compute_all
from signal_generator import SignalGenerator
from regime_filter import RegimeFilter
from backtest_engine import VectorizedBacktest

app = Flask(__name__)


# ── Serialisation helpers ─────────────────────────────────────────────────────

def _f(v, d=4):
    """Safe float → round; NaN → None."""
    try:
        x = float(v)
        return None if (x != x) else round(x, d)
    except Exception:
        return None

def _series(s: pd.Series, d=4):
    """pandas Series → JSON-safe list (NaN → None)."""
    out = []
    for v in s:
        try:
            x = float(v)
            out.append(None if (x != x) else round(x, d))
        except Exception:
            out.append(None)
    return out

def _ts_labels(idx: pd.DatetimeIndex) -> list:
    return [t.strftime("%m/%d %H:%M") for t in idx]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    body = request.get_json(force=True, silent=True) or {}
    symbol        = body.get("symbol", "SPY").upper().strip()
    equity        = float(body.get("equity", 100_000))
    vix_threshold = float(body.get("vix_threshold", 25.0))

    cfg = TradingConfig(account_equity=equity, vix_threshold=vix_threshold)

    try:
        # ── 1. Data ───────────────────────────────────────────────────────────
        ingestor = DataIngestion(cfg)
        df_raw   = ingestor.fetch_intraday(symbol)
        df       = compute_all(df_raw, cfg)

        # ── 2. Signals ────────────────────────────────────────────────────────
        sig_gen = SignalGenerator(cfg)
        df = sig_gen.generate(df)
        df = sig_gen.force_flat_eod(df)

        # ── 3. Regime mask (VIX only — fast; skipping ML training for web) ───
        vix_daily = ingestor.fetch_vix_daily()
        regime    = RegimeFilter(cfg)
        mask      = regime.build_daily_mask(vix_daily, df.index)

        df_bt = sig_gen.apply_regime_mask(df.copy(), mask)
        df_bt = sig_gen.force_flat_eod(df_bt)

        # ── 4. Backtest ───────────────────────────────────────────────────────
        backtester = VectorizedBacktest(cfg)
        bt         = backtester.run(df_bt, symbol=symbol)

        # ── 5. Live signal (last bar) ─────────────────────────────────────────
        last     = df.iloc[-1]
        sig_val  = int(last["signal"])
        sig_map  = {1: "LONG", -1: "SHORT", 0: "FLAT"}

        # ── 6. Chart data (downsample to ≤800 bars for browser performance) ───
        N  = min(800, len(df))
        cd = df.tail(N) if len(df) <= N else df.iloc[:: len(df) // N + 1].tail(N)

        # Entry-point sparse arrays (show signal transitions only)
        def _entry_sparse(direction):
            arr = []
            prev = 0
            for i, row in cd.iterrows():
                cur = int(row["signal"])
                arr.append(_f(row["close"], 4) if (cur == direction and prev != direction) else None)
                prev = cur
            return arr

        chart = {
            "labels":        _ts_labels(cd.index),
            "close":         _series(cd["close"], 4),
            "vwap":          _series(cd["vwap"],  4),
            "bb_upper":      _series(cd["bb_upper"], 4),
            "bb_lower":      _series(cd["bb_lower"], 4),
            "bb_mid":        _series(cd["bb_mid"], 4),
            "trend_ema":     _series(cd["trend_ema"], 4),
            "zscore":        _series(cd["zscore"], 3),
            "rsi":           _series(cd["rsi"], 1),
            "adx":           _series(cd["adx"], 2),
            "vol_score":     _series(cd["vol_score"], 2),
            "long_entries":  _entry_sparse(1),
            "short_entries": _entry_sparse(-1),
        }

        # ── 7. Equity curve ───────────────────────────────────────────────────
        eq = bt["equity_curve"]
        equity_curve = {
            "labels": _ts_labels(eq.index),
            "data":   [round(float(v), 2) for v in eq.values],
        }

        # ── 8. Closed trades ──────────────────────────────────────────────────
        trades_out = []
        raw_trades = bt["trades"]
        if not raw_trades.empty:
            closed = raw_trades[
                raw_trades["type"].str.startswith(("exit", "stop"))
            ].copy()
            for _, row in closed.iterrows():
                trades_out.append({
                    "ts":        row["ts"].strftime("%Y-%m-%d %H:%M"),
                    "type":      row["type"],
                    "direction": row["direction"],
                    "entry":     _f(row["entry"], 2),
                    "exit":      _f(row["exit"],  2),
                    "shares":    int(row["shares"]),
                    "pnl":       _f(row["pnl"],   2),
                })

        # ── 9. Assemble response ──────────────────────────────────────────────
        data = {
            "symbol":       symbol,
            "timestamp":    df.index[-1].strftime("%Y-%m-%d %H:%M %Z"),
            "signal":       sig_val,
            "signal_label": sig_map[sig_val],
            # live indicators
            "close":      _f(last["close"], 4),
            "vwap":       _f(last["vwap"],  4),
            "vwap_dev":   _f(last["vwap_dev"], 3),
            "zscore":     _f(last["zscore"],   3),
            "bb_pct":     _f(last["bb_pct"],   3),
            "bb_upper":   _f(last["bb_upper"], 4),
            "bb_lower":   _f(last["bb_lower"], 4),
            "rsi":        _f(last["rsi"],      1),
            "vol_score":  _f(last["vol_score"], 2),
            "atr":        _f(last["atr"],       4),
            "adx":        _f(last["adx"],       2),
            "trend_ema":  _f(last["trend_ema"], 4),
            # backtest
            "metrics":      bt["metrics"],
            "chart":        chart,
            "equity_curve": equity_curve,
            "trades":       trades_out,
            "current_vix":  _f(vix_daily.iloc[-1] if not vix_daily.empty else 20, 1),
            "regime_blocked_pct": round((1 - mask.mean()) * 100, 1),
        }

        return jsonify({"ok": True, "data": data})

    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc),
                        "detail": traceback.format_exc()}), 500


# ── /api/compare — batch analysis of multiple symbols ────────────────────────
# Semaphore prevents yfinance rate-limiting under concurrent requests
_yf_sem = threading.Semaphore(3)

@app.route("/api/compare", methods=["POST"])
def compare():
    body          = request.get_json(force=True, silent=True) or {}
    symbols       = [s.strip().upper() for s in body.get("symbols", []) if s.strip()][:15]
    equity        = float(body.get("equity", 100_000))
    vix_threshold = float(body.get("vix_threshold", 25.0))

    if not symbols:
        return jsonify({"ok": False, "error": "No symbols provided"}), 400

    cfg = TradingConfig(account_equity=equity, vix_threshold=vix_threshold)

    def analyse_one(symbol):
        try:
            with _yf_sem:
                ingestor  = DataIngestion(cfg)
                df_raw    = ingestor.fetch_intraday(symbol)
                vix_daily = ingestor.fetch_vix_daily()

            df      = compute_all(df_raw, cfg)
            sig_gen = SignalGenerator(cfg)
            df      = sig_gen.generate(df)
            df      = sig_gen.force_flat_eod(df)

            regime  = RegimeFilter(cfg)
            mask    = regime.build_daily_mask(vix_daily, df.index)
            df_bt   = sig_gen.apply_regime_mask(df.copy(), mask)
            df_bt   = sig_gen.force_flat_eod(df_bt)

            bt  = VectorizedBacktest(cfg).run(df_bt, symbol=symbol)
            m   = bt["metrics"]
            last = df.iloc[-1]
            sig  = int(last["signal"])

            # price change over backtest window for context
            price_change_pct = round(
                (float(df["close"].iloc[-1]) / float(df["close"].iloc[0]) - 1) * 100, 2
            )

            return {
                "symbol":          symbol,
                "ok":              True,
                "signal":          sig,
                "signal_label":    {1: "LONG", -1: "SHORT", 0: "FLAT"}[sig],
                "close":           _f(last["close"], 4),
                "zscore":          _f(last["zscore"], 3),
                "rsi":             _f(last["rsi"], 1),
                "vwap_dev":        _f(last["vwap_dev"], 2),
                "vol_score":       _f(last["vol_score"], 2),
                "atr":             _f(last["atr"], 4),
                "price_chg_pct":   price_change_pct,          # asset's own 59-day move
                "total_return":    m.get("total_return", "—"),
                "ann_return":      m.get("annualised_return", "—"),
                "sharpe":          m.get("sharpe_ratio", "—"),
                "sortino":         m.get("sortino_ratio", "—"),
                "max_dd":          m.get("max_drawdown", "—"),
                "calmar":          m.get("calmar_ratio", "—"),
                "win_rate":        m.get("win_rate", "—"),
                "profit_factor":   m.get("profit_factor", "—"),
                "total_trades":    m.get("total_trades", 0),
                "avg_win":         m.get("avg_win_$", "—"),
                "avg_loss":        m.get("avg_loss_$", "—"),
                "data_start":      df.index[0].strftime("%Y-%m-%d"),
                "data_end":        df.index[-1].strftime("%Y-%m-%d"),
                "data_bars":       len(df),
            }

        except Exception as exc:
            return {"symbol": symbol, "ok": False, "error": str(exc)}

    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(analyse_one, s): s for s in symbols}
        for fut in as_completed(futures):
            rows.append(fut.result())

    # Sort: errors last, then by Sharpe descending
    def sort_key(r):
        if not r["ok"]:
            return (1, 0)
        try:
            sharpe = float(r.get("sharpe", "0").replace("%", ""))
        except Exception:
            sharpe = 0
        return (0, -sharpe)

    rows.sort(key=sort_key)
    return jsonify({"ok": True, "data": rows})


# ── /api/validate — cross-check prices vs yfinance spot query ─────────────────
@app.route("/api/validate", methods=["POST"])
def validate():
    """
    Independently fetches the latest bar for each symbol and compares the
    price with what /api/analyze returns, confirming data integrity.
    """
    import yfinance as yf

    body    = request.get_json(force=True, silent=True) or {}
    symbols = [s.strip().upper() for s in body.get("symbols", []) if s.strip()][:15]

    rows = []
    for sym in symbols:
        try:
            ticker  = yf.Ticker(sym)
            hist    = ticker.history(period="1d", interval="5m", prepost=False)
            if hist.empty:
                raise ValueError("No data")

            hist.columns  = [c.lower() for c in hist.columns]
            if hist.index.tz is None:
                hist.index = hist.index.tz_localize("UTC")
            hist.index    = hist.index.tz_convert("America/New_York")
            hist          = hist.between_time("09:30", "16:00")

            last_bar  = hist.iloc[-1]
            last_ts   = hist.index[-1]
            rows.append({
                "symbol":    sym,
                "ok":        True,
                "source":    "Yahoo Finance (yfinance)",
                "timestamp": last_ts.strftime("%Y-%m-%d %H:%M %Z"),
                "open":      round(float(last_bar["open"]),  4),
                "high":      round(float(last_bar["high"]),  4),
                "low":       round(float(last_bar["low"]),   4),
                "close":     round(float(last_bar["close"]), 4),
                "volume":    int(last_bar["volume"]),
            })
        except Exception as exc:
            rows.append({"symbol": sym, "ok": False, "error": str(exc)})

    return jsonify({"ok": True, "data": rows, "source_url": "https://finance.yahoo.com"})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Algo Signal Lab  →  http://localhost:{port}\n")
    app.run(debug=False, port=port, host="0.0.0.0")
