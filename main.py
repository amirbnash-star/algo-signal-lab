"""
Main Orchestrator
──────────────────
Wires all modules together and runs the full pipeline:
  DataIngestion → Indicators → RegimeFilter → SignalGenerator → Backtest → Report

Usage:
    python main.py                    # single symbol (SPY), default config
    python main.py --symbol QQQ       # single symbol override
    python main.py --no-regime        # skip ML regime training (faster)
"""
import argparse
import logging
import sys
from pprint import pformat

import pandas as pd

from backtest_engine import VectorizedBacktest
from config import TradingConfig
from data_ingestion import DataIngestion
from indicators import compute_all
from regime_filter import RegimeFilter
from signal_generator import SignalGenerator

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(symbol: str, config: TradingConfig, train_regime: bool = True) -> dict:
    """
    Full end-to-end pipeline for a single symbol.
    Returns the backtest result dict (metrics, equity_curve, trades, df).
    """
    logger.info(f"{'='*60}")
    logger.info(f"Pipeline start: {symbol}")

    # ── 1. Ingest data ────────────────────────────────────────────────────────
    ingestor = DataIngestion(config)
    df = ingestor.fetch_intraday(symbol)

    # ── 2. Compute all technical indicators ───────────────────────────────────
    df = compute_all(df, config)
    logger.info(f"Indicator columns added: {[c for c in df.columns if c not in ['open','high','low','close','volume']]}")

    # ── 3. Regime filter ──────────────────────────────────────────────────────
    regime_filter = RegimeFilter(config)
    if train_regime:
        regime_filter.train()

    vix_daily = ingestor.fetch_vix_daily(days=config.lookback_days + 30)
    regime_mask = regime_filter.build_daily_mask(vix_daily, df.index)

    blocked_pct = (1 - regime_mask.mean()) * 100
    logger.info(f"Regime mask: {blocked_pct:.1f}% of trading days blocked by VIX/ML filter")

    # ── 4. Generate signals ───────────────────────────────────────────────────
    sig_gen = SignalGenerator(config)
    df = sig_gen.generate(df)
    df = sig_gen.apply_regime_mask(df, regime_mask)
    df = sig_gen.force_flat_eod(df)

    counts = df["signal"].value_counts().sort_index()
    logger.info(
        f"Signal distribution — long: {counts.get(1,0)}, "
        f"flat: {counts.get(0,0)}, short: {counts.get(-1,0)}"
    )

    # ── 5. Backtest ───────────────────────────────────────────────────────────
    backtester = VectorizedBacktest(config)
    result = backtester.run(df, symbol=symbol)

    # ── 6. Report ─────────────────────────────────────────────────────────────
    _print_metrics(result["metrics"])

    # ── 7. Plot ───────────────────────────────────────────────────────────────
    try:
        backtester.plot(result["equity_curve"], df, result["trades"], symbol)
    except Exception as exc:
        logger.warning(f"Plotting failed (display unavailable?): {exc}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
def _print_metrics(metrics: dict) -> None:
    logger.info(f"\n{'─'*50}")
    logger.info(f"  PERFORMANCE SUMMARY: {metrics.get('symbol', '')}")
    logger.info(f"{'─'*50}")
    for key, val in metrics.items():
        if key == "symbol":
            continue
        logger.info(f"  {key:<26} {val}")
    logger.info(f"{'─'*50}\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intraday mean-reversion backtest")
    parser.add_argument("--symbol", default="SPY", help="Ticker to backtest (default: SPY)")
    parser.add_argument("--equity", type=float, default=100_000.0, help="Starting equity")
    parser.add_argument("--vix-threshold", type=float, default=25.0)
    parser.add_argument("--no-regime", action="store_true", help="Skip ML regime training")
    args = parser.parse_args()

    cfg = TradingConfig(
        account_equity=args.equity,
        vix_threshold=args.vix_threshold,
    )

    result = run_pipeline(
        symbol=args.symbol,
        config=cfg,
        train_regime=not args.no_regime,
    )

    # Optionally dump full trade log
    trades = result.get("trades", pd.DataFrame())
    if not trades.empty:
        closed = trades[trades["type"].str.startswith(("exit", "stop"))]
        logger.info(f"\nClosed trade log ({len(closed)} trades):\n{closed.to_string(index=False)}")
