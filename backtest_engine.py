"""
Backtest Engine Module
───────────────────────
Bar-by-bar simulation with full P&L accounting.

Realism features:
  • Signals generated at bar close → executed at NEXT bar open (no look-ahead)
  • Slippage applied adversely on every fill
  • Commission deducted on entry AND exit separately
  • Stop-loss checked against bar's low (long) or high (short) — not just close
  • Gap risk: if bar opens through stop, fill is at open price (not stop price)
  • Position size recalculated from live equity + ATR at signal bar

Key accounting identity (every bar):
  total_equity[i] = initial_capital + realised_pnl + unrealised_pnl[i]
"""
import logging
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class VectorizedBacktest:
    def __init__(self, config):
        self.cfg = config
        self.tc = config.commission_rate
        self.slip = config.slippage_rate

    # ──────────────────────────────────────────────────────────────────────────
    def run(self, df: pd.DataFrame, symbol: str = "") -> Dict:
        """
        Run the full backtest on an enriched DataFrame that already contains
        a 'signal' column.  Returns a dict with 'metrics', 'equity_curve',
        and 'trades' DataFrames.
        """
        required = {"signal", "open", "high", "low", "close", "atr"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")

        # Drop rows where any critical column is NaN
        df = df.dropna(subset=["signal", "close", "atr", "open"]).copy()
        if len(df) < 2:
            raise ValueError("Not enough clean bars to backtest")

        # ── Shift signal by 1 bar to prevent look-ahead ───────────────────────
        # Signal is observed at bar T close; fill executes at bar T+1 open.
        exec_signal = df["signal"].shift(1).fillna(0).astype(int)

        initial_capital = self.cfg.account_equity
        realised_pnl = 0.0

        position = 0       # +1 long, -1 short, 0 flat
        shares = 0
        entry_price = 0.0
        stop_price = 0.0

        equity_arr = np.empty(len(df))
        trade_log: List[dict] = []

        for i in range(len(df)):
            row = df.iloc[i]
            ts = df.index[i]
            sig = int(exec_signal.iloc[i])
            bar_o = row["open"]
            bar_h = row["high"]
            bar_l = row["low"]
            bar_c = row["close"]
            bar_atr = row["atr"]

            # ── 1. Check stop-loss on existing position ────────────────────────
            stop_hit = False

            if position == 1 and stop_price > 0 and bar_l <= stop_price:
                # Fill at stop or gap-open (whichever is worse for us)
                fill = min(stop_price, bar_o) * (1.0 - self.slip)
                gross = shares * (fill - entry_price)
                cost = shares * fill * self.tc     # exit commission
                realised_pnl += gross - cost
                trade_log.append({
                    "ts": ts, "type": "stop_long", "direction": "long",
                    "entry": entry_price, "exit": fill, "shares": shares,
                    "pnl": gross - cost,
                })
                position, shares, entry_price, stop_price = 0, 0, 0.0, 0.0
                stop_hit = True

            elif position == -1 and stop_price > 0 and bar_h >= stop_price:
                fill = max(stop_price, bar_o) * (1.0 + self.slip)
                gross = shares * (entry_price - fill)
                cost = shares * fill * self.tc
                realised_pnl += gross - cost
                trade_log.append({
                    "ts": ts, "type": "stop_short", "direction": "short",
                    "entry": entry_price, "exit": fill, "shares": shares,
                    "pnl": gross - cost,
                })
                position, shares, entry_price, stop_price = 0, 0, 0.0, 0.0
                stop_hit = True

            # ── 2. Process signal change ───────────────────────────────────────
            if not stop_hit and sig != position:

                # Close existing position first
                if position != 0:
                    if position == 1:
                        fill = bar_o * (1.0 - self.slip)
                        gross = shares * (fill - entry_price)
                    else:
                        fill = bar_o * (1.0 + self.slip)
                        gross = shares * (entry_price - fill)
                    cost = shares * fill * self.tc
                    realised_pnl += gross - cost
                    trade_log.append({
                        "ts": ts,
                        "type": "exit_long" if position == 1 else "exit_short",
                        "direction": "long" if position == 1 else "short",
                        "entry": entry_price, "exit": fill, "shares": shares,
                        "pnl": gross - cost,
                    })
                    position, shares, entry_price, stop_price = 0, 0, 0.0, 0.0

                # Open new position
                if sig != 0 and bar_atr > 0 and not np.isnan(bar_atr):
                    live_equity = initial_capital + realised_pnl
                    if live_equity <= 0:
                        equity_arr[i] = live_equity
                        continue

                    stop_dist = self.cfg.atr_stop_mult * bar_atr
                    dollar_risk = live_equity * self.cfg.risk_per_trade
                    raw_shares = int(dollar_risk / stop_dist)
                    max_shares = int(
                        (live_equity * self.cfg.max_position_pct) / max(bar_o, 0.01)
                    )
                    new_shares = max(1, min(raw_shares, max_shares))

                    if sig == 1:
                        fill = bar_o * (1.0 + self.slip)      # buy: pay a bit more
                        new_stop = fill - stop_dist
                    else:
                        fill = bar_o * (1.0 - self.slip)      # short: receive a bit less
                        new_stop = fill + stop_dist

                    entry_cost = new_shares * fill * self.tc  # entry commission
                    realised_pnl -= entry_cost

                    position = sig
                    shares = new_shares
                    entry_price = fill
                    stop_price = new_stop

                    trade_log.append({
                        "ts": ts,
                        "type": "entry_long" if sig == 1 else "entry_short",
                        "direction": "long" if sig == 1 else "short",
                        "entry": fill, "exit": np.nan, "shares": shares,
                        "pnl": -entry_cost,
                    })

            # ── 3. Mark to market ──────────────────────────────────────────────
            if position != 0 and shares > 0:
                unrealised = shares * (bar_c - entry_price) * position
            else:
                unrealised = 0.0

            equity_arr[i] = initial_capital + realised_pnl + unrealised

        # ── Build result objects ───────────────────────────────────────────────
        equity_curve = pd.Series(equity_arr, index=df.index, name="equity")
        trades_df = pd.DataFrame(trade_log)

        metrics = self._compute_metrics(equity_curve, trades_df)
        metrics["symbol"] = symbol

        return {"metrics": metrics, "equity_curve": equity_curve, "trades": trades_df, "df": df}

    # ──────────────────────────────────────────────────────────────────────────
    def _compute_metrics(
        self, equity: pd.Series, trades: pd.DataFrame
    ) -> Dict:
        rets = equity.pct_change().dropna()

        total_return = equity.iloc[-1] / equity.iloc[0] - 1

        # Annualise: 5-min bars ≈ 78 bars/day (RTH) × 252 days
        bars_per_day = 78
        bars_per_year = bars_per_day * 252
        ann_factor = bars_per_year / max(len(rets), 1)
        ann_return = (1.0 + total_return) ** ann_factor - 1.0
        ann_vol = rets.std() * np.sqrt(bars_per_year)

        rf = 0.05  # 5% risk-free rate
        sharpe = (ann_return - rf) / ann_vol if ann_vol > 0 else 0.0

        down_std = rets[rets < 0].std() * np.sqrt(bars_per_year)
        sortino = (ann_return - rf) / down_std if down_std > 0 else 0.0

        # Max drawdown
        cum = (1.0 + rets).cumprod()
        roll_max = cum.expanding().max()
        dd = (cum - roll_max) / roll_max
        max_dd = dd.min()

        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

        # Trade statistics (closed trades only)
        closed = trades[trades["type"].str.startswith(("exit", "stop"))] if not trades.empty else pd.DataFrame()
        n_trades = len(closed)
        if n_trades > 0:
            winners = closed[closed["pnl"] > 0]
            losers = closed[closed["pnl"] <= 0]
            win_rate = len(winners) / n_trades
            avg_win = winners["pnl"].mean() if len(winners) else 0.0
            avg_loss = losers["pnl"].mean() if len(losers) else 0.0
            gross_win = winners["pnl"].sum()
            gross_loss = abs(losers["pnl"].sum())
            profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
        else:
            win_rate = avg_win = avg_loss = profit_factor = 0.0

        return {
            "total_return": f"{total_return:.2%}",
            "annualised_return": f"{ann_return:.2%}",
            "annualised_vol": f"{ann_vol:.2%}",
            "sharpe_ratio": f"{sharpe:.3f}",
            "sortino_ratio": f"{sortino:.3f}",
            "max_drawdown": f"{max_dd:.2%}",
            "calmar_ratio": f"{calmar:.3f}",
            "win_rate": f"{win_rate:.2%}",
            "avg_win_$": f"${avg_win:,.2f}",
            "avg_loss_$": f"${avg_loss:,.2f}",
            "profit_factor": f"{profit_factor:.3f}",
            "total_trades": n_trades,
            "initial_equity": f"${equity.iloc[0]:,.2f}",
            "final_equity": f"${equity.iloc[-1]:,.2f}",
        }

    # ──────────────────────────────────────────────────────────────────────────
    def plot(
        self,
        equity: pd.Series,
        df: pd.DataFrame,
        trades: pd.DataFrame,
        symbol: str = "",
    ) -> None:
        fig, axes = plt.subplots(4, 1, figsize=(14, 20), facecolor="#0d0d0d")
        fig.suptitle(
            f"Backtest — {symbol}  |  {df.index[0].date()} → {df.index[-1].date()}",
            fontsize=13, color="white", fontweight="bold",
        )

        style = {"color": "#0d0d0d", "facecolor": "#0d0d0d"}
        for ax in axes:
            ax.set_facecolor("#0d0d0d")
            for spine in ax.spines.values():
                spine.set_color("#333333")
            ax.tick_params(colors="gray")
            ax.yaxis.label.set_color("gray")
            ax.title.set_color("white")
            ax.grid(True, color="#1e1e1e", linewidth=0.6)

        # ── 1. Equity curve ───────────────────────────────────────────────────
        ax = axes[0]
        ax.plot(equity.index, equity.values, color="#00c8ff", linewidth=1.4)
        ax.set_ylabel("Portfolio ($)")
        ax.set_title("Equity Curve")

        # ── 2. Price, VWAP, Bollinger Bands ──────────────────────────────────
        ax = axes[1]
        ax.plot(df.index, df["close"], color="white", linewidth=0.7, label="Close")
        ax.plot(df.index, df["vwap"], color="#c084fc", linewidth=0.9, linestyle="--", label="VWAP")
        ax.plot(df.index, df["bb_upper"], color="#f87171", linewidth=0.6, alpha=0.8, label="BB ±2σ")
        ax.plot(df.index, df["bb_lower"], color="#4ade80", linewidth=0.6, alpha=0.8)
        ax.fill_between(df.index, df["bb_lower"], df["bb_upper"], alpha=0.04, color="#60a5fa")

        if not trades.empty:
            le = trades[trades["type"] == "entry_long"]
            se = trades[trades["type"] == "entry_short"]
            ax.scatter(le["ts"], le["entry"], marker="^", color="#4ade80", s=60, zorder=5, label="Long")
            ax.scatter(se["ts"], se["entry"], marker="v", color="#f87171", s=60, zorder=5, label="Short")

        ax.set_ylabel("Price ($)")
        ax.set_title("Price + VWAP + Bollinger Bands")
        ax.legend(fontsize=7, facecolor="#1a1a1a", labelcolor="gray")

        # ── 3. Z-Score ────────────────────────────────────────────────────────
        ax = axes[2]
        ax.plot(df.index, df["zscore"], color="#facc15", linewidth=0.8)
        ax.axhline(2, color="#f87171", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.axhline(-2, color="#4ade80", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.axhline(0, color="#555555", linewidth=0.7)
        ax.fill_between(df.index, -2, 2, alpha=0.05, color="#60a5fa")
        ax.set_ylabel("Z-Score")
        ax.set_title("Rolling Z-Score  (entry zone shaded)")

        # ── 4. Drawdown ───────────────────────────────────────────────────────
        rets = equity.pct_change().dropna()
        cum = (1 + rets).cumprod()
        roll_max = cum.expanding().max()
        dd = (cum - roll_max) / roll_max

        ax = axes[3]
        ax.fill_between(dd.index, dd.values, 0, color="#f87171", alpha=0.5)
        ax.set_ylabel("Drawdown")
        ax.set_title("Drawdown Profile")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        out_path = f"backtest_{symbol}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
        plt.show()
        logger.info(f"Chart saved → {out_path}")
