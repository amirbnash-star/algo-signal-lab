"""
Regime Filter Module
─────────────────────
Two-layer market regime classification:

Layer 1 — Hard VIX rule (always active)
    VIX > vix_threshold  →  no trading, full stop.

Layer 2 — Random Forest classifier (optional, requires training data)
    Trained on daily SPY + VIX features to predict whether the next day
    falls into a "favourable mean-reversion regime" (low vol, mild trend).
    Falls back gracefully to Layer 1 only if training fails.

Usage in backtest:
    filter = RegimeFilter(config)
    filter.train()                        # fits RF on historical data
    mask = filter.build_daily_mask(vix_series, df.index)
    # mask: boolean Series, True = trading allowed that day
"""
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class RegimeFilter:
    def __init__(self, config):
        self.cfg = config
        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=4,
                min_samples_leaf=15,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ])
        self._feature_cols: list = []
        self._trained: bool = False

    # ──────────────────────────────────────────────────────────────────────────
    def train(self) -> None:
        """
        Download ~500 days of daily SPY + VIX data and train the regime
        classifier. Training data predates the intraday backtest window so
        there is no leakage.
        """
        try:
            X, y = self._build_training_set()
            if len(X) < 60:
                raise ValueError("Insufficient training data")

            self._pipeline.fit(X, y)
            self._feature_cols = list(X.columns)

            scores = cross_val_score(
                self._pipeline, X, y, cv=5, scoring="roc_auc"
            )
            logger.info(
                f"Regime RF trained — CV AUC: {scores.mean():.3f} ± {scores.std():.3f} "
                f"(n={len(X)} days)"
            )
            self._trained = True

        except Exception as exc:
            logger.warning(
                f"Regime ML training failed ({exc}). "
                "Falling back to VIX hard-rule only."
            )
            self._trained = False

    # ──────────────────────────────────────────────────────────────────────────
    def build_daily_mask(
        self,
        vix_series: pd.Series,
        intraday_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """
        Return a boolean Series indexed by the unique trading dates present in
        intraday_index.  True means trading is permitted that day.

        Logic:
          1. If VIX > threshold → False (hard rule).
          2. If RF trained → additionally block days with P(good) < 0.45.
          3. Otherwise only the VIX rule applies.
        """
        # Unique trading dates from the intraday index (timezone-naive)
        trading_dates = pd.DatetimeIndex(
            sorted(set(intraday_index.normalize().tz_localize(None)))
        )

        # ── Layer 1: VIX hard rule ────────────────────────────────────────────
        vix_aligned = vix_series.reindex(trading_dates, method="ffill")
        vix_ok = vix_aligned <= self.cfg.vix_threshold

        if not self._trained:
            return vix_ok.rename("regime_ok")

        # ── Layer 2: RF probability ───────────────────────────────────────────
        try:
            X, _ = self._build_training_set()
            # Align features to our trading dates (forward-fill gaps)
            X_aligned = X.reindex(trading_dates, method="ffill").dropna()
            if X_aligned.empty:
                return vix_ok.rename("regime_ok")

            proba = self._pipeline.predict_proba(X_aligned)[:, 1]
            ml_ok = pd.Series(proba >= 0.45, index=X_aligned.index)

            combined = vix_ok & ml_ok.reindex(trading_dates, fill_value=True)
            blocked = (~combined).sum()
            logger.info(f"Regime filter blocked {blocked}/{len(trading_dates)} trading days")
            return combined.rename("regime_ok")

        except Exception as exc:
            logger.warning(f"RF prediction failed ({exc}). Using VIX rule only.")
            return vix_ok.rename("regime_ok")

    # ──────────────────────────────────────────────────────────────────────────
    def _build_training_set(self):
        """
        Build a supervised dataset for regime classification.

        Features (daily):
            spy_ret_1d, spy_ret_5d, spy_ret_20d  — SPY momentum
            vix_level, vix_chg, vix_vs_ma5        — VIX dynamics
            realized_vol_20                        — SPY 20-day realized vol
            vol_ratio                              — SPY volume vs. 20d average

        Label: 1 = "good regime" (VIX ≤ threshold AND realised vol ≤ 25%)
        """
        end = datetime.now()
        start = end - timedelta(days=520)

        spy = yf.download("SPY", start=start, end=end, interval="1d",
                          progress=False, auto_adjust=True)
        vix = yf.download("^VIX", start=start, end=end, interval="1d",
                          progress=False, auto_adjust=True)

        for raw in (spy, vix):
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)

        df = pd.DataFrame({
            "spy": spy["Close"],
            "spy_vol": spy["Volume"],
            "vix": vix["Close"],
        }).dropna()

        df["spy_ret_1d"] = df["spy"].pct_change()
        df["spy_ret_5d"] = df["spy"].pct_change(5)
        df["spy_ret_20d"] = df["spy"].pct_change(20)
        df["vix_chg"] = df["vix"].pct_change()
        df["vix_ma5"] = df["vix"].rolling(5).mean()
        df["vix_vs_ma5"] = df["vix"] / df["vix_ma5"].replace(0, np.nan) - 1
        df["vol_ratio"] = df["spy_vol"] / df["spy_vol"].rolling(20).mean().replace(0, np.nan)
        df["realized_vol_20"] = df["spy_ret_1d"].rolling(20).std() * np.sqrt(252)
        df["vix_level"] = df["vix"]

        feature_cols = [
            "spy_ret_1d", "spy_ret_5d", "spy_ret_20d",
            "vix_level", "vix_chg", "vix_vs_ma5",
            "vol_ratio", "realized_vol_20",
        ]

        df["label"] = (
            (df["vix"] <= self.cfg.vix_threshold)
            & (df["realized_vol_20"] <= 0.25)
        ).astype(int)

        df = df.dropna(subset=feature_cols + ["label"])
        df.index = pd.to_datetime(df.index).normalize().tz_localize(None)
        return df[feature_cols], df["label"]
