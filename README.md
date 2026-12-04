# Algo Signal Lab

An intraday mean-reversion research pipeline with a backtester and a small Flask web app. It is for testing ideas, not for trading advice.

**Pipeline:** data ingestion (yfinance) → indicators → regime filter → signal generator → vectorised backtest → report.

## How it decides

- **Signal.** Three factors are combined into one position (+1 long, −1 short, 0 flat):
  1. statistical mean reversion: z-score and Bollinger %B
  2. price against intraday VWAP
  3. volume confirmation
- **Position rules.** A position can't flip straight from long to short; it goes flat first. Everything is closed before the end of the day.
- **Regime filter.** There are two layers. A hard VIX rule blocks trading on high-volatility days. An optional random forest, trained on daily SPY and VIX features, predicts whether the next day suits mean reversion. If training fails, only the VIX rule applies.
- **Indicators.** Bollinger bands, z-score, VWAP deviation, ATR, RSI, ADX, trend EMA and volume score.

## Run it

```bash
pip install -r requirements.txt flask
python main.py                 # SPY with the default config
python main.py --symbol QQQ    # another symbol
python main.py --no-regime     # skip training the regime model
python app.py                  # web app: analyse, compare and validate strategies
```

Settings live in `config.py` (`TradingConfig`).

> Backtests overstate what live trading delivers: fills, slippage and the data used to tune parameters all flatter the results. Nothing here is financial advice.
