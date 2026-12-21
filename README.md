# Forex Pairs Trading with HMM Regimes and ML Filtering

## Objective
Test a EUR/USD – GBP/USD statistical arbitrage strategy, and whether a Random Forest filter improves it.

## Data
Dukascopy 15-minute bid closes (via `dukascopy-python`), January 2024 to December 2026.
Chronological split: first 60% train (to 12 Oct 2025), last 40% test.

## Method
- Hedge ratio (1.1864) and Engle-Granger test estimated on training data only.
- Spread = ln(EURUSD) - alpha - beta * ln(GBPUSD); z-score over a rolling 96-bar window.
- 3-state Gaussian HMM (own NumPy implementation) on returns, volatility and momentum,
  fitted on training data and applied with filtered probabilities.
- Random Forest predicts whether a signal reaches take-profit (threshold 0.5).

## Entry and exit conditions
- Entry: |z| crosses above 2.0 and is below 3.5. Short the spread if z > 0, long if z < 0.
- Take profit: z reverts to within 0.5 (or crosses over).
- Stop loss: |z| reaches 3.5. Time stop: 96 bars.
- Fill at next bar's close. 1x gross exposure. Round-trip cost 2 pips per leg.

## Test results
| Metric | Original | ML-filtered |
|---|---|---|
| PnL | -5.26% | -5.26% |
| Trades | 441 | 441 |
| Max drawdown | 5.76% | 5.76% |
| Sharpe (annualised) | -3.93 | -3.93 |
| Win rate | 51.7% | 51.7% |
| Profit factor | 0.57 | 0.57 |

ML: accuracy 0.762, precision 0.762, recall 1.000, F1 0.865.

![Cumulative PnL](results/cumulative_pnl.png)
![Drawdown](results/drawdown.png)
![Regimes](results/regimes.png)

The two strategy lines overlap because the filter accepted every signal.

## Analysis
- Return correlation was 0.78, but cointegration was not significant
  (t = -2.68 on 15-minute data; 10% critical value -3.04).
- PnL before costs was +1.83%; costs were 7.09%.
- 111 trades that hit take-profit still did not make money after costs.
- The ML filter added no value: its accuracy equals always taking the trade.

## Limitations
- Weak cointegration and a fixed hedge ratio.
- Costs are an assumption; bid prices only; no overnight financing.
- Take-profit is defined on the z-score, so it does not guarantee a profit.
- Regime names are a heuristic interpretation of the HMM states.

## Run
    pip install pandas numpy scikit-learn matplotlib dukascopy-python==7.0.0
    python pairs_backtest.py --a EURUSD.csv --b GBPUSD.csv
Each CSV needs `time` and `close` columns.
