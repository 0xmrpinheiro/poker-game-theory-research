# Poker-Inspired Monthly Return Research

**The return-sign heuristic lost to buy-and-hold in the historical AAPL example.**
This small Python experiment shows how to test a fixed decision rule against a
simple baseline on the same dates. The poker analogy is the inspiration; the
code does not model a poker game, estimate probabilities, or learn a strategy.

![Offline demo comparing the return-sign heuristic with buy-and-hold on synthetic monthly prices](docs/poker-comparison.png)

## Quick start: no market data needed

Use **Python 3.12, 3.13 or 3.14** (the commands below use 3.12). Installing dependencies requires internet access; the
synthetic example and tests run offline after that.

```sh
git clone https://github.com/0xmrpinheiro/poker-game-theory-research.git
cd poker-game-theory-research
```

**macOS / Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python poker_trading_algorithm.py --sample --plot poker-comparison.png
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe poker_trading_algorithm.py --sample --plot poker-comparison.png
```

Open `poker-comparison.png` to see both curves starting at 10,000. The chart
above is from this synthetic example, not the AAPL run.

## Reproduce the historical AAPL comparison

**macOS / Linux**

```sh
.venv/bin/python poker_trading_algorithm.py --ticker AAPL --start 2010-01-01 --end 2023-01-01 --save-csv aapl.csv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe poker_trading_algorithm.py --ticker AAPL --start 2010-01-01 --end 2023-01-01 --save-csv aapl.csv
```

The script downloads adjusted daily closes from Yahoo Finance and uses the
last available close of each month. The date range uses a first-of-month start
and exclusive end. Two monthly returns warm up the rule: both portfolios
start at the **March 2010 close** and are evaluated from **April 2010 through
December 2022** (153 months).

| AAPL comparison | Final hypothetical value | Cumulative return | CAGR | Annualised volatility | Maximum drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Return-sign heuristic | 108,777.12 | +987.77% | +20.59% | 24.86% | -38.78% |
| Buy and hold | 181,613.03 | +1,716.13% | +25.53% | 27.60% | -39.54% |

These are results from one download on 3 December 2026 (pandas 2.3.3, yfinance
1.8.0), using 10,000 in starting capital without trading costs. Adjusted
historical data can change, so a new download may differ by a few cents or more.

`--save-csv` keeps the monthly closes that were used. Reload the file to get
exactly the same results, with no network:

**macOS / Linux**

```sh
.venv/bin/python poker_trading_algorithm.py --csv aapl.csv --plot comparison.png
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe poker_trading_algorithm.py --csv aapl.csv --plot comparison.png
```

You can also supply your own CSV with `Date` and `Close` (adjusted month-end
close) columns, one row per consecutive month. Dates can be `YYYY-MM` or
`YYYY-MM-DD`. If a date also has a time and a time zone (`Z`, `UTC` or an offset
such as `+02:00`), the script uses the day as written.

## How the comparison works

- The heuristic is exposed for the next month if the most recent monthly return
  was positive **or** the two most recent returns were both non-positive.
  Otherwise it stays in cash. It never uses the month being scored to decide
  that month's exposure.
- Buy-and-hold stays fully exposed for every scored month. Both use the same
  adjusted-close returns and starting capital. The calculation assumes
  rebalancing at month-end closes and zero return on cash.
- **CAGR** is the steady yearly growth that gives the same final value.
  **Annualised volatility** shows how much monthly returns vary, scaled to a
  year. **Maximum drawdown** is the worst fall from a peak, using month-end values.
- The script also counts overlapping three-month sign patterns. These counts
  are descriptive only and do not choose the rule.

This is one retrospective, single-ticker comparison. It does not account for
fees, slippage, or taxes, and it does not establish future performance. It is
educational research, not a trading system or investment advice.

## Tests

**macOS / Linux**

```sh
.venv/bin/python -m unittest discover -s tests -v
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Related public experiment: [LSTM Equity Sequence Modeling](https://github.com/0xmrpinheiro/lstm-equity-sequence-modeling)
compares one-step forecast errors against a previous-close baseline.

Licensed under [GPL-3.0](LICENSE).