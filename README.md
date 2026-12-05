# Poker-Inspired Monthly Return Research

**The return-sign heuristic lost to buy-and-hold in the historical AAPL example.**
This small Python experiment shows how to test a fixed decision rule against a
simple baseline on the same dates. The poker analogy is the inspiration; the
code does not model a poker game, estimate probabilities, or learn a strategy.

![Offline demo comparing the return-sign heuristic with buy-and-hold on synthetic monthly prices](docs/poker-comparison.png)

**Status: complete.** This experiment is finished. It still gets bug fixes and
dependency updates, but no new features are planned. If something is broken,
[open an issue](https://github.com/0xmrpinheiro/poker-game-theory-research/issues/new).

## What this is and is not

- It **is** a small teaching example. It shows how to compare a fixed rule with
  buy-and-hold on the same months, with no look-ahead.
- "Poker" is only a metaphor. The rule looks at the sign of recent monthly
  returns, a bit like reading the last few hands. There is no card game, no
  game theory, no odds and no learning in the code.
- It is **not** a strategy to trade. It is one past test on one ticker, with
  no fees, slippage or taxes. It is not investment advice.

## Supported

Python 3.11, 3.12, 3.13 and 3.14 on Linux, macOS and Windows. CI tests every
one of these pairs.

## Quick start: no market data needed

You need Python and git. The commands below use Python 3.12; any supported
version works if you change the number. The install needs internet access.
After that, the synthetic example and the tests run offline.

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

`py` comes with the python.org installer. These commands do not need you to
activate the virtual environment. The last
command prints this (output from Python 3.12 on Linux):

```text
Source: synthetic sample (not market data)
Shared starting close: 2020-02; starting capital: 10,000.00
Evaluated months: 2020-03 through 2023-12 (46)
Heuristic exposure: 30/46 months
Return-sign heuristic: 14,389.60 (+43.90%)
  CAGR +9.96%, annualised volatility 8.95%, maximum drawdown -2.98%
Buy and hold: 28,279.35 (+182.79%)
  CAGR +31.15%, annualised volatility 12.52%, maximum drawdown -3.47%
Three-month patterns (descriptive only; '-' includes flat months):
  ++-: 11, +-+: 12, +--: 4, -++: 11, -+-: 4, --+: 4
Plot: poker-comparison.png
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

The tests use only `unittest`. If you install pytest yourself, a plain
`pytest` in the project folder runs the same tests.

Related public experiment: [LSTM Equity Sequence Modeling](https://github.com/0xmrpinheiro/lstm-equity-sequence-modeling)
compares one-step forecast errors against a previous-close baseline.

Licensed under the [MIT license](LICENSE).