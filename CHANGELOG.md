# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.1.0 - 2026-12-05

The first release. Compared with the notebook the project started as.

### Changed

- The notebook is replaced by a command-line script,
  `poker_trading_algorithm.py`, with a `requirements.txt`.
- The heuristic and buy-and-hold start from the same close, with the same
  capital, over the same months. The heuristic uses only earlier returns to
  decide, so it cannot look ahead.
- The license is now MIT. Before, it was GPL-3.0.
- `requirements.txt` allows pandas 3.

### Added

- `--sample` runs on synthetic prices, with no internet needed. Prices can also
  come from a monthly-close CSV file or from Yahoo Finance.
- `--save-csv` saves the prices used, so a run can be repeated exactly.
- Yearly growth, volatility and the largest drop are printed beside the final
  value.
- An empty `--ticker`, bad price files and extreme values are refused with a
  clear message. Before, an empty `--ticker` quietly ran the sample data.
- The README gives the AAPL result, the assumptions and the limits, a quick
  start for macOS, Linux and Windows, and real sample output.
- 34 tests that need no internet.
- CI on Python 3.11 to 3.14 on Linux, macOS and Windows. It also runs the
  README quick start, checks the dependencies with pip-audit, and runs every
  week with a live Yahoo check that does not block.
- Weekly Dependabot updates for Python packages and GitHub Actions.
