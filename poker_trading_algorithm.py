"""Compare a fixed monthly return-sign rule with buy-and-hold."""

import argparse
import logging
import math
import os
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_START = date(2010, 1, 1)
DEFAULT_END = date(2023, 1, 1)
ROW_LENGTH_HELP = "A CSV row has more values than the header; use commas only between columns."
TOO_EXTREME = "The closing prices or the starting capital are too extreme to compare."


def sample_closes():
    """Return a deterministic synthetic path, not observations from a ticker."""
    returns = [0.04, -0.02, 0.08, -0.01, 0.06, 0.03, -0.02, -0.015, 0.07, 0.02, -0.01, 0.05]
    prices = [100.0]
    for change in returns * 4:
        prices.append(prices[-1] * (1 + change))
    dates = pd.period_range("2019-12", periods=len(prices), freq="M")
    return pd.Series(prices, index=dates, name="Close")


def written_dates(index):
    """Read ISO dates as written: drop any time zone, which may differ from row to row."""
    written = pd.Index(index.astype(str)).str.replace(r"\s*UTC$", "", regex=True)
    written = written.str.replace(r"^(\d{4}-\d\d-\d\d[T ].*?)(?:Z|[+-]\d\d(?::?\d\d)?)$", r"\1", regex=True)
    return pd.to_datetime(written, format="ISO8601", errors="coerce")


def monthly_closes(close, *, daily=False):
    """Validate dated closes and select one observation per consecutive month."""
    if close.empty:
        raise ValueError("No closing prices were returned.")
    dates = written_dates(close.index)
    if dates.isna().any():
        raise ValueError("Closing prices must have valid, unique dates; "
                         f"could not read '{close.index[dates.isna()][0]}'.")
    if dates.has_duplicates:
        raise ValueError(f"Closing prices must have valid, unique dates; {dates[dates.duplicated()][0].date()} repeats.")
    close = pd.Series(pd.to_numeric(close, errors="coerce").to_numpy(), index=dates).sort_index()
    bad = ~close.map(math.isfinite) | (close <= 0)
    if bad.any():
        raise ValueError(f"Closing prices must be positive and finite; check {close.index[bad][0].date()}.")

    months = close.index.to_period("M")
    if daily:
        close = close.groupby(months).last()
    else:
        if months.has_duplicates:
            raise ValueError("Supply exactly one closing price per month in the CSV; "
                             f"{months[months.duplicated()][0]} has more than one.")
        close.index = months
    missing = pd.period_range(close.index[0], close.index[-1], freq="M").difference(close.index)
    if len(missing):
        raise ValueError(f"Monthly closing prices must be consecutive; {missing[0]} is missing.")
    return close.rename("Close")


def read_table(path):
    """Read a comma-separated file; a comma at the end of a row is allowed."""
    with warnings.catch_warnings(record=True, action="ignore") as extra_values:
        warnings.simplefilter("always", pd.errors.ParserWarning)
        try:
            table = pd.read_csv(path, index_col=False, float_precision="round_trip")
        except pd.errors.ParserError as error:
            raise ValueError(f"{ROW_LENGTH_HELP} ({' '.join(str(error).split())})") from error
    header = str(table.columns[0])
    for separator, name in [(";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")]:
        if len(table.columns) == 1 and separator in header:
            raise ValueError(f"The CSV separates its columns with {name}; use commas.")
    if extra_values:
        raise ValueError(ROW_LENGTH_HELP)
    return table


def read_closes(path):
    """Read a CSV and keep every digit, so a file from --save-csv reloads exactly."""
    table = read_table(path)
    if missing := [name for name in ("Date", "Close") if name not in table.columns]:
        raise ValueError(f"The CSV needs Date and Close columns; missing: {', '.join(missing)}.")
    return monthly_closes(table.set_index("Date")["Close"])


def save_closes(path, close):
    path.parent.mkdir(parents=True, exist_ok=True)
    close.rename_axis("Date").to_csv(path)


def drop_delisting_guess(record):
    """Yahoo's client says "possibly delisted" for any empty reply, including a network problem."""
    record.msg = str(record.msg).replace("possibly delisted; ", "")
    return True


def download_closes(ticker, start, end):
    from yfinance import download

    if start.day != 1 or end.day != 1 or start >= end:
        raise ValueError("Use first-of-month start and exclusive end dates, in chronological order.")
    today = date.today()
    if end > today.replace(day=1):
        raise ValueError("The end date must not include an unfinished month.")
    if not ticker or any(c.isspace() or c == "," for c in ticker):
        raise ValueError("Supply a single ticker such as AAPL.")

    logging.getLogger("yfinance").addFilter(drop_delisting_guess)
    try:
        prices = download(ticker, start=start, end=end, interval="1d", auto_adjust=True,
                          multi_level_index=False, threads=False, progress=False)
    except Exception as error:
        raise ValueError(" ".join(f"The download failed: {type(error).__name__}: {error}".split())) from error
    if prices is None or prices.empty:
        raise ValueError(f"No data was returned for {ticker}. Check the ticker, the dates and your network connection.")
    if "Close" not in prices or prices["Close"].ndim > 1:
        raise ValueError("The download has an unexpected layout: it needs exactly one Close column.")
    # The provider may send days outside the requested period.
    dates = written_dates(prices.index)
    outside = (dates < pd.Timestamp(start)) | (dates >= pd.Timestamp(end))
    close = monthly_closes(prices["Close"][~outside], daily=True)
    expected = pd.period_range(start, pd.Period(end, freq="M") - 1, freq="M")
    if not close.index.equals(expected):
        raise ValueError(
            f"The provider did not return every month in the requested period: it sent {close.index[0]} "
            f"to {close.index[-1]}, and {expected.difference(close.index)[0]} is the first month missing. "
            "Use a --start and --end inside the months it has."
        )
    return close


@np.errstate(all="ignore")
def compare(close, initial_capital=10_000.0):
    """Apply last month's signal only to subsequent returns on a shared timeline."""
    if len(close) < 4:
        raise ValueError("At least four monthly closes are needed (two warm-up returns and one scored return).")
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Starting capital must be positive and finite.")

    returns = close.pct_change(fill_method=None)
    previous = returns.shift(1)
    two_ago = returns.shift(2)
    exposed = ((previous > 0) | ((previous <= 0) & (two_ago <= 0))).iloc[3:]
    evaluated = returns.iloc[3:]
    start = pd.DataFrame(
        {"heuristic": [initial_capital], "buy_and_hold": [initial_capital]}, index=close.index[2:3],
    )
    values = pd.DataFrame({
        "heuristic": initial_capital * (1 + evaluated.where(exposed, 0.0)).cumprod(),
        "buy_and_hold": initial_capital * (1 + evaluated).cumprod(),
    })
    values = pd.concat([start, values])
    if not (np.isfinite(values) & (values > 0)).all(axis=None):
        raise ValueError(TOO_EXTREME)
    return values, exposed


@np.errstate(all="ignore")
def summarize(values):
    """Total growth, yearly growth, yearly volatility and worst peak-to-trough fall of one monthly curve."""
    returns = values.pct_change(fill_method=None).dropna()
    growth = values.iloc[-1] / values.iloc[0]
    summary = {
        "total_return": growth - 1,
        "cagr": growth ** (12 / len(returns)) - 1,
        "volatility": returns.std() * math.sqrt(12),
        "max_drawdown": (values / values.cummax() - 1).min(),
    }
    # Times 100 because the results are printed as percentages.
    if any(math.isinf(100 * value) for value in summary.values()):
        raise ValueError(TOO_EXTREME)
    return summary


def count_patterns(close):
    """Count observed three-return patterns for description, not signal selection."""
    signs = ["+" if value > 0 else "-" for value in close.pct_change(fill_method=None).dropna()]
    counts = pd.Series(["".join(signs[i:i + 3]) for i in range(len(signs) - 2)], dtype="str")
    return counts.value_counts().sort_index()


def save_plot(path, values, source):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    fig, ax = plt.subplots(figsize=(9.5, 4), layout="constrained")
    dates = values.index.to_timestamp(how="end").normalize()
    ax.plot(dates, values["buy_and_hold"], color="#2455a4", label="Buy and hold", linewidth=2.3)
    ax.plot(dates, values["heuristic"], color="#aa4714", label="Return-sign heuristic", linewidth=2.3)
    ax.set_title(f"Monthly comparison · {source}", loc="left", fontweight="bold")
    ax.set(xlabel="Month end", ylabel="Hypothetical portfolio value")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_path(text):
    """Return the file the plot will be written to; a name without a file type gets .png."""
    path = Path(text)
    if not text.strip() or text.endswith(("/", "\\")) or path.is_dir():
        raise argparse.ArgumentTypeError(f"'{text}' is not a file name; use a name such as chart.png.")
    has_type = os.path.splitext(path.name)[1].strip(".")
    return path if has_type else path.with_name(path.name.rstrip(".") + ".png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Use synthetic monthly closes (the default).")
    source.add_argument("--csv", type=Path, help="Read a CSV with Date and Close columns, one row per month.")
    source.add_argument("--ticker", help="Download adjusted daily closes, e.g. AAPL.")
    parser.add_argument("--start", type=date.fromisoformat, help=f"Used with --ticker (default {DEFAULT_START}).")
    parser.add_argument("--end", type=date.fromisoformat,
                        help=f"Exclusive end date, used with --ticker (default {DEFAULT_END}).")
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--save-csv", type=Path, help="Save the monthly closes used; --csv reloads them.")
    parser.add_argument("--plot", type=plot_path, help="Save both portfolio curves to a PNG file.")
    args = parser.parse_args(argv)
    if args.ticker is None and (args.start is not None or args.end is not None):
        parser.error("--start and --end only apply to --ticker.")
    if args.save_csv and args.plot and args.save_csv.resolve() == args.plot.resolve():
        parser.error("--save-csv and --plot must be different files.")

    try:
        if args.csv is not None:
            close = read_closes(args.csv)
            label = f"monthly CSV ({args.csv.name})"
        elif args.ticker is not None:
            ticker = args.ticker.strip().upper()
            close = download_closes(ticker, args.start or DEFAULT_START, args.end or DEFAULT_END)
            label = f"{ticker} adjusted closes from Yahoo Finance"
        else:
            close = sample_closes()
            label = "synthetic sample (not market data)"
        values, exposure = compare(close, args.capital)
        summaries = {column: summarize(values[column]) for column in values}
        if args.save_csv:
            save_closes(args.save_csv, close)
        if args.plot:
            save_plot(args.plot, values, label)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Source: {label}")
    print(f"Shared starting close: {values.index[0]}; starting capital: {args.capital:,.2f}")
    print(f"Evaluated months: {exposure.index[0]} through {exposure.index[-1]} ({len(exposure)})")
    print(f"Heuristic exposure: {exposure.sum()}/{len(exposure)} months")
    for column, name in [("heuristic", "Return-sign heuristic"), ("buy_and_hold", "Buy and hold")]:
        summary = summaries[column]
        print(f"{name}: {values[column].iloc[-1]:,.2f} ({summary['total_return']:+.2%})")
        volatility = "n/a" if math.isnan(summary["volatility"]) else f"{summary['volatility']:.2%}"
        print(f"  CAGR {summary['cagr']:+.2%}, annualised volatility {volatility}, "
              f"maximum drawdown {summary['max_drawdown']:.2%}")
    patterns = count_patterns(close)
    print("Three-month patterns (descriptive only; '-' includes flat months):")
    print("  " + ", ".join(f"{pattern}: {count}" for pattern, count in patterns.items()))
    if args.save_csv:
        print(f"Saved closes: {args.save_csv}")
    if args.plot:
        print(f"Plot: {args.plot}")


if __name__ == "__main__":
    main()