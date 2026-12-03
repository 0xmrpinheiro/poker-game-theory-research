import logging
import math
import subprocess
import sys
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from poker_trading_algorithm import (
    compare,
    count_patterns,
    download_closes,
    monthly_closes,
    read_closes,
    sample_closes,
    save_closes,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]


class MonthlyComparisonTests(TestCase):
    def test_starting_value_and_benchmark_dates_are_aligned(self):
        close = pd.Series([100, 90, 81, 100, 120, 90, 135], index=pd.period_range("2020-01", periods=7, freq="M"))
        values, exposure = compare(close, initial_capital=100)
        self.assertEqual(exposure.tolist(), [True, True, True, False])
        pd.testing.assert_index_equal(values.index, close.index[2:])
        self.assertEqual(values.iloc[0].tolist(), [100, 100])
        self.assertAlmostEqual(values["heuristic"].iloc[-1], 100 * 90 / 81)
        self.assertAlmostEqual(values["buy_and_hold"].iloc[-1], 100 * 135 / 81)

    def test_a_months_own_return_cannot_change_its_exposure(self):
        original = sample_closes().iloc[:7]
        changed = original.copy()
        changed.iloc[3] *= 0.5
        _, original_exposure = compare(original)
        _, changed_exposure = compare(changed)
        self.assertEqual(original_exposure.iloc[0], changed_exposure.iloc[0])

    def test_summary_measures_growth_swings_and_worst_fall(self):
        close = pd.Series([100, 90, 81, 100, 120, 90, 135], index=pd.period_range("2020-01", periods=7, freq="M"))
        values, _ = compare(close, initial_capital=100)
        for column, growth in [("heuristic", 90 / 81), ("buy_and_hold", 135 / 81)]:
            with self.subTest(column):
                risk = summarize(values[column])
                self.assertAlmostEqual(risk["max_drawdown"], 90 / 120 - 1)
                self.assertAlmostEqual(risk["cagr"], growth ** (12 / 4) - 1)
        # Doubling, then halving, back and forth: no growth, but large swings.
        risk = summarize(pd.Series([1.0, 2.0, 1.0, 2.0, 1.0]))
        self.assertAlmostEqual(risk["cagr"], 0)
        self.assertAlmostEqual(risk["max_drawdown"], -0.5)
        self.assertAlmostEqual(risk["volatility"], math.sqrt(0.75) * math.sqrt(12))

    def test_dates_with_different_utc_offsets_keep_the_written_day(self):
        close = pd.Series([1.0, 2.0, 3.0, 4.0], index=[
            "2020-01-31T00:00:00+01:00", "2020-02-29T00:00:00+02:00", "2020-03-31 00:00:00-0500", "2020-04-30T00:00:00Z",
        ])
        self.assertEqual(monthly_closes(close).index.astype(str).tolist(), ["2020-01", "2020-02", "2020-03", "2020-04"])

    def test_saved_closes_reload_with_every_digit(self):
        close = pd.Series([0.1 + 0.2, 100 / 3, 1 / 7, 181613.05 / 1.1, 6.373857021331787 / 3],
                          index=pd.period_range("2020-01", periods=5, freq="M"), name="Close")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "new" / "closes.csv"
            save_closes(path, close)
            self.assertEqual(read_closes(path).tolist(), close.tolist())

    def test_input_errors_say_what_to_fix(self):
        months = ["2020-01-31", "2020-02-29"]
        cases = [
            ("could not read 'soon'", lambda: monthly_closes(pd.Series([1, 2], index=["2020-01-31", "soon"]))),
            ("2020-01-31 repeats", lambda: monthly_closes(pd.Series([1, 2], index=["2020-01-31"] * 2))),
            ("check 2020-02-29", lambda: monthly_closes(pd.Series([1, 0], index=months))),
            ("check 2020-01-31", lambda: monthly_closes(pd.Series(["abc", 1], index=months))),
            ("2020-02 is missing", lambda: monthly_closes(pd.Series([1, 2], index=["2020-01-31", "2020-03-31"]))),
            ("2020-01 has more than one", lambda: monthly_closes(pd.Series([1, 2], index=["2020-01-30", "2020-01-31"]))),
            ("No closing prices", lambda: monthly_closes(pd.Series([], dtype=float))),
            ("first-of-month", lambda: download_closes("AAPL", date(2020, 1, 2), date(2020, 3, 1))),
            ("unfinished month", lambda: download_closes("AAPL", date(2020, 1, 1), date(9000, 1, 1))),
            ("single ticker", lambda: download_closes("AAPL,MSFT", date(2020, 1, 1), date(2020, 3, 1))),
            ("four monthly closes", lambda: compare(sample_closes().iloc[:3])),
            ("capital", lambda: compare(sample_closes(), 0)),
        ]
        for message, call in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                call()

    def test_late_listed_ticker_error_names_the_missing_month(self):
        prices = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2012-05-31", "2012-06-29"]))
        with patch("yfinance.download", return_value=prices), self.assertRaisesRegex(
            ValueError, "sent 2012-05 to 2012-06, and 2012-04 is the first month missing"
        ):
            download_closes("META", date(2012, 4, 1), date(2012, 7, 1))

    def test_empty_download_mentions_the_network_and_not_a_delisting(self):
        def empty_reply(*args, **kwargs):
            logging.getLogger("yfinance").error("$AAPL: possibly delisted; no price data found")
            return pd.DataFrame()

        with self.assertLogs("yfinance") as logs, patch("yfinance.download", side_effect=empty_reply):
            with self.assertRaisesRegex(ValueError, "No data was returned for AAPL.*network connection"):
                download_closes("AAPL", date(2020, 1, 1), date(2020, 3, 1))
        self.assertIn("no price data found", logs.output[0])
        self.assertNotIn("delisted", logs.output[0])

    def test_pattern_count_does_not_invent_a_missing_first_return(self):
        close = pd.Series([100, 120, 120, 110, 121])
        self.assertEqual(count_patterns(close).to_dict(), {"+--": 1, "--+": 1})

    def test_csv_requires_one_positive_close_per_consecutive_month(self):
        close = pd.Series([110, 100], index=["2020-02-29", "2020-01-31"])
        self.assertEqual(monthly_closes(close).tolist(), [100, 110])
        missing = pd.Series([100, 110], index=["2020-01-31", "2020-03-31"])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            monthly_closes(missing)
        duplicate = pd.Series([100, 110], index=["2020-01-01", "2020-01-31"])
        with self.assertRaisesRegex(ValueError, "one closing price per month"):
            monthly_closes(duplicate)

    def test_daily_download_uses_last_available_close_of_each_month(self):
        prices = pd.DataFrame({"Close": [99, 100, 120]}, index=pd.to_datetime([
            "2020-01-03", "2020-01-31", "2020-02-28",
        ]))
        start, end = date(2020, 1, 1), date(2020, 3, 1)
        with patch("yfinance.download", return_value=prices) as download:
            close = download_closes("AAPL", start, end)
        self.assertEqual(close.tolist(), [100, 120])
        self.assertEqual(close.index.astype(str).tolist(), ["2020-01", "2020-02"])
        self.assertTrue(download.call_args.kwargs["auto_adjust"])
        self.assertEqual(download.call_args.kwargs["interval"], "1d")

    def test_offline_quickstart_writes_a_headless_plot(self):
        with TemporaryDirectory() as directory:
            plot = Path(directory) / "poker-comparison.png"
            result = self.run_cli("--sample", "--plot", str(plot))
            self.assertTrue(plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("synthetic sample (not market data)", result)
        self.assertIn("Shared starting close: 2020-02", result)
        self.assertIn("through 2023-12 (46)", result)
        self.assertIn("Buy and hold:", result)

    def test_csv_quickstart_reproduces_sample_values(self):
        sample = sample_closes().rename_axis("Date")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "monthly.csv"
            sample.to_csv(path)
            output = self.run_cli("--csv", str(path))
        self.assertIn("monthly CSV (monthly.csv)", output)
        values, _ = compare(sample)
        self.assertIn(f"Buy and hold: {values['buy_and_hold'].iloc[-1]:,.2f}", output)

    def test_saved_sample_reloads_to_the_same_result(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "closes.csv"
            saved = self.run_cli("--sample", "--save-csv", str(path))
            reloaded = self.run_cli("--csv", str(path))
        self.assertIn(f"Saved closes: {path}", saved)
        results = [line for line in saved.splitlines() if not line.startswith(("Source:", "Saved closes:"))]
        self.assertEqual(results, reloaded.splitlines()[1:])
        self.assertEqual(sum("maximum drawdown" in line for line in results), 2)

    def test_cli_rejects_options_it_would_otherwise_ignore(self):
        for arguments, message in [
            (["--ticker="], "Supply a single ticker"),
            (["--start", "2015-01-01"], "only apply to --ticker"),
            (["--sample", "--end", "2015-01-01"], "only apply to --ticker"),
            (["--csv", "prices.csv", "--start", "2015-01-01"], "only apply to --ticker"),
            (["--csv", "does-not-exist.csv"], "No such file"),
            (["--csv", "README.md"], "error:"),
        ]:
            with self.subTest(arguments):
                result = self.start_cli(*arguments)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_csv_without_the_needed_columns_names_them(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            path.write_text("Day,close\n2020-01,1\n")
            result = self.start_cli("--csv", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing: Date, Close", result.stderr)

    def run_cli(self, *args):
        result = self.start_cli(*args)
        result.check_returncode()
        return result.stdout

    def start_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "poker_trading_algorithm.py"), *args], cwd=ROOT,
            capture_output=True, text=True, timeout=60,
        )