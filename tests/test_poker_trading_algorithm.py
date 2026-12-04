import logging
import math
import subprocess
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt

from poker_trading_algorithm import (
    compare,
    count_patterns,
    download_closes,
    main,
    monthly_closes,
    read_closes,
    sample_closes,
    save_closes,
    summarize,
)


ROOT = Path(__file__).resolve().parents[1]
# Every combination of rising, falling and flat months that the rule treats differently.
FLAT_MONTHS = pd.Series([100, 110, 110, 110, 99, 99, 108.9, 119.79, 107.811, 129.3732],
                        index=pd.period_range("2020-01", periods=10, freq="M", name="Date"), name="Close")


class March2020(date):
    @classmethod
    def today(cls):
        return cls(2020, 3, 15)


def run_main(*arguments):
    """Return the exit code, standard output and standard error of the command."""
    out, err, code = StringIO(), StringIO(), 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            main(list(arguments))
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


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

    def test_dates_may_end_in_utc(self):
        close = pd.Series([1.0, 2.0, 3.0], index=["2020-01-31 00:00:00 UTC", "2020-02-29 23:59 UTC", "2020-03-31 UTC"])
        self.assertEqual(monthly_closes(close).index.astype(str).tolist(), ["2020-01", "2020-02", "2020-03"])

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
            ("capital", lambda: compare(sample_closes(), math.nan)),
            ("capital", lambda: compare(sample_closes(), math.inf)),
            ("first-of-month", lambda: download_closes("AAPL", date(2020, 1, 1), date(2020, 3, 2))),
            ("chronological", lambda: download_closes("AAPL", date(2020, 1, 1), date(2020, 1, 1))),
            ("chronological", lambda: download_closes("AAPL", date(2020, 3, 1), date(2020, 1, 1))),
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

    def test_months_up_to_the_unfinished_one_can_be_downloaded(self):
        prices = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-31", "2020-02-28"]))
        with patch("poker_trading_algorithm.date", March2020), patch("yfinance.download", return_value=prices):
            self.assertEqual(download_closes("AAPL", date(2020, 1, 1), date(2020, 3, 1)).tolist(), [1.0, 2.0])
            with self.assertRaisesRegex(ValueError, "unfinished month"):
                download_closes("AAPL", date(2020, 1, 1), date(2020, 4, 1))

    def test_offline_quickstart_writes_a_headless_plot(self):
        with TemporaryDirectory() as directory:
            plot = Path(directory) / "poker-comparison.png"
            result = subprocess.run(
                [sys.executable, str(ROOT / "poker_trading_algorithm.py"), "--sample", "--plot", str(plot)],
                cwd=ROOT, capture_output=True, text=True, timeout=60, check=True,
            )
            self.assertTrue(plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("synthetic sample (not market data)", result.stdout)
        self.assertIn("Shared starting close: 2020-02", result.stdout)
        self.assertIn("through 2023-12 (46)", result.stdout)
        self.assertIn("Buy and hold:", result.stdout)

    def test_flat_months_print_these_exact_numbers(self):
        # Exposed in 5 of 7 months: 0.9 * 1 * 1.1 * 1.1 * 0.9 = 0.9801, against 129.3732 / 110 = 1.17612.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "flat.csv"
            FLAT_MONTHS.to_csv(path)
            code, out, err = run_main("--csv", str(path), "--capital", "1000")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines(), [
            "Source: monthly CSV (flat.csv)",
            "Shared starting close: 2020-03; starting capital: 1,000.00",
            "Evaluated months: 2020-04 through 2020-10 (7)",
            "Heuristic exposure: 5/7 months",
            "Return-sign heuristic: 980.10 (-1.99%)",
            "  CAGR -3.39%, annualised volatility 28.28%, maximum drawdown -10.00%",
            "Buy and hold: 1,176.12 (+17.61%)",
            "  CAGR +32.06%, annualised volatility 38.54%, maximum drawdown -10.00%",
            "Three-month patterns (descriptive only; '-' includes flat months):",
            "  ++-: 1, +-+: 1, +--: 1, -++: 1, --+: 1, ---: 2",
        ])

    def test_flat_months_follow_the_written_rule(self):
        _, exposure = compare(FLAT_MONTHS)
        self.assertEqual(exposure.tolist(), [False, True, True, True, True, True, False])

    def test_one_scored_month_has_no_volatility(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "short.csv"
            FLAT_MONTHS.iloc[:4].to_csv(path)
            code, out, _ = run_main("--csv", str(path))
        self.assertEqual(code, 0)
        self.assertIn("Heuristic exposure: 0/1 months\nReturn-sign heuristic: 10,000.00 (+0.00%)\n", out)
        self.assertEqual(out.count("annualised volatility n/a"), 2)

    def test_ticker_options_reach_the_download(self):
        days = pd.date_range("2010-01-01", "2022-12-31")
        prices = pd.DataFrame({"Close": range(1, len(days) + 1)}, index=days)
        for options, start, end, period in [
            ([], date(2010, 1, 1), date(2023, 1, 1), "2010-04 through 2022-12 (153)"),
            (["--start", "2015-02-01"], date(2015, 2, 1), date(2023, 1, 1), "2015-05 through 2022-12 (92)"),
            (["--end", "2012-06-01"], date(2010, 1, 1), date(2012, 6, 1), "2010-04 through 2012-05 (26)"),
        ]:
            sent = prices.loc[str(start):str(end)].iloc[:-1] if end.year < 2023 else prices.loc[str(start):]
            with self.subTest(options), patch("yfinance.download", return_value=sent) as download:
                code, out, _ = run_main("--ticker", " aapl ", *options)
                self.assertEqual(code, 0)
                self.assertEqual(download.call_args.args, ("AAPL",))
                self.assertEqual(download.call_args.kwargs["start"], start)
                self.assertEqual(download.call_args.kwargs["end"], end)
                self.assertIn("Source: AAPL adjusted closes from Yahoo Finance\n", out)
                self.assertIn(f"Evaluated months: {period}\n", out)

    def test_plot_draws_each_curve_under_its_own_name(self):
        matplotlib.use("svg")
        values, _ = compare(sample_closes(), 500)
        with TemporaryDirectory() as directory, patch("matplotlib.pyplot.close"):
            path = Path(directory) / "new" / "folder" / "chart.png"
            code, out, _ = run_main("--sample", "--capital", "500", "--plot", str(path))
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        figure = plt.gcf()
        self.assertEqual(matplotlib.get_backend().lower(), "agg")
        lines = {line.get_label(): line.get_ydata().tolist() for line in figure.axes[0].lines}
        self.assertEqual(lines, {
            "Buy and hold": values["buy_and_hold"].tolist(), "Return-sign heuristic": values["heuristic"].tolist(),
        })
        self.assertEqual(code, 0)
        self.assertIn(f"Plot: {path}\n", out)
        plt.close(figure)

    def test_csv_quickstart_reproduces_sample_values(self):
        sample = sample_closes().rename_axis("Date")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "monthly.csv"
            sample.to_csv(path)
            _, output, _ = run_main("--csv", str(path))
        self.assertIn("monthly CSV (monthly.csv)", output)
        values, _ = compare(sample)
        self.assertIn(f"Buy and hold: {values['buy_and_hold'].iloc[-1]:,.2f}", output)

    def test_saved_sample_reloads_to_the_same_result(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "closes.csv"
            _, saved, _ = run_main("--sample", "--save-csv", str(path))
            _, reloaded, _ = run_main("--csv", str(path))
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
            (["--csv", str(ROOT / "README.md")], "error:"),
            (["--capital", "nan"], "Starting capital must be positive and finite"),
        ]:
            with self.subTest(arguments):
                code, out, err = run_main(*arguments)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err)

    def test_csv_without_the_needed_columns_names_them(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            path.write_text("Day,close\n2020-01,1\n")
            code, _, err = run_main("--csv", str(path))
        self.assertEqual(code, 2)
        self.assertIn("missing: Date, Close", err)


class DownloadTests(TestCase):
    def fetch(self, days, closes=None, start=date(2020, 1, 1), end=date(2020, 7, 1)):
        closes = closes or range(1, len(days) + 1)
        prices = pd.DataFrame({"Close": closes}, index=pd.to_datetime(days))
        with patch("yfinance.download", return_value=prices):
            return download_closes("AAPL", start, end)

    def test_days_outside_the_requested_period_are_left_out(self):
        days = ["2020-01-31", "2020-02-28", "2020-03-31", "2020-04-30", "2020-05-29", "2020-06-30"]
        for extra in (["2020-07-01"], ["2019-12-31"], ["2019-12-31", "2020-07-01"], ["2018-06-29"]):
            with self.subTest(extra):
                close = self.fetch(days + extra, [1, 2, 3, 4, 5, 6] + [99] * len(extra))
                self.assertEqual(close.tolist(), [1, 2, 3, 4, 5, 6])
        # A price outside the period cannot cause an error either.
        self.assertEqual(len(self.fetch(["2019-12-31", *days], [-1, 1, 2, 3, 4, 5, 6])), 6)
        with self.assertRaisesRegex(ValueError, "2020-06 is the first month missing"):
            self.fetch([*days[:-1], "2020-07-01"])
        with self.assertRaisesRegex(ValueError, "No closing prices"):
            self.fetch(["2020-07-01"])

    def test_first_and_last_day_of_the_period_count(self):
        close = self.fetch(["2019-12-31", "2020-01-01", "2020-02-29", "2020-03-01"], [9, 1, 2, 9], end=date(2020, 3, 1))
        self.assertEqual(close.tolist(), [1, 2])

    def test_unexpected_download_problems_are_one_line_errors(self):
        levels = pd.MultiIndex.from_tuples([("Close", "AAPL")])
        days = pd.to_datetime(["2020-01-31", "2020-02-28"])
        for reply, message in [
            ({"side_effect": RuntimeError("rate\nlimited")}, "The download failed: RuntimeError: rate limited"),
            ({"return_value": pd.DataFrame([[1.0], [2.0]], index=days, columns=levels)}, "exactly one Close column"),
            ({"return_value": pd.DataFrame({"Open": [1.0, 2.0]}, index=days)}, "exactly one Close column"),
        ]:
            with self.subTest(message), patch("yfinance.download", **reply):
                code, out, err = run_main("--ticker", "AAPL")
                self.assertEqual((code, out), (2, ""))
                self.assertIn(message, err.splitlines()[-1])


class ExtremeNumberTests(TestCase):
    def test_results_too_large_or_small_for_the_computer_are_a_clean_error(self):
        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("error")
            path = Path(directory) / "closes.csv"
            plot = Path(directory) / "chart.png"
            for closes, options in [
                ("1e300,1e308,1e-300,1e300,1", []),
                ("1,1,1,1e-300,1", []),
                ("1,1,1,1e30", []),  # one month growing 1e30 times has no finite yearly rate
                ("1e-300,1,1,1e200,1e200", []),  # nor a finite volatility
                ("1,1.1,1.2,1.3,1.4,1.5", ["--capital", "1.7e308"]),
                ("1,1.1,1,1e-9,1e-18", ["--capital", "1e-320"]),
            ]:
                rows = [f"2020-{month:02},{close}" for month, close in enumerate(closes.split(","), start=1)]
                path.write_text("\n".join(["Date,Close", *rows]))
                with self.subTest(closes, options=options):
                    code, out, err = run_main("--csv", str(path), "--plot", str(plot), *options)
                    self.assertEqual((code, out), (2, ""))
                    self.assertIn("too extreme to compare", err)
                    self.assertFalse(plot.exists())
            self.assertIn("too extreme", run_main("--sample", "--capital", "1e308")[2])

    def test_large_numbers_that_fit_still_work_without_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            code, out, err = run_main("--sample", "--capital", "1e300")
        self.assertEqual((code, err), (0, ""))
        self.assertNotIn("nan", out)
        self.assertNotIn("inf", out)


class OutputPathTests(TestCase):
    def test_the_printed_plot_path_is_the_file_that_was_written(self):
        with TemporaryDirectory() as directory:
            code, out, _ = run_main("--sample", "--plot", f"{directory}/noext")
            self.assertEqual(code, 0)
            self.assertIn(f"Plot: {Path(directory, 'noext.png')}\n", out)
            self.assertEqual([path.name for path in Path(directory).iterdir()], ["noext.png"])
            for name, written in [("dot.", "dot.png"), ("a.b.png", "a.b.png"), (".png", ".png.png")]:
                with self.subTest(name), patch("poker_trading_algorithm.save_plot") as save_plot:
                    _, out, _ = run_main("--sample", "--plot", f"{directory}/{name}")
                    self.assertEqual(save_plot.call_args.args[0], Path(directory, written))
                    self.assertIn(f"Plot: {Path(directory, written)}\n", out)

    def test_a_folder_or_an_empty_plot_path_is_rejected(self):
        with TemporaryDirectory() as directory:
            for text in ("", " ", directory, f"{directory}/new/"):
                with self.subTest(text):
                    code, out, err = run_main("--sample", "--plot", text)
                    self.assertEqual((code, out), (2, ""))
                    self.assertIn("is not a file name", err)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_saved_closes_and_plot_need_different_files(self):
        with TemporaryDirectory() as directory:
            for save, plot in [("same.png", "same.png"), ("same.png", "same"), ("same.png", "x/../same.png")]:
                with self.subTest(plot):
                    code, _, err = run_main(
                        "--sample", "--save-csv", f"{directory}/{save}", "--plot", f"{directory}/{plot}")
                    self.assertEqual(code, 2)
                    self.assertIn("must be different files", err)
            self.assertEqual(list(Path(directory).iterdir()), [])


class CsvFormatTests(TestCase):
    def read(self, text):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "closes.csv"
            path.write_text(text)
            return read_closes(path)

    def test_a_comma_at_the_end_of_each_row_does_not_shift_columns(self):
        self.assertEqual(self.read("Date,Close\n2020-01,1.5,\n2020-02,2.5,\n").tolist(), [1.5, 2.5])

    def test_an_extra_value_is_an_error_and_not_dropped(self):
        for rows in ("2020-01,1,234.5\n2020-02,1,235.5", "2020-01,999\n2020-02,1,235.5"):
            with self.subTest(rows), self.assertRaisesRegex(ValueError, "more values than the header"):
                self.read(f"Date,Close\n{rows}\n")

    def test_another_separator_is_named(self):
        for separator, name in [(";", "semicolons"), ("\t", "tabs"), ("|", "vertical bars")]:
            for close in ("1.5", "1,5"):
                with self.subTest(name, close=close), self.assertRaisesRegex(ValueError, f"columns with {name}"):
                    self.read(f"Date{separator}Close\n2020-01{separator}{close}\n")
