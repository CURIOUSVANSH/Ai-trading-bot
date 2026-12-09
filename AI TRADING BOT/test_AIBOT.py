# Common-coin monitor; repeats every 10 seconds
#cd "C:\Users\harip\OneDrive\PROJECTS\AI TRADING BOT"; & ".\.venv\Scripts\python.exe" ".\AIBOT.py"
import io
import unittest
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from AIBOT import (
    MarketDataError,
    MarketSnapshot,
    PaperPortfolio,
    crossover_signal,
    ema_early_warning,
    fetch_market_snapshot,
    parse_args,
    parse_spot_markets,
    parse_usdt_symbols,
    run_market_scan,
    run_once,
    run_search,
    run_watchlist,
    search_spot_symbols,
    search_usdt_symbols,
    _wait_for_next_poll,
)


class ArgumentParsingTests(unittest.TestCase):
    def test_no_arguments_scans_common_coins_and_repeats_every_ten_seconds(self):
        with patch.object(sys, "argv", ["AIBOT.py"]):
            args = parse_args()

        self.assertTrue(args.loop)
        self.assertFalse(args.all_usdt)
        self.assertIsNone(args.symbol)
        self.assertIn("BTC", args.coins)
        self.assertIn("ETH", args.coins)
        self.assertEqual(args.poll_seconds, 10.0)

    def test_once_flag_runs_a_single_scan(self):
        with patch.object(sys, "argv", ["AIBOT.py", "--once"]):
            args = parse_args()

        self.assertFalse(args.loop)


class CrossoverSignalTests(unittest.TestCase):
    def test_detects_upward_cross(self):
        self.assertEqual(crossover_signal([10, 9, 8, 7, 8, 10], 2, 3), "BUY")

    def test_returns_hold_without_a_new_cross(self):
        self.assertEqual(crossover_signal([10, 10, 10, 10, 10], 2, 3), "HOLD")

    def test_requires_valid_periods_and_enough_candles(self):
        with self.assertRaises(ValueError):
            crossover_signal([1, 2, 3], 3, 2)
        with self.assertRaises(ValueError):
            crossover_signal([1, 2, 3], 1, 3)

    def test_poll_wait_includes_scan_time(self):
        with (
            patch("AIBOT.time.monotonic", return_value=7),
            patch("AIBOT.time.sleep") as sleep,
        ):
            _wait_for_next_poll(0, 10)

        sleep.assert_called_once_with(3)

    def test_poll_does_not_wait_if_scan_took_longer_than_interval(self):
        with (
            patch("AIBOT.time.monotonic", return_value=12),
            patch("AIBOT.time.sleep") as sleep,
        ):
            _wait_for_next_poll(0, 10)

        sleep.assert_not_called()

    def test_warns_when_emas_converge_before_upward_or_downward_cross(self):
        self.assertEqual(
            ema_early_warning([100, 99, 98, 97, 98, 98.1], 2, 3),
            "potential upward EMA crossover",
        )
        self.assertEqual(
            ema_early_warning([100, 101, 102, 103, 102, 101.9], 2, 3),
            "potential downward EMA crossover",
        )


class MarketScanTests(unittest.TestCase):
    def test_selects_only_trading_spot_pairs_quoted_in_usdt(self):
        exchange_info = {
            "symbols": [
                {
                    "symbol": "BTCUSDT",
                    "baseAsset": "BTC",
                    "status": "TRADING",
                    "quoteAsset": "USDT",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "ETHBTC",
                    "baseAsset": "ETH",
                    "status": "TRADING",
                    "quoteAsset": "BTC",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "OLDUSDT",
                    "baseAsset": "OLD",
                    "status": "BREAK",
                    "quoteAsset": "USDT",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "FUTUREUSDT",
                    "baseAsset": "FUTURE",
                    "status": "TRADING",
                    "quoteAsset": "USDT",
                    "isSpotTradingAllowed": False,
                },
            ]
        }

        self.assertEqual(parse_usdt_symbols(exchange_info), ["BTCUSDT"])
        self.assertEqual(
            parse_spot_markets(exchange_info),
            [("BTCUSDT", "BTC", "USDT"), ("ETHBTC", "ETH", "BTC")],
        )

    def test_scan_prints_a_separate_line_for_every_pair(self):
        args = SimpleNamespace(interval="1m", limit=100, fast=2, slow=3)
        output = io.StringIO()
        with (
            patch("AIBOT.fetch_usdt_symbols", return_value=["BTCUSDT", "ETHUSDT"]),
            patch(
                "AIBOT.fetch_market_snapshot",
                return_value=MarketSnapshot([10, 10, 10, 10, 10], 10.1),
            ),
            patch("AIBOT.time.sleep"),
            redirect_stdout(output),
        ):
            run_market_scan(args)

        self.assertIn("BTCUSDT | current rate=10.1 | signal=HOLD", output.getvalue())
        self.assertIn("ETHUSDT | current rate=10.1 | signal=HOLD", output.getvalue())

    def test_ticker_search_scans_only_pairs_for_that_coin(self):
        args = SimpleNamespace(
            search="DOGE",
            interval="1m",
            limit=100,
            fast=2,
            slow=3,
        )
        markets = [
            ("DOGEBTC", "DOGE", "BTC"),
            ("DOGEUSDT", "DOGE", "USDT"),
            ("BTCUSDT", "BTC", "USDT"),
        ]
        output = io.StringIO()
        with (
            patch("AIBOT.fetch_spot_markets", return_value=markets),
            patch(
                "AIBOT.fetch_market_snapshot",
                return_value=MarketSnapshot([10, 10, 10, 10, 10], 10.1),
            ),
            patch("AIBOT.time.sleep"),
            redirect_stdout(output),
        ):
            run_search(args)

        self.assertIn("DOGEBTC | current rate=10.1 | signal=HOLD", output.getvalue())
        self.assertIn("DOGEUSDT | current rate=10.1 | signal=HOLD", output.getvalue())
        self.assertNotIn("BTCUSDT | current rate", output.getvalue())

    def test_metal_ticker_aliases_find_backed_tokens(self):
        markets = [
            ("PAXGUSDT", "PAXG", "USDT"),
            ("XAUTUSDT", "XAUT", "USDT"),
            ("KAGUSDT", "KAG", "USDT"),
            ("DOGEUSDT", "DOGE", "USDT"),
        ]

        self.assertEqual(
            search_spot_symbols("XAU", markets),
            ["PAXGUSDT", "XAUTUSDT"],
        )
        self.assertEqual(search_spot_symbols("XAG", markets), ["KAGUSDT"])
        self.assertEqual(search_usdt_symbols("XAU", markets), ["PAXGUSDT", "XAUTUSDT"])

    def test_watchlist_scans_requested_coins_and_reports_unavailable_xag(self):
        args = SimpleNamespace(
            coins=["BTC", "SOL", "ETH", "XAU", "XAG"],
            interval="1m",
            limit=100,
            fast=2,
            slow=3,
        )
        markets = [
            ("BTCUSDT", "BTC", "USDT"),
            ("SOLUSDT", "SOL", "USDT"),
            ("ETHUSDT", "ETH", "USDT"),
            ("PAXGUSDT", "PAXG", "USDT"),
            ("XAUTUSDT", "XAUT", "USDT"),
            ("KAGBTC", "KAG", "BTC"),
        ]
        output = io.StringIO()
        with (
            patch("AIBOT.fetch_spot_markets", return_value=markets),
            patch(
                "AIBOT.fetch_market_snapshot",
                return_value=MarketSnapshot([10, 10, 10, 10, 10], 10.1),
            ),
            patch("AIBOT.time.sleep"),
            redirect_stdout(output),
        ):
            run_watchlist(args)

        text = output.getvalue()
        self.assertIn("BTC -> BTCUSDT", text)
        self.assertIn("XAU -> PAXGUSDT, XAUTUSDT", text)
        self.assertIn("XAG -> no active Binance USDT pair", text)
        self.assertIn("BTCUSDT | current rate=10.1 | signal=HOLD", text)
        self.assertIn("XAUTUSDT | current rate=10.1 | signal=HOLD", text)

    def test_xag_search_explains_when_binance_has_no_silver_token(self):
        args = SimpleNamespace(search="XAG")
        with patch("AIBOT.fetch_spot_markets", return_value=[]):
            with self.assertRaisesRegex(MarketDataError, "no active pairs for a silver-backed"):
                run_search(args)

    def test_market_snapshot_uses_current_and_closed_candle_prices(self):
        candles = [
            [0, "100", "102", "99", "100"],
            [1, "100", "103", "98", "101.5"],
        ]
        with patch("AIBOT._get_json", return_value=candles):
            snapshot = fetch_market_snapshot("BTCUSDT", "1m", 100)

        self.assertEqual(snapshot.closed_closes, [100.0])
        self.assertEqual(snapshot.current_rate, 101.5)
        self.assertEqual(snapshot.recent_high, 103.0)
        self.assertEqual(snapshot.recent_low, 98.0)

    def test_single_pair_output_shows_current_rate_and_exact_levels(self):
        args = SimpleNamespace(
            symbol="DOGEUSDT",
            interval="1m",
            limit=100,
            fast=2,
            slow=3,
        )
        portfolio = PaperPortfolio(target_price=0.2, stop_loss_price=0.15)
        output = io.StringIO()
        with (
            patch(
                "AIBOT.fetch_market_snapshot",
                return_value=MarketSnapshot([0.17, 0.17, 0.17, 0.17, 0.17], 0.18),
            ),
            redirect_stdout(output),
        ):
            run_once(args, portfolio)

        self.assertIn("current rate=0.18", output.getvalue())
        self.assertIn("Target: 0.2 | Stop loss: 0.15", output.getvalue())


class PaperPortfolioTests(unittest.TestCase):
    def test_buy_respects_allocation_and_sell_accounts_for_fees(self):
        portfolio = PaperPortfolio(starting_cash=1000, fee_rate=0.01, max_allocation=0.1)

        self.assertIsNotNone(portfolio.execute("BUY", 100))
        self.assertAlmostEqual(portfolio.cash, 899)
        self.assertAlmostEqual(portfolio.quantity, 1)

        self.assertIsNotNone(portfolio.execute("SELL", 110))
        self.assertAlmostEqual(portfolio.cash, 1007.9)
        self.assertEqual(portfolio.quantity, 0)

    def test_hold_does_not_change_portfolio(self):
        portfolio = PaperPortfolio(starting_cash=250)

        self.assertIsNone(portfolio.execute("HOLD", 100))
        self.assertEqual(portfolio.cash, 250)
        self.assertEqual(portfolio.quantity, 0)

    def test_target_price_closes_open_paper_position(self):
        portfolio = PaperPortfolio(
            starting_cash=1000,
            fee_rate=0,
            max_allocation=0.1,
            target_price=105,
            stop_loss_price=95,
        )
        portfolio.execute("BUY", 100)

        result = portfolio.execute("HOLD", 104, high=106, low=102)

        self.assertIn("TARGET HIT", result)
        self.assertEqual(portfolio.quantity, 0)
        self.assertAlmostEqual(portfolio.cash, 1005)

    def test_stop_loss_closes_open_paper_position(self):
        portfolio = PaperPortfolio(
            starting_cash=1000,
            fee_rate=0,
            max_allocation=0.1,
            target_price=105,
            stop_loss_price=95,
        )
        portfolio.execute("BUY", 100)

        result = portfolio.execute("HOLD", 96, high=100, low=94)

        self.assertIn("STOP LOSS", result)
        self.assertEqual(portfolio.quantity, 0)
        self.assertAlmostEqual(portfolio.cash, 995)

    def test_skips_buy_when_target_is_already_reached(self):
        portfolio = PaperPortfolio(
            starting_cash=1000,
            target_price=99,
            stop_loss_price=95,
        )

        result = portfolio.execute("BUY", 100)

        self.assertIn("PAPER BUY SKIPPED", result)
        self.assertEqual(portfolio.quantity, 0)

    def test_skips_buy_when_stop_level_is_already_reached(self):
        portfolio = PaperPortfolio(
            starting_cash=1000,
            target_price=105,
            stop_loss_price=101,
        )

        result = portfolio.execute("BUY", 100)

        self.assertIn("PAPER BUY SKIPPED", result)
        self.assertEqual(portfolio.quantity, 0)

    def test_reports_target_hit_without_claiming_to_close_a_real_position(self):
        args = SimpleNamespace(
            symbol="DOGEUSDT",
            interval="1m",
            limit=100,
            fast=2,
            slow=3,
        )
        portfolio = PaperPortfolio(target_price=0.04825, stop_loss_price=0.04815)
        output = io.StringIO()
        with (
            patch(
                "AIBOT.fetch_market_snapshot",
                return_value=MarketSnapshot([0.0481] * 5, 0.04827),
            ),
            redirect_stdout(output),
        ):
            run_once(args, portfolio)

        self.assertIn("EMA signal=HOLD", output.getvalue())
        self.assertIn("TARGET ALREADY TOUCHED; no open paper position to close", output.getvalue())


if __name__ == "__main__":
    unittest.main()
