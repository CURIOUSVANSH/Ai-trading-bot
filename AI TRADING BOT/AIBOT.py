"""Educational, paper-only crypto trading prototype.

This uses a simple EMA crossover as a replaceable baseline signal, not an AI
model. It reads public Binance spot candles and never submits real orders.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


Signal = Literal["BUY", "SELL", "HOLD"]
API_URL = "https://api.binance.com/api/v3/klines"
EXCHANGE_INFO_URL = "https://api.binance.com/api/v3/exchangeInfo"
VALID_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h",
    "8h", "12h", "1d", "3d", "1w", "1M",
}
METAL_TICKER_ALIASES = {
    "XAU": {"PAXG", "XAUT"},
    "XAG": {"KAG"},
}
COMMON_COIN_TICKERS = [
    "BTC",
    "ETH",
    "BNB",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "AVAX",
    "LINK",
    "DOT",
    "LTC",
    "SHIB",
]


class TerminalColor:
    RESET = "\033[0m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"


def supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def color(text: str, ansi_code: str) -> str:
    if not supports_color():
        return text
    return f"{ansi_code}{text}{TerminalColor.RESET}"


def clear_screen() -> None:
    if supports_color():
        print("\033[H\033[2J", end="")


class MarketDataError(RuntimeError):
    """Raised when public market data cannot be fetched or validated."""


@dataclass(frozen=True)
class MarketSnapshot:
    closed_closes: list[float]
    current_rate: float
    recent_high: float | None = None
    recent_low: float | None = None


def _get_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "paper-crypto-bot/1.0"})
    try:
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code in (418, 429):
            raise MarketDataError(
                "Binance rate-limited this scan. Wait a little before trying again."
            ) from exc
        raise MarketDataError(f"Binance returned HTTP {exc.code}: {exc.reason}") from exc
    except (URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MarketDataError(f"Could not retrieve market data: {exc}") from exc


def parse_spot_markets(exchange_info: object) -> list[tuple[str, str, str]]:
    """Return active spot pairs as (symbol, base asset, quote asset)."""
    if not isinstance(exchange_info, dict) or not isinstance(exchange_info.get("symbols"), list):
        raise MarketDataError("Binance returned malformed exchange information.")
    markets = {
        (market["symbol"], market["baseAsset"], market["quoteAsset"])
        for market in exchange_info["symbols"]
        if isinstance(market, dict)
        and market.get("status") == "TRADING"
        and market.get("isSpotTradingAllowed") is True
        and isinstance(market.get("symbol"), str)
        and isinstance(market.get("baseAsset"), str)
        and isinstance(market.get("quoteAsset"), str)
    }
    if not markets:
        raise MarketDataError("No active Binance Spot pairs were found.")
    return sorted(markets)


def parse_usdt_symbols(exchange_info: object) -> list[str]:
    """Select active spot symbols quoted in USDT from Binance exchange info."""
    symbols = [
        symbol
        for symbol, _base_asset, quote_asset in parse_spot_markets(exchange_info)
        if quote_asset == "USDT"
    ]
    if not symbols:
        raise MarketDataError("No active Binance USDT spot pairs were found.")
    return symbols


def fetch_usdt_symbols() -> list[str]:
    exchange_info = _get_json(EXCHANGE_INFO_URL)
    return parse_usdt_symbols(exchange_info)


def fetch_spot_markets() -> list[tuple[str, str, str]]:
    exchange_info = _get_json(EXCHANGE_INFO_URL)
    return parse_spot_markets(exchange_info)


def search_spot_symbols(
    ticker: str,
    markets: list[tuple[str, str, str]],
) -> list[str]:
    base_assets = METAL_TICKER_ALIASES.get(ticker, set()) | {ticker}
    return sorted(
        symbol
        for symbol, base_asset, _quote_asset in markets
        if base_asset in base_assets
    )


def search_usdt_symbols(
    ticker: str,
    markets: list[tuple[str, str, str]],
) -> list[str]:
    base_assets = METAL_TICKER_ALIASES.get(ticker, set()) | {ticker}
    return sorted(
        symbol
        for symbol, base_asset, quote_asset in markets
        if base_asset in base_assets and quote_asset == "USDT"
    )


def fetch_market_snapshot(symbol: str, interval: str, limit: int) -> MarketSnapshot:
    """Fetch closed candles for signals and the latest candle rate for display."""
    query = urlencode({"symbol": symbol.upper(), "interval": interval, "limit": limit})
    candles = _get_json(f"{API_URL}?{query}")

    if not isinstance(candles, list) or len(candles) < 2:
        raise MarketDataError("The exchange returned too few candles.")

    try:
        closes = [float(candle[4]) for candle in candles[:-1]]
        current_rate = float(candles[-1][4])
        recent_high = max(float(candle[2]) for candle in candles[-2:])
        recent_low = min(float(candle[3]) for candle in candles[-2:])
    except (IndexError, TypeError, ValueError) as exc:
        raise MarketDataError("The exchange returned malformed candle data.") from exc

    if any(
        not math.isfinite(price) or price <= 0
        for price in [*closes, current_rate, recent_high, recent_low]
    ):
        raise MarketDataError("The exchange returned an invalid closing price.")
    return MarketSnapshot(closes, current_rate, recent_high, recent_low)


def _ema(values: list[float], period: int) -> list[float]:
    multiplier = 2 / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append((value - result[-1]) * multiplier + result[-1])
    return result


def crossover_signal(closes: list[float], fast: int, slow: int) -> Signal:
    """Return BUY/SELL only when the fast EMA crosses the slow EMA."""
    if fast < 1 or slow <= fast:
        raise ValueError("EMA periods must satisfy 1 <= fast < slow.")
    if len(closes) < slow + 1:
        raise ValueError(f"Need at least {slow + 1} closed candles for this strategy.")
    if any(not math.isfinite(price) or price <= 0 for price in closes):
        raise ValueError("Closing prices must be finite and greater than zero.")

    fast_ema = _ema(closes, fast)
    slow_ema = _ema(closes, slow)
    if fast_ema[-2] <= slow_ema[-2] and fast_ema[-1] > slow_ema[-1]:
        return "BUY"
    if fast_ema[-2] >= slow_ema[-2] and fast_ema[-1] < slow_ema[-1]:
        return "SELL"
    return "HOLD"


def ema_early_warning(
    closes: list[float],
    fast: int,
    slow: int,
    proximity_pct: float = 0.1,
) -> str | None:
    """Warn when EMA lines are close and converging, before a crossover."""
    if fast < 1 or slow <= fast:
        raise ValueError("EMA periods must satisfy 1 <= fast < slow.")
    if not math.isfinite(proximity_pct) or proximity_pct <= 0:
        raise ValueError("Warning proximity must be a positive finite percentage.")
    if len(closes) < slow + 1:
        raise ValueError(f"Need at least {slow + 1} closed candles for this warning.")
    if any(not math.isfinite(price) or price <= 0 for price in closes):
        raise ValueError("Closing prices must be finite and greater than zero.")

    fast_ema = _ema(closes, fast)
    slow_ema = _ema(closes, slow)
    previous_gap = fast_ema[-2] - slow_ema[-2]
    current_gap = fast_ema[-1] - slow_ema[-1]
    gap_pct = abs(current_gap) / slow_ema[-1] * 100
    if gap_pct > proximity_pct:
        return None
    if previous_gap < 0 and current_gap < 0 and current_gap > previous_gap:
        return "potential upward EMA crossover"
    if previous_gap > 0 and current_gap > 0 and current_gap < previous_gap:
        return "potential downward EMA crossover"
    return None


@dataclass
class PaperPortfolio:
    starting_cash: float = 10_000.0
    fee_rate: float = 0.001
    max_allocation: float = 0.10
    target_price: float | None = None
    stop_loss_price: float | None = None
    cash: float = 0.0
    quantity: float = 0.0
    entry_price: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.starting_cash) or self.starting_cash <= 0:
            raise ValueError("Starting cash must be a positive finite amount.")
        if not 0 <= self.fee_rate < 1:
            raise ValueError("Fee rate must be between 0 and 1.")
        if not 0 < self.max_allocation <= 1:
            raise ValueError("Maximum allocation must be greater than 0 and at most 1.")
        if (self.target_price is None) != (self.stop_loss_price is None):
            raise ValueError("Set both target price and stop-loss price, or neither.")
        for label, price in (
            ("Target price", self.target_price),
            ("Stop-loss price", self.stop_loss_price),
        ):
            if price is not None and (not math.isfinite(price) or price <= 0):
                raise ValueError(f"{label} must be a positive finite price.")
        self.cash = self.starting_cash

    def execute(
        self,
        signal: Signal,
        price: float,
        high: float | None = None,
        low: float | None = None,
    ) -> str | None:
        """Simulate orders and monitor configured levels; never sends real orders."""
        if not math.isfinite(price) or price <= 0:
            raise ValueError("Price must be finite and greater than zero.")
        observed_high = price if high is None else high
        observed_low = price if low is None else low
        if self.quantity > 0:
            if self.stop_loss_price is not None and observed_low <= self.stop_loss_price:
                # If both levels were touched in the sampled candles, assume the adverse one first.
                fill_price = min(price, self.stop_loss_price)
                return self._close_position(fill_price, "STOP LOSS")
            if self.target_price is not None and observed_high >= self.target_price:
                fill_price = max(price, self.target_price)
                return self._close_position(fill_price, "TARGET HIT")
            if signal == "SELL":
                return self._close_position(price, "EMA SELL SIGNAL")
            return None

        if signal == "BUY":
            if self.target_price is not None and self.target_price <= price:
                return "PAPER BUY SKIPPED (target price already reached)"
            if self.stop_loss_price is not None and self.stop_loss_price >= price:
                return "PAPER BUY SKIPPED (stop-loss level already reached)"
            notional = min(
                self.cash / (1 + self.fee_rate),
                self.cash * self.max_allocation,
            )
            if notional <= 0:
                return None
            self.quantity = notional / price
            self.entry_price = price
            self.cash -= notional * (1 + self.fee_rate)
            return f"PAPER BUY {self.quantity:.8f} at {price:.2f}"
        return None

    def _close_position(self, price: float, reason: str) -> str:
        proceeds = self.quantity * price * (1 - self.fee_rate)
        sold_quantity = self.quantity
        self.quantity = 0.0
        self.entry_price = None
        self.cash += proceeds
        return f"PAPER SELL {sold_quantity:.8f} at {price:.8g} ({reason})"

    def equity(self, price: float) -> float:
        return self.cash + self.quantity * price

    def status(
        self,
        price: float,
        high: float | None = None,
        low: float | None = None,
    ) -> str:
        if self.quantity > 0:
            return "Open paper position; target/stop levels not reached."
        observed_high = price if high is None else high
        observed_low = price if low is None else low
        if self.target_price is not None and observed_high >= self.target_price:
            return "TARGET ALREADY TOUCHED; no open paper position to close."
        if self.stop_loss_price is not None and observed_low <= self.stop_loss_price:
            return "STOP LEVEL REACHED; no open paper position to close."
        if self.target_price is not None:
            return "No open paper position; target/stop are not armed until a PAPER BUY."
        return "No open paper position."


def run_once(args: argparse.Namespace, portfolio: PaperPortfolio) -> None:
    market = fetch_market_snapshot(args.symbol, args.interval, args.limit)
    signal = crossover_signal(market.closed_closes, args.fast, args.slow)
    price = market.current_rate
    trade = portfolio.execute(
        signal,
        price,
        high=market.recent_high,
        low=market.recent_low,
    )

    print(
        f"{args.symbol.upper()} {args.interval} | current rate={price:.8g} | "
        f"EMA signal={color(signal, {'BUY': TerminalColor.GREEN, 'SELL': TerminalColor.RED, 'HOLD': TerminalColor.CYAN}[signal])}"
    )
    print(
        "Paper action: "
        + (
            trade
            or portfolio.status(price, high=market.recent_high, low=market.recent_low)
        )
    )
    if portfolio.target_price is not None and portfolio.stop_loss_price is not None:
        print(
            f"Target: {portfolio.target_price:.8g} | "
            f"Stop loss: {portfolio.stop_loss_price:.8g}"
        )
    if portfolio.entry_price is not None:
        print(f"Paper entry: {portfolio.entry_price:.8g}")
    print(
        f"Paper cash: {portfolio.cash:.2f} | "
        f"asset quantity: {portfolio.quantity:.8f} | "
        f"equity: {portfolio.equity(price):.2f}"
    )


def scan_symbols(
    args: argparse.Namespace,
    symbols: list[str],
    description: str,
    active_alerts: dict[str, str] | None = None,
) -> None:
    print(
        f"Scanning {len(symbols)} {description}. "
        "This can take a few minutes; this scan does not place orders."
    )
    counts: dict[Signal, int] = {"BUY": 0, "SELL": 0, "HOLD": 0}
    skipped = 0

    for index, symbol in enumerate(symbols):
        if index:
            time.sleep(0.1)
        try:
            market = fetch_market_snapshot(symbol, args.interval, args.limit)
        except MarketDataError as exc:
            raise MarketDataError(f"Scan stopped at {symbol}: {exc}") from exc
        if len(market.closed_closes) < args.slow + 1:
            skipped += 1
            print(
                f"{symbol} | current rate={market.current_rate:.8g} | "
                "insufficient candle history; skipped"
            )
            continue
        signal = crossover_signal(market.closed_closes, args.fast, args.slow)
        warning = ema_early_warning(
            market.closed_closes,
            args.fast,
            args.slow,
            getattr(args, "warning_gap_pct", 0.1),
        )
        if warning:
            if active_alerts is None or active_alerts.get(symbol) != warning:
                print(
                    color(
                        f"EARLY WARNING {symbol}: {warning} "
                        "(indicator-based; not a guaranteed prediction)",
                        TerminalColor.YELLOW + TerminalColor.BOLD,
                    )
                )
            if active_alerts is not None:
                active_alerts[symbol] = warning
        elif active_alerts is not None:
            active_alerts.pop(symbol, None)
        counts[signal] += 1
        signal_ansi = {
            "BUY": TerminalColor.GREEN,
            "SELL": TerminalColor.RED,
            "HOLD": TerminalColor.CYAN,
        }[signal]
        print(
            f"{symbol} | current rate={market.current_rate:.8g} | "
            f"signal={color(signal, signal_ansi)}"
        )

    scanned = sum(counts.values())
    print(
        "Scan complete: "
        f"{scanned} checked | "
        f"BUY: {color(str(counts['BUY']), TerminalColor.GREEN)} | "
        f"SELL: {color(str(counts['SELL']), TerminalColor.RED)} | "
        f"HOLD: {color(str(counts['HOLD']), TerminalColor.CYAN)}."
    )
    if skipped:
        print(f"Skipped {skipped} pairs without enough candle history.")


def run_market_scan(args: argparse.Namespace) -> None:
    scan_symbols(args, fetch_usdt_symbols(), "active Binance USDT spot pairs")


def run_search(args: argparse.Namespace) -> None:
    ticker = args.search
    symbols = search_spot_symbols(ticker, fetch_spot_markets())
    if not symbols:
        if ticker == "XAG":
            raise MarketDataError(
                "Binance Spot currently has no active pairs for a silver-backed "
                "token (XAG/KAG)."
            )
        raise MarketDataError(
            f"No active Binance Spot pairs found for ticker {ticker}. "
            "Enter the coin ticker, such as DOGE or ETH."
        )
    aliases = METAL_TICKER_ALIASES.get(ticker)
    if aliases:
        print(f"Found Binance Spot pairs for {ticker} token(s): {', '.join(symbols)}")
    else:
        print(f"Found Binance Spot pairs for {ticker}: {', '.join(symbols)}")
    scan_symbols(args, symbols, f"Binance Spot pairs for {ticker}")


def run_watchlist(
    args: argparse.Namespace,
    active_alerts: dict[str, str] | None = None,
) -> None:
    markets = fetch_spot_markets()
    symbols: list[str] = []
    for ticker in args.coins:
        matches = search_usdt_symbols(ticker, markets)
        if matches:
            print(f"{ticker} -> {', '.join(matches)}")
            symbols.extend(matches)
        elif ticker == "XAG":
            print("XAG -> no active Binance USDT pair for a silver-backed token")
        else:
            print(f"{ticker} -> no active Binance USDT spot pair found")
    scan_symbols(
        args,
        symbols,
        "requested Binance USDT spot pairs",
        active_alerts=active_alerts,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-only crypto EMA crossover bot.")
    parser.add_argument("--symbol", help="Scan one spot symbol")
    parser.add_argument(
        "--all-usdt",
        action="store_true",
        help="Scan every active Binance USDT spot pair (signals only)",
    )
    parser.add_argument(
        "--search",
        help="Find and scan active Binance Spot pairs for a coin ticker (e.g. DOGE or XAU)",
    )
    parser.add_argument(
        "--coins",
        nargs="+",
        metavar="TICKER",
        help="Check several tickers together using Binance USDT pairs",
    )
    parser.add_argument("--interval", default="1m", help="Candle interval (default: 1m)")
    parser.add_argument("--fast", type=int, default=12, help="Fast EMA period")
    parser.add_argument("--slow", type=int, default=26, help="Slow EMA period")
    parser.add_argument(
        "--warning-gap-pct",
        type=float,
        default=0.1,
        help="EMA proximity for early-warning alerts, as a percentage (default: 0.1)",
    )
    parser.add_argument("--limit", type=int, default=100, help="Candles to request (max: 1000)")
    parser.add_argument("--paper-cash", type=float, default=10_000.0, help="Starting simulated cash")
    parser.add_argument(
        "--target-price",
        type=float,
        help="Exact paper take-profit price (requires --stop-loss-price and --symbol)",
    )
    parser.add_argument(
        "--stop-loss-price",
        type=float,
        help="Exact paper stop-loss price (requires --target-price and --symbol)",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Keep polling continuously (default behavior)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run only one scan and exit",
    )
    parser.add_argument("--poll-seconds", type=float, default=10.0, help="Delay between polls in loop mode")
    args = parser.parse_args()

    if args.search:
        args.search = args.search.strip().upper()
        if not args.search.isalnum():
            parser.error("--search must be a coin ticker, such as DOGE or ETH")
    if args.coins:
        args.coins = [ticker.strip().upper() for ticker in args.coins]
        if any(not ticker.isalnum() for ticker in args.coins):
            parser.error("--coins values must be tickers, such as BTC or XAU")
        args.coins = list(dict.fromkeys(args.coins))
    if args.search and (args.symbol or args.all_usdt or args.coins):
        parser.error("--search cannot be used together with --symbol, --all-usdt, or --coins")
    if args.coins and (args.symbol or args.all_usdt):
        parser.error("--coins cannot be used together with --symbol or --all-usdt")
    if args.all_usdt and args.symbol:
        parser.error("--symbol cannot be used together with --all-usdt")
    has_target = args.target_price is not None
    has_stop_loss = args.stop_loss_price is not None
    if has_target != has_stop_loss:
        parser.error("--target-price and --stop-loss-price must be used together")
    if has_target and (not args.symbol or args.search or args.all_usdt or args.coins):
        parser.error("Exact target/stop prices require one explicit --symbol pair")
    if has_target and not args.loop:
        parser.error("Use --loop so the bot can monitor the target and stop-loss prices")
    for label, price in (
        ("--target-price", args.target_price),
        ("--stop-loss-price", args.stop_loss_price),
    ):
        if price is not None and (not math.isfinite(price) or price <= 0):
            parser.error(f"{label} must be a positive finite number")
    if not args.symbol and not args.search and not args.all_usdt and not args.coins:
        args.coins = COMMON_COIN_TICKERS.copy()
    args.loop = not args.once
    if args.interval not in VALID_INTERVALS:
        parser.error(f"Unsupported interval: {args.interval}")
    if not 1 <= args.limit <= 1000:
        parser.error("--limit must be between 1 and 1000")
    if args.fast < 1 or args.slow <= args.fast:
        parser.error("EMA periods must satisfy 1 <= --fast < --slow")
    if not math.isfinite(args.warning_gap_pct) or args.warning_gap_pct <= 0:
        parser.error("--warning-gap-pct must be a positive finite number")
    if args.limit < args.slow + 2:
        parser.error("--limit must be at least --slow + 2")
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be a positive finite number")
    return args


def _wait_for_next_poll(cycle_started_at: float, interval: float) -> None:
    remaining = interval - (time.monotonic() - cycle_started_at)
    if remaining > 0:
        time.sleep(remaining)


def main() -> int:
    args = parse_args()
    active_alerts: dict[str, str] = {}
    portfolio = PaperPortfolio(
        starting_cash=args.paper_cash,
        target_price=args.target_price,
        stop_loss_price=args.stop_loss_price,
    )
    try:
        while True:
            cycle_started_at = time.monotonic()
            if args.loop:
                clear_screen()
                print(
                    color(
                        f"Crypto signal monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                        TerminalColor.BOLD + TerminalColor.CYAN,
                    )
                )
            if args.all_usdt:
                run_market_scan(args)
            elif args.coins:
                run_watchlist(args, active_alerts)
            elif args.search:
                run_search(args)
            else:
                run_once(args, portfolio)
            if not args.loop:
                return 0
            _wait_for_next_poll(cycle_started_at, args.poll_seconds)
    except (MarketDataError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Paper portfolio state was not saved.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
