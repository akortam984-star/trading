#!/usr/bin/env python3
"""
ETH Parabola Trader — Simulation Mode
Streams live Binance prices, detects parabolic dips/peaks, and simulates trades.

Usage:
    python main.py [--cash 100] [--symbol eth]
"""

import argparse
import signal
import sys
import time
from datetime import datetime

from colorama import Fore, Style, init as colorama_init

from portfolio import Portfolio
from price_feed import PriceFeed
from strategy import ParabolaStrategy, StrategyConfig, Signal

colorama_init(autoreset=True)


# ── Config ──────────────────────────────────────────────────────────────────

EVAL_INTERVAL = 1.0  # seconds between strategy evaluations
SUMMARY_INTERVAL = 30.0  # seconds between summary file flushes


def fmt_price(p: float) -> str:
    return f"${p:,.2f}"


def fmt_pnl(p: float) -> str:
    color = Fore.GREEN if p >= 0 else Fore.RED
    return f"{color}{p:+.4f}{Style.RESET_ALL}"


def print_trade(side: str, symbol: str, price: float, qty: float, pnl: float | None = None):
    ts = datetime.now().strftime("%H:%M:%S")
    color = Fore.CYAN if side == "BUY" else Fore.YELLOW
    msg = (f"[{ts}] {color}{side:4s}{Style.RESET_ALL}  "
           f"{symbol.upper()}  price={fmt_price(price)}  qty={qty:.6f}")
    if pnl is not None:
        msg += f"  P&L={fmt_pnl(pnl)}"
    print(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cash", type=float, default=100.0)
    parser.add_argument("--symbol", type=str, default="eth")
    parser.add_argument("--window", type=int, default=30,
                        help="Parabola fit window (price ticks)")
    parser.add_argument("--cooldown", type=float, default=5.0,
                        help="Seconds between trades")
    parser.add_argument("--min-r2", type=float, default=0.70,
                        help="Min R² for parabola fit")
    parser.add_argument("--bounce", type=float, default=0.0005,
                        help="Min bounce fraction from vertex to signal")
    args = parser.parse_args()

    symbol = args.symbol.lower() + "usdt"

    cfg = StrategyConfig(
        window=args.window,
        cooldown_s=args.cooldown,
        min_r2=args.min_r2,
        bounce_pct=args.bounce,
    )
    strategy = ParabolaStrategy(cfg)
    portfolio = Portfolio(initial_cash=args.cash)
    feed = PriceFeed(symbol=symbol, max_history=max(300, args.window * 3))

    print(f"\n{Fore.WHITE}{'=' * 55}")
    print(f"  ETH Parabola Trader  [SIMULATION]")
    print(f"  Symbol  : {symbol.upper()}")
    print(f"  Capital : ${args.cash:.2f}")
    print(f"  Window  : {args.window} ticks  |  Cooldown: {args.cooldown}s")
    print(f"  Data    : data/trades.jsonl  |  data/summary.txt")
    print(f"{'=' * 55}{Style.RESET_ALL}\n")

    feed.start()

    # Wait for initial data
    print("Waiting for price data...", end="", flush=True)
    while len(feed.get_snapshot()) < cfg.min_window:
        time.sleep(0.2)
        print(".", end="", flush=True)
    print(f" ready at {fmt_price(feed.last_price)}\n")

    last_eval = 0.0
    last_summary = time.time()
    tick = 0

    def shutdown(sig, frame):
        print(f"\n{Fore.WHITE}Shutting down...{Style.RESET_ALL}")
        feed.stop()
        text = portfolio.flush_summary({symbol: feed.last_price or 0})
        print(text)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        now = time.time()

        if now - last_eval < EVAL_INTERVAL:
            time.sleep(0.05)
            continue
        last_eval = now
        tick += 1

        snapshot = feed.get_snapshot()
        current_price = feed.last_price
        if not current_price or len(snapshot) < cfg.min_window:
            continue

        sig, info = strategy.evaluate(snapshot, now)

        # Status line every 5 ticks
        if tick % 5 == 0:
            tv = portfolio.total_value({symbol: current_price})
            upnl = portfolio.unrealized_pnl(symbol, current_price)
            ret = (tv - portfolio.initial_cash) / portfolio.initial_cash
            ts = datetime.now().strftime("%H:%M:%S")
            r2_str = f"r²={info.get('r2', 0):.2f}" if "r2" in info else ""
            print(f"[{ts}] price={fmt_price(current_price)}  "
                  f"total=${tv:.2f} ({ret:+.2%})  "
                  f"unrealized={fmt_pnl(upnl)}  "
                  f"cash=${portfolio.cash:.2f}  {r2_str}",
                  flush=True)

        if sig == Signal.BUY:
            trade = portfolio.buy(symbol, current_price, now)
            if trade:
                print_trade("BUY", symbol, current_price, trade.qty)
                reason = info.get("reason", "")
                print(f"         reason: {reason}  bounce={info.get('bounce', 0):.4%}")

        elif sig == Signal.SELL:
            trade = portfolio.sell(symbol, current_price, now)
            if trade:
                print_trade("SELL", symbol, current_price, trade.qty, trade.pnl)
                reason = info.get("reason", "")
                print(f"         reason: {reason}  drop={info.get('drop', 0):.4%}")

        # Periodic summary flush
        if now - last_summary >= SUMMARY_INTERVAL:
            portfolio.flush_summary({symbol: current_price})
            last_summary = now


if __name__ == "__main__":
    main()
