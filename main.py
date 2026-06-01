#!/usr/bin/env python3.11
"""
ETH Parabola Trader — Simulation Mode v2

Improvements: SG smoothing, dual-window trend filter, volume confirmation,
confidence-based sizing, stop-loss / take-profit / max-hold exits.

Usage:
    python main.py [options]
    python main.py --help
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

EVAL_INTERVAL = 1.0    # seconds between strategy evaluations
SUMMARY_INTERVAL = 30.0


def fmt_price(p: float) -> str:
    return f"${p:,.2f}"


def fmt_pnl(p: float) -> str:
    color = Fore.GREEN if p >= 0 else Fore.RED
    return f"{color}{p:+.4f}{Style.RESET_ALL}"


def fmt_ret(r: float) -> str:
    color = Fore.GREEN if r >= 0 else Fore.RED
    return f"{color}{r:+.2%}{Style.RESET_ALL}"


def print_trade(side: str, symbol: str, price: float, qty: float,
                usd: float, pnl: float | None = None, reason: str = ""):
    ts = datetime.now().strftime("%H:%M:%S")
    if side == "BUY":
        color = Fore.CYAN
    elif reason in ("stop_loss",):
        color = Fore.RED
    elif reason in ("take_profit",):
        color = Fore.GREEN
    else:
        color = Fore.YELLOW

    label = f"{side}" + (f"[{reason}]" if reason and side == "SELL" else "")
    msg = (f"[{ts}] {color}{label:<20}{Style.RESET_ALL} "
           f"{symbol.upper()}  price={fmt_price(price)}  "
           f"qty={qty:.6f}  ${usd:.2f}")
    if pnl is not None:
        msg += f"  P&L={fmt_pnl(pnl)}"
    print(msg)


def main():
    parser = argparse.ArgumentParser(description="ETH Parabola Trader (Simulation)")
    parser.add_argument("--cash", type=float, default=100.0)
    parser.add_argument("--symbol", type=str, default="eth")
    parser.add_argument("--window", type=int, default=30,
                        help="Short window ticks for entry signal (default 30)")
    parser.add_argument("--long-window", type=int, default=90,
                        help="Long window ticks for trend filter (default 90)")
    parser.add_argument("--cooldown", type=float, default=5.0)
    parser.add_argument("--min-r2", type=float, default=0.72)
    parser.add_argument("--bounce", type=float, default=0.0004)
    parser.add_argument("--stop-loss", type=float, default=0.003,
                        help="Hard stop from entry (default 0.003 = 0.3%%)")
    parser.add_argument("--take-profit", type=float, default=0.005,
                        help="Hard target from entry (default 0.005 = 0.5%%)")
    parser.add_argument("--trailing-stop", type=float, default=0.003,
                        help="Exit if price drops X%% from peak since entry (default 0.003)")
    parser.add_argument("--max-hold", type=float, default=90.0,
                        help="Time cap in seconds — only when entry trend is bearish (default 90)")
    parser.add_argument("--no-volume", action="store_true",
                        help="Disable volume confirmation filter")
    parser.add_argument("--volume-ratio", type=float, default=1.3,
                        help="Min volume spike ratio vs rolling avg (default 1.3)")
    args = parser.parse_args()

    symbol = args.symbol.lower() + "usdt"

    cfg = StrategyConfig(
        window=args.window,
        long_window=args.long_window,
        cooldown_s=args.cooldown,
        min_r2=args.min_r2,
        bounce_pct=args.bounce,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        trailing_stop_pct=args.trailing_stop,
        max_hold_s=args.max_hold,
        use_volume=not args.no_volume,
        volume_spike_ratio=args.volume_ratio,
    )
    strategy = ParabolaStrategy(cfg)
    portfolio = Portfolio(initial_cash=args.cash)
    max_history = max(600, args.long_window * 3)
    feed = PriceFeed(symbol=symbol, max_history=max_history)

    print(f"\n{Fore.WHITE}{'=' * 60}")
    print(f"  ETH Parabola Trader v2  [SIMULATION]")
    print(f"  Symbol      : {symbol.upper()}")
    print(f"  Capital     : ${args.cash:.2f}")
    print(f"  Windows     : {args.window} (signal) / {args.long_window} (trend)")
    print(f"  Stop-loss   : {args.stop_loss:.2%}  |  Take-profit: {args.take_profit:.2%}  |  Trailing: {args.trailing_stop:.2%}")
    print(f"  Max hold    : {args.max_hold:.0f}s (bearish entries only)")
    print(f"  Volume filt : {'ON (ratio=' + str(args.volume_ratio) + ')' if not args.no_volume else 'OFF'}")
    print(f"  Data        : data/trades.jsonl  |  data/summary.txt")
    print(f"{'=' * 60}{Style.RESET_ALL}\n")

    feed.start()

    print(f"Collecting {cfg.min_window} price ticks to warm up strategy...")
    last_report = 0
    while True:
        n = len(feed.get_snapshot())
        if n >= cfg.min_window:
            break
        if n != last_report:
            print(f"  {n}/{cfg.min_window} ticks", end="\r", flush=True)
            last_report = n
        time.sleep(0.3)
    print(f"  {cfg.min_window}/{cfg.min_window} ticks — ready at {fmt_price(feed.last_price)}\n")

    last_eval = 0.0
    last_summary = time.time()
    tick = 0

    def shutdown(sig, frame):
        print(f"\n{Fore.WHITE}Shutting down...{Style.RESET_ALL}")
        feed.stop()
        cp = feed.last_price or 0.0
        text = portfolio.flush_summary({symbol: cp})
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

        # ── Update peak price for trailing stop ───────────────────────
        portfolio.update_peak(symbol, current_price)

        # ── Risk exits (checked every tick, before new signals) ────────
        exit_reason = portfolio.check_exits(
            symbol, current_price, now,
            cfg.stop_loss_pct, cfg.take_profit_pct,
            cfg.trailing_stop_pct, cfg.max_hold_s
        )
        if exit_reason:
            trade = portfolio.sell(symbol, current_price, now, exit_reason=exit_reason)
            if trade:
                print_trade("SELL", symbol, current_price, trade.qty,
                            trade.usd_value, trade.pnl, reason=exit_reason)
                strategy.notify_trade(current_price)

        # ── Strategy signal ────────────────────────────────────────────
        sig, info = strategy.evaluate(snapshot, now)
        confidence = info.get("confidence", 1.0)
        trend_slope = info.get("trend_slope", 0.0)

        if tick % 5 == 0:
            pos = portfolio.positions.get(symbol)
            holding = pos and pos.qty > 0
            tv = portfolio.total_value({symbol: current_price})
            upnl = portfolio.unrealized_pnl(symbol, current_price)
            ret = (tv - portfolio.initial_cash) / portfolio.initial_cash
            ts_str = datetime.now().strftime("%H:%M:%S")
            trend_arrow = "↑" if trend_slope > 0.05 else "↓" if trend_slope < -0.05 else "→"
            peak_str = ""
            if holding and pos.peak_price > 0:
                slide = (pos.peak_price - current_price) / pos.peak_price
                peak_str = f"  peak=${pos.peak_price:.2f}(slide:{slide:.3%})"
            holding_str = f"  {Fore.YELLOW}HOLDING{Style.RESET_ALL}{peak_str}" if holding else ""
            print(
                f"[{ts_str}] {fmt_price(current_price)}  "
                f"total=${tv:.2f} ({fmt_ret(ret)})  "
                f"upnl={fmt_pnl(upnl)}  "
                f"cash=${portfolio.cash:.2f}  "
                f"r²={info.get('r2', 0):.2f}  trend{trend_arrow}"
                f"{holding_str}",
                flush=True
            )

        if sig == Signal.BUY:
            trade = portfolio.buy(symbol, current_price, now,
                                  confidence=confidence, trend_slope=trend_slope)
            if trade:
                print_trade("BUY", symbol, current_price, trade.qty, trade.usd_value)
                print(f"         confidence={confidence:.2f}  "
                      f"bounce={info.get('bounce', 0):.4%}  "
                      f"r²={info.get('r2', 0):.3f}  "
                      f"vertex {info.get('ticks_since_vertex', 0):.1f} ticks ago  "
                      f"vol_ok={info.get('volume_ok', '?')}")
                strategy.notify_trade(current_price)

        elif sig == Signal.SELL:
            trade = portfolio.sell(symbol, current_price, now, exit_reason="signal")
            if trade:
                print_trade("SELL", symbol, current_price, trade.qty,
                            trade.usd_value, trade.pnl, reason="signal")
                print(f"         drop={info.get('drop', 0):.4%}  "
                      f"r²={info.get('r2', 0):.3f}")
                strategy.notify_trade(current_price)

        if now - last_summary >= SUMMARY_INTERVAL:
            portfolio.flush_summary({symbol: current_price})
            last_summary = now


if __name__ == "__main__":
    main()
