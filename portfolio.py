"""
Simulated portfolio: tracks cash, positions, and trade history.

Exit logic:
  - stop_loss:      price drops X% from entry
  - take_profit:    price rises X% from entry
  - trailing_stop:  price drops X% from the peak seen since entry
                    (lets winners run, cuts reversals — replaces max_hold in uptrends)
  - max_hold:       time cap, ONLY used when trend is bearish at entry
"""

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


@dataclass
class Trade:
    symbol: str
    side: str
    price: float
    qty: float
    usd_value: float
    ts: float
    pnl: float = 0.0
    exit_reason: str = ""


@dataclass
class Position:
    symbol: str
    qty: float = 0.0
    avg_cost: float = 0.0
    entry_ts: float = 0.0
    peak_price: float = 0.0      # highest price seen since entry
    entry_trend: float = 0.0     # trend_slope at time of entry


class Portfolio:
    def __init__(self, initial_cash: float = 100.0, data_dir: str = "data"):
        self.cash = initial_cash
        self.initial_cash = initial_cash
        self.positions: dict[str, Position] = {}
        self.trades: list[Trade] = []
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self._trades_file = os.path.join(data_dir, "trades.jsonl")
        self._summary_file = os.path.join(data_dir, "summary.txt")

    def _get_position(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
        return self.positions[symbol]

    def buy(self, symbol: str, price: float, ts: float,
            confidence: float = 1.0, trend_slope: float = 0.0) -> Optional[Trade]:
        if self.cash < 1.0:
            return None
        usd_to_spend = max(1.0, min(self.cash * confidence, self.cash))
        qty = usd_to_spend / price
        pos = self._get_position(symbol)

        total_qty = pos.qty + qty
        pos.avg_cost = (pos.qty * pos.avg_cost + qty * price) / total_qty
        pos.qty = total_qty
        pos.entry_ts = ts
        pos.peak_price = price
        pos.entry_trend = trend_slope
        self.cash -= usd_to_spend

        trade = Trade(symbol=symbol, side="BUY", price=price, qty=qty,
                      usd_value=usd_to_spend, ts=ts)
        self._record(trade)
        return trade

    def sell(self, symbol: str, price: float, ts: float,
             exit_reason: str = "signal") -> Optional[Trade]:
        pos = self._get_position(symbol)
        if pos.qty <= 0:
            return None
        qty = pos.qty
        usd_received = qty * price
        pnl = (price - pos.avg_cost) * qty
        self.cash += usd_received
        pos.qty = 0.0
        pos.avg_cost = 0.0
        pos.entry_ts = 0.0
        pos.peak_price = 0.0
        pos.entry_trend = 0.0

        trade = Trade(symbol=symbol, side="SELL", price=price, qty=qty,
                      usd_value=usd_received, ts=ts, pnl=pnl,
                      exit_reason=exit_reason)
        self._record(trade)
        return trade

    def update_peak(self, symbol: str, current_price: float):
        """Call every tick to track the highest price since entry."""
        pos = self.positions.get(symbol)
        if pos and pos.qty > 0 and current_price > pos.peak_price:
            pos.peak_price = current_price

    def check_exits(self, symbol: str, current_price: float, now: float,
                    stop_loss_pct: float, take_profit_pct: float,
                    trailing_stop_pct: float, max_hold_s: float) -> Optional[str]:
        """
        Priority order:
          1. stop_loss      — hard floor from entry price
          2. take_profit    — hard ceiling from entry price
          3. trailing_stop  — drop from peak (lets winners run)
          4. max_hold       — time cap, only when entry trend was bearish
        """
        pos = self.positions.get(symbol)
        if not pos or pos.qty <= 0 or pos.avg_cost <= 0:
            return None

        ret_from_entry = (current_price - pos.avg_cost) / pos.avg_cost

        if ret_from_entry <= -stop_loss_pct:
            return "stop_loss"

        if ret_from_entry >= take_profit_pct:
            return "take_profit"

        if pos.peak_price > 0:
            drop_from_peak = (pos.peak_price - current_price) / pos.peak_price
            if drop_from_peak >= trailing_stop_pct:
                return "trailing_stop"

        # Max hold only applies when we entered into a downtrend
        if pos.entry_trend < -0.05 and pos.entry_ts > 0:
            if (now - pos.entry_ts) >= max_hold_s:
                return "max_hold"

        return None

    def _record(self, trade: Trade):
        self.trades.append(trade)
        with open(self._trades_file, "a") as f:
            f.write(json.dumps(asdict(trade)) + "\n")

    def unrealized_pnl(self, symbol: str, current_price: float) -> float:
        pos = self.positions.get(symbol)
        if not pos or pos.qty == 0:
            return 0.0
        return (current_price - pos.avg_cost) * pos.qty

    def total_value(self, prices: dict[str, float]) -> float:
        value = self.cash
        for sym, pos in self.positions.items():
            if pos.qty > 0 and sym in prices:
                value += pos.qty * prices[sym]
        return value

    def realized_pnl(self) -> float:
        return sum(t.pnl for t in self.trades if t.side == "SELL")

    def win_rate(self) -> float:
        sells = [t for t in self.trades if t.side == "SELL"]
        if not sells:
            return 0.0
        return sum(1 for t in sells if t.pnl > 0) / len(sells)

    def flush_summary(self, current_prices: dict[str, float]) -> str:
        tv = self.total_value(current_prices)
        realized = self.realized_pnl()
        sells = [t for t in self.trades if t.side == "SELL"]
        exit_counts: dict[str, int] = {}
        for t in sells:
            exit_counts[t.exit_reason] = exit_counts.get(t.exit_reason, 0) + 1

        lines = [
            "=" * 55,
            f"  PORTFOLIO SUMMARY  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 55,
            f"  Starting capital : ${self.initial_cash:.2f}",
            f"  Cash             : ${self.cash:.4f}",
            f"  Total value      : ${tv:.4f}",
            f"  Realized P&L     : ${realized:+.4f}",
            f"  Total return     : {(tv - self.initial_cash) / self.initial_cash:+.2%}",
            f"  Win rate         : {self.win_rate():.1%}  ({len(sells)} closed trades)",
            "",
            "  Exit breakdown:",
        ]
        for reason, count in sorted(exit_counts.items()):
            lines.append(f"    {reason:<16}: {count}")
        lines.append("")
        lines.append("  Positions:")
        for sym, pos in self.positions.items():
            if pos.qty > 0:
                cp = current_prices.get(sym, 0)
                upnl = self.unrealized_pnl(sym, cp)
                ret_pct = (cp - pos.avg_cost) / pos.avg_cost if pos.avg_cost else 0
                drop_from_peak = ((pos.peak_price - cp) / pos.peak_price
                                  if pos.peak_price > 0 else 0)
                lines.append(
                    f"    {sym.upper()}: {pos.qty:.6f} @ avg ${pos.avg_cost:.2f}  "
                    f"cur=${cp:.2f} ({ret_pct:+.3%})  "
                    f"peak=${pos.peak_price:.2f} (slide:{drop_from_peak:.3%})  "
                    f"unrealized=${upnl:+.4f}"
                )
        lines += ["", f"  Total trades: {len(self.trades)}", "=" * 55, ""]
        text = "\n".join(lines)
        with open(self._summary_file, "w") as f:
            f.write(text)
        return text
