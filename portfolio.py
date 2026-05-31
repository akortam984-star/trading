"""
Simulated portfolio: tracks cash, positions, and trade history.
All trades logged to data/trades.jsonl and a human-readable data/summary.txt.
"""

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional


@dataclass
class Trade:
    symbol: str
    side: str          # "BUY" | "SELL"
    price: float
    qty: float         # in crypto units
    usd_value: float
    ts: float          # epoch seconds
    pnl: float = 0.0   # realized P&L on this trade (SELL only)


@dataclass
class Position:
    symbol: str
    qty: float = 0.0
    avg_cost: float = 0.0  # average entry price (USD)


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

    def buy(self, symbol: str, price: float, ts: float) -> Optional[Trade]:
        """Use all available cash to buy."""
        if self.cash < 1.0:
            return None
        usd_to_spend = self.cash
        qty = usd_to_spend / price
        pos = self._get_position(symbol)

        # Update avg cost
        total_qty = pos.qty + qty
        pos.avg_cost = (pos.qty * pos.avg_cost + qty * price) / total_qty
        pos.qty = total_qty
        self.cash -= usd_to_spend

        trade = Trade(symbol=symbol, side="BUY", price=price, qty=qty,
                      usd_value=usd_to_spend, ts=ts)
        self._record(trade)
        return trade

    def sell(self, symbol: str, price: float, ts: float) -> Optional[Trade]:
        """Sell entire position."""
        pos = self._get_position(symbol)
        if pos.qty <= 0:
            return None
        qty = pos.qty
        usd_received = qty * price
        pnl = (price - pos.avg_cost) * qty
        self.cash += usd_received
        pos.qty = 0.0
        pos.avg_cost = 0.0

        trade = Trade(symbol=symbol, side="SELL", price=price, qty=qty,
                      usd_value=usd_received, ts=ts, pnl=pnl)
        self._record(trade)
        return trade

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

    def flush_summary(self, current_prices: dict[str, float]):
        tv = self.total_value(current_prices)
        realized = self.realized_pnl()
        lines = [
            "=" * 50,
            f"  PORTFOLIO SUMMARY  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 50,
            f"  Starting capital : ${self.initial_cash:.2f}",
            f"  Cash             : ${self.cash:.4f}",
            f"  Total value      : ${tv:.4f}",
            f"  Realized P&L     : ${realized:+.4f}",
            f"  Total return     : {(tv - self.initial_cash) / self.initial_cash:+.2%}",
            "",
            "  Positions:",
        ]
        for sym, pos in self.positions.items():
            if pos.qty > 0:
                cp = current_prices.get(sym, 0)
                upnl = self.unrealized_pnl(sym, cp)
                lines.append(f"    {sym.upper()}: {pos.qty:.6f} @ avg ${pos.avg_cost:.2f}  "
                              f"(unrealized: ${upnl:+.4f})")
        lines += ["", f"  Total trades: {len(self.trades)}", "=" * 50, ""]
        text = "\n".join(lines)
        with open(self._summary_file, "w") as f:
            f.write(text)
        return text
