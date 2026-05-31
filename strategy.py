"""
Parabola vertex strategy.

Uses a rolling window of recent prices, fits a quadratic y = a*t^2 + b*t + c,
and signals:
  BUY  — vertex is a minimum (a > 0) AND price has bounced above vertex
  SELL — vertex is a maximum (a < 0) AND price has dropped below vertex

Additional guards:
  - Minimum window size before signalling
  - Cooldown between trades
  - Only trade within a configured price range (max_move_pct)
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class StrategyConfig:
    window: int = 30          # number of price ticks for parabola fit
    min_window: int = 15      # min ticks before we trust a fit
    cooldown_s: float = 5.0   # seconds between any two signals
    min_r2: float = 0.70      # minimum R² for parabola to be "good"
    bounce_pct: float = 0.005 # price must bounce ≥0.05% from vertex to confirm
    max_move_pct: float = 0.03 # ignore moves >3% (likely news spike, not parabola)
    curvature_min: float = 1e-8  # |a| must be at least this to count


class ParabolaStrategy:
    def __init__(self, config: StrategyConfig | None = None):
        self.cfg = config or StrategyConfig()
        self._last_signal_ts: float = 0.0
        self._last_signal: Signal = Signal.HOLD

    def _fit(self, prices: list[float]) -> tuple[float, float, float, float]:
        """Fit quadratic to prices. Returns (a, b, c, r2)."""
        n = len(prices)
        t = np.arange(n, dtype=float)
        coeffs = np.polyfit(t, prices, 2)
        a, b, c = coeffs
        fitted = np.polyval(coeffs, t)
        ss_res = np.sum((np.array(prices) - fitted) ** 2)
        ss_tot = np.sum((np.array(prices) - np.mean(prices)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return a, b, c, r2

    def evaluate(self, snapshot: list[dict], now: float) -> tuple[Signal, dict]:
        """
        snapshot: list of {"price": float, "ts": float} newest-last
        Returns (Signal, info_dict)
        """
        info = {}
        if len(snapshot) < self.cfg.min_window:
            return Signal.HOLD, {"reason": "not enough data"}

        window = snapshot[-self.cfg.window:]
        prices = [p["price"] for p in window]
        current_price = prices[-1]

        # Sanity: reject extreme moves
        price_range = (max(prices) - min(prices)) / min(prices)
        if price_range > self.cfg.max_move_pct:
            return Signal.HOLD, {"reason": f"move too large: {price_range:.3%}"}

        a, b, c, r2 = self._fit(prices)
        info.update({"a": a, "b": b, "c": c, "r2": r2})

        if r2 < self.cfg.min_r2:
            return Signal.HOLD, {**info, "reason": f"poor fit r2={r2:.3f}"}

        if abs(a) < self.cfg.curvature_min:
            return Signal.HOLD, {**info, "reason": "flat parabola"}

        # Vertex index and value
        n = len(window)
        t_vertex = -b / (2 * a)
        vertex_price = a * t_vertex**2 + b * t_vertex + c
        info["vertex_price"] = vertex_price
        info["t_vertex"] = t_vertex

        cooldown_ok = (now - self._last_signal_ts) >= self.cfg.cooldown_s

        if a > self.cfg.curvature_min:
            # Upward parabola → minimum → potential BUY
            # Confirm: vertex is in the past and price has bounced up
            if t_vertex < n - 1:  # vertex already passed
                bounce = (current_price - vertex_price) / vertex_price
                info["bounce"] = bounce
                if bounce >= self.cfg.bounce_pct and cooldown_ok:
                    self._last_signal_ts = now
                    self._last_signal = Signal.BUY
                    return Signal.BUY, {**info, "reason": "parabola min confirmed"}

        elif a < -self.cfg.curvature_min:
            # Downward parabola → maximum → potential SELL
            if t_vertex < n - 1:
                drop = (vertex_price - current_price) / vertex_price
                info["drop"] = drop
                if drop >= self.cfg.bounce_pct and cooldown_ok:
                    self._last_signal_ts = now
                    self._last_signal = Signal.SELL
                    return Signal.SELL, {**info, "reason": "parabola max confirmed"}

        return Signal.HOLD, {**info, "reason": "no signal"}
