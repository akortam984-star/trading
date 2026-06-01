"""
Parabola vertex strategy — v2.

Improvements over v1:
  1. Savitzky-Golay smoothing before fit (kills tick noise, preserves shape)
  2. Dual-window trend filter: short window for signal, long window for trend
     direction — only buy dips in uptrend/neutral, only sell peaks in downtrend/neutral
  3. Volume confirmation: entry only when current volume spike ≥ threshold vs rolling avg
  4. Confidence score (R²) returned so caller can size positions proportionally
  5. Price-distance cooldown: must move ≥ min_price_move_pct from last trade price
     in addition to time-based cooldown
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.signal import savgol_filter


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class StrategyConfig:
    # Parabola fit
    window: int = 30            # short window — ticks for entry signal
    long_window: int = 90       # long window — ticks for trend direction
    min_window: int = 20        # min ticks before we trust any fit
    min_r2: float = 0.72        # min R² on smoothed prices for entry signal
    curvature_min: float = 1e-8

    # Savitzky-Golay smoothing
    sg_window: int = 9          # must be odd; reduced to fit short windows
    sg_poly: int = 3

    # Entry confirmation
    bounce_pct: float = 0.0004  # price must bounce ≥0.04% from vertex
    max_move_pct: float = 0.025 # reject if range > 2.5% (news spike)

    # Cooldowns
    cooldown_s: float = 5.0
    min_price_move_pct: float = 0.001   # must be ≥0.1% from last trade price

    # Volume confirmation
    use_volume: bool = True
    volume_window: int = 60     # ticks to compute rolling avg volume
    volume_spike_ratio: float = 1.3  # current vol must be ≥ 1.3× avg

    # Vertex freshness — how recently the vertex must have occurred
    vertex_freshness: int = 6       # vertex must be within last N ticks of window

    # Risk exits (used by main loop, stored here for cohesion)
    stop_loss_pct: float = 0.003       # -0.3% from entry → hard stop
    take_profit_pct: float = 0.005     # +0.5% from entry → hard target
    trailing_stop_pct: float = 0.003   # drop X% from peak → exit (lets winners run)
    max_hold_s: float = 90.0           # time cap — only fires when entry trend is bearish


class ParabolaStrategy:
    def __init__(self, config: StrategyConfig | None = None):
        self.cfg = config or StrategyConfig()
        self._last_signal_ts: float = 0.0
        self._last_trade_price: float | None = None

    # ── Internal helpers ────────────────────────────────────────────────────

    def _smooth(self, prices: list[float]) -> np.ndarray:
        arr = np.array(prices, dtype=float)
        wl = self.cfg.sg_window
        # sg window must be odd and ≤ len(arr)
        wl = min(wl, len(arr))
        if wl % 2 == 0:
            wl -= 1
        if wl < self.cfg.sg_poly + 2:
            return arr
        return savgol_filter(arr, window_length=wl, polyorder=self.cfg.sg_poly)

    def _fit_quadratic(self, prices: np.ndarray) -> tuple[float, float, float, float]:
        """Returns (a, b, c, r2) for y = a*t² + b*t + c."""
        n = len(prices)
        t = np.arange(n, dtype=float)
        coeffs = np.polyfit(t, prices, 2)
        a, b, c = coeffs
        fitted = np.polyval(coeffs, t)
        ss_res = np.sum((prices - fitted) ** 2)
        ss_tot = np.sum((prices - prices.mean()) ** 2)
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        return float(a), float(b), float(c), r2

    def _trend_slope(self, snapshot: list[dict]) -> float:
        """Linear slope of smoothed prices over the long window. Positive = uptrend."""
        n = min(self.cfg.long_window, len(snapshot))
        if n < 10:
            return 0.0
        raw = [p["price"] for p in snapshot[-n:]]
        smoothed = self._smooth(raw)
        mean_price = float(np.mean(smoothed)) or 1.0
        t = np.arange(len(smoothed), dtype=float)
        slope = float(np.polyfit(t, smoothed, 1)[0])
        # Normalize to %/tick so threshold is price-level independent
        return slope / mean_price

    def _volume_ok(self, snapshot: list[dict]) -> bool:
        if not self.cfg.use_volume:
            return True
        n = self.cfg.volume_window
        if len(snapshot) < n + 1:
            return True  # not enough history — don't block
        vols = [p.get("volume", 0.0) for p in snapshot]
        recent = vols[-1]
        avg = float(np.mean(vols[-(n + 1):-1])) if n > 0 else 0.0
        if avg < 1e-12:
            return True
        return (recent / avg) >= self.cfg.volume_spike_ratio

    # ── Public API ──────────────────────────────────────────────────────────

    def notify_trade(self, price: float):
        """Call after every executed trade so cooldown resets correctly."""
        self._last_signal_ts = 0.0   # signal ts reset happens in evaluate
        self._last_trade_price = price

    def evaluate(self, snapshot: list[dict], now: float) -> tuple[Signal, dict]:
        """
        snapshot: list of {"price": float, "volume": float, "ts": float}, newest-last
        Returns (Signal, info_dict).
        info_dict always contains "confidence" (0–1) for position sizing.
        """
        info: dict = {"confidence": 0.0}

        if len(snapshot) < self.cfg.min_window:
            return Signal.HOLD, {**info, "reason": "not enough data"}

        # ── Trend filter (long window) ───────────────────────────────────
        trend_slope = self._trend_slope(snapshot)
        info["trend_slope"] = trend_slope

        # ── Short window — entry signal ─────────────────────────────────
        window = snapshot[-self.cfg.window:]
        raw_prices = [p["price"] for p in window]
        current_price = raw_prices[-1]

        price_range = (max(raw_prices) - min(raw_prices)) / min(raw_prices)
        if price_range > self.cfg.max_move_pct:
            return Signal.HOLD, {**info, "reason": f"spike: {price_range:.3%}"}

        smoothed = self._smooth(raw_prices)
        a, b, c, r2 = self._fit_quadratic(smoothed)
        info.update({"a": a, "b": b, "c": c, "r2": r2})

        if r2 < self.cfg.min_r2:
            return Signal.HOLD, {**info, "reason": f"poor fit r²={r2:.3f}"}
        if abs(a) < self.cfg.curvature_min:
            return Signal.HOLD, {**info, "reason": "flat"}

        n = len(window)
        t_vertex = -b / (2 * a)
        vertex_price = float(a * t_vertex**2 + b * t_vertex + c)
        info.update({"vertex_price": vertex_price, "t_vertex": t_vertex})

        # ── Cooldowns ───────────────────────────────────────────────────
        time_ok = (now - self._last_signal_ts) >= self.cfg.cooldown_s
        price_ok = True
        if self._last_trade_price is not None:
            move = abs(current_price - self._last_trade_price) / self._last_trade_price
            price_ok = move >= self.cfg.min_price_move_pct
            info["price_move"] = move

        if not (time_ok and price_ok):
            return Signal.HOLD, {**info, "reason": "cooldown"}

        # ── Volume ──────────────────────────────────────────────────────
        vol_ok = self._volume_ok(snapshot)
        info["volume_ok"] = vol_ok
        if not vol_ok:
            return Signal.HOLD, {**info, "reason": "low volume"}

        # Confidence = R² (used by caller for position sizing)
        confidence = max(0.0, min(1.0, r2))
        info["confidence"] = confidence

        # ── Signal logic ────────────────────────────────────────────────
        if a > self.cfg.curvature_min:
            # Upward parabola → dip vertex → BUY
            if trend_slope < -0.10:
                return Signal.HOLD, {**info, "reason": "downtrend — skip dip buy"}
            # Vertex must have occurred recently — not a stale bottom from long ago
            ticks_since_vertex = (n - 1) - t_vertex
            info["ticks_since_vertex"] = ticks_since_vertex
            if 0 < ticks_since_vertex <= self.cfg.vertex_freshness:
                bounce = (current_price - vertex_price) / (vertex_price + 1e-12)
                info["bounce"] = bounce
                if bounce >= self.cfg.bounce_pct:
                    self._last_signal_ts = now
                    return Signal.BUY, {**info, "reason": "parabola dip confirmed"}
            elif ticks_since_vertex > self.cfg.vertex_freshness:
                return Signal.HOLD, {**info, "reason": f"stale vertex ({ticks_since_vertex:.1f} ticks ago)"}

        elif a < -self.cfg.curvature_min:
            # Downward parabola → peak vertex → SELL
            if trend_slope > 0.10:
                return Signal.HOLD, {**info, "reason": "uptrend — skip peak sell"}
            ticks_since_vertex = (n - 1) - t_vertex
            info["ticks_since_vertex"] = ticks_since_vertex
            if 0 < ticks_since_vertex <= self.cfg.vertex_freshness:
                drop = (vertex_price - current_price) / (vertex_price + 1e-12)
                info["drop"] = drop
                if drop >= self.cfg.bounce_pct:
                    self._last_signal_ts = now
                    return Signal.SELL, {**info, "reason": "parabola peak confirmed"}

        return Signal.HOLD, {**info, "reason": "no signal"}
