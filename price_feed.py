"""
Real-time price feed via Coinbase Advanced Trade WebSocket (US-accessible).
Streams trade prices + volumes at sub-second resolution, no auth required.
"""

import json
import ssl
import threading
import time
from collections import deque
from datetime import datetime, timezone

import websocket

COINBASE_WS_URL = "wss://advanced-trade-api-ws.coinbase.com"


def _binance_to_coinbase_symbol(symbol: str) -> str:
    """Convert 'ethusdt' → 'ETH-USD', 'btcusdt' → 'BTC-USD', etc."""
    sym = symbol.upper()
    if sym.endswith("USDT"):
        return sym[:-4] + "-USD"
    if sym.endswith("USD"):
        return sym[:-3] + "-USD"
    return sym.replace("USD", "-USD")


class PriceFeed:
    def __init__(self, symbol="ethusdt", max_history=600):
        self.symbol = symbol.lower()
        self.cb_symbol = _binance_to_coinbase_symbol(symbol)
        self.max_history = max_history
        # Each entry: {"price": float, "volume": float, "ts": float}
        self.prices: deque = deque(maxlen=max_history)
        self._ws = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self.last_price: float | None = None
        self.on_price = None  # optional callback(price, ts)

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
        except Exception:
            return

        # Coinbase sends {"channel": "market_trades", "events": [...]}
        if data.get("channel") != "market_trades":
            return

        for event in data.get("events", []):
            for trade in event.get("trades", []):
                try:
                    price = float(trade["price"])
                    volume = float(trade["size"])
                    # ISO timestamp → epoch
                    ts_str = trade.get("time", "")
                    if ts_str:
                        ts = datetime.fromisoformat(
                            ts_str.replace("Z", "+00:00")
                        ).timestamp()
                    else:
                        ts = time.time()
                    with self._lock:
                        self.last_price = price
                        self.prices.append({"price": price, "volume": volume, "ts": ts})
                    if self.on_price:
                        self.on_price(price, ts)
                except (KeyError, ValueError):
                    continue

    def _on_error(self, ws, error):
        print(f"[PriceFeed] Error: {error}")

    def _on_close(self, ws, code, msg):
        print(f"[PriceFeed] Disconnected ({code})")
        if self._running:
            print("[PriceFeed] Reconnecting in 3s...")
            time.sleep(3)
            self._connect()

    def _on_open(self, ws):
        sub = {
            "type": "subscribe",
            "product_ids": [self.cb_symbol],
            "channel": "market_trades",
        }
        ws.send(json.dumps(sub))
        print(f"[PriceFeed] Connected — streaming {self.cb_symbol} trades (Coinbase)")

    def _connect(self):
        self._ws = websocket.WebSocketApp(
            COINBASE_WS_URL,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
            on_open=self._on_open,
        )
        self._ws.run_forever(
            ping_interval=20,
            ping_timeout=10,
            sslopt={"cert_reqs": ssl.CERT_NONE},
        )

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._connect, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close()

    def get_snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.prices)
