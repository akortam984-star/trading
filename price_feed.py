"""
Real-time price feed via Binance public WebSocket.
Streams trade prices + volumes for a given symbol at sub-second resolution.
"""

import json
import ssl
import threading
import time
from collections import deque

import websocket


class PriceFeed:
    def __init__(self, symbol="ethusdt", max_history=600):
        self.symbol = symbol.lower()
        self.max_history = max_history
        # Each entry: {"price": float, "volume": float, "ts": float}
        self.prices: deque = deque(maxlen=max_history)
        self._ws = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self.last_price: float | None = None
        self.on_price = None  # callback(price, ts)

    def _on_message(self, ws, message):
        data = json.loads(message)
        price = float(data["p"])
        volume = float(data["q"])          # trade quantity in base asset
        ts = float(data["T"]) / 1000.0    # ms → seconds
        with self._lock:
            self.last_price = price
            self.prices.append({"price": price, "volume": volume, "ts": ts})
        if self.on_price:
            self.on_price(price, ts)

    def _on_error(self, ws, error):
        print(f"[PriceFeed] WebSocket error: {error}")

    def _on_close(self, ws, code, msg):
        print(f"[PriceFeed] Connection closed ({code}): {msg}")
        if self._running:
            print("[PriceFeed] Reconnecting in 3s...")
            time.sleep(3)
            self._connect()

    def _on_open(self, ws):
        print(f"[PriceFeed] Connected — streaming {self.symbol.upper()} trades")

    def _connect(self):
        url = f"wss://stream.binance.com:9443/ws/{self.symbol}@trade"
        self._ws = websocket.WebSocketApp(
            url,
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
