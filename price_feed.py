"""
Real-time price feed with automatic source fallback:
  1. Kraken WebSocket  (wss://ws.kraken.com)       — lowest latency
  2. Coinbase WebSocket (wss://advanced-trade-api-ws.coinbase.com)
  3. CoinGecko REST polling every 2s               — works almost everywhere

Source is selected automatically; first one that connects wins.
"""

import json
import ssl
import threading
import time
from collections import deque
from datetime import datetime

import urllib3
import requests
import websocket

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_SSL = {"cert_reqs": __import__("ssl").CERT_NONE}


# ── Kraken WebSocket ────────────────────────────────────────────────────────

class _KrakenFeed:
    NAME = "Kraken"
    URL  = "wss://ws.kraken.com"

    def __init__(self, cb_symbol: str, on_tick, on_connect, on_fail):
        # cb_symbol e.g. "ETH/USD"
        self._sym      = cb_symbol
        self._on_tick  = on_tick
        self._on_conn  = on_connect
        self._on_fail  = on_fail
        self._ws       = None

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
        except Exception:
            return
        # Trade messages are a list: [channelID, [[price, vol, time, ...]], "trade", "ETH/USD"]
        if not isinstance(data, list) or len(data) < 4:
            return
        if data[-2] != "trade":
            return
        for tick in data[1]:
            try:
                price  = float(tick[0])
                volume = float(tick[1])
                ts     = float(tick[2])
                self._on_tick(price, volume, ts)
            except (IndexError, ValueError):
                pass

    def _on_open(self, ws):
        ws.send(json.dumps({
            "event": "subscribe",
            "pair":  [self._sym],
            "subscription": {"name": "trade"},
        }))
        self._on_conn(self.NAME)

    def _on_error(self, ws, err):
        self._on_fail(self.NAME, err)

    def _on_close(self, ws, *_):
        pass

    def run(self):
        self._ws = websocket.WebSocketApp(
            self.URL,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        # ping every 9s — Kraken heartbeats every ~10s, this keeps NAT alive
        self._ws.run_forever(ping_interval=9, ping_timeout=5,
                             sslopt=_SSL)

    def stop(self):
        if self._ws:
            self._ws.close()


# ── Coinbase Advanced Trade WebSocket ───────────────────────────────────────

class _CoinbaseFeed:
    NAME = "Coinbase"
    URL  = "wss://advanced-trade-api-ws.coinbase.com"

    def __init__(self, cb_symbol: str, on_tick, on_connect, on_fail):
        # cb_symbol e.g. "ETH-USD"
        self._sym      = cb_symbol
        self._on_tick  = on_tick
        self._on_conn  = on_connect
        self._on_fail  = on_fail
        self._ws       = None

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
        except Exception:
            return
        if data.get("channel") != "market_trades":
            return
        for event in data.get("events", []):
            for trade in event.get("trades", []):
                try:
                    price  = float(trade["price"])
                    volume = float(trade["size"])
                    ts_str = trade.get("time", "")
                    ts = (datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                          if ts_str else time.time())
                    self._on_tick(price, volume, ts)
                except (KeyError, ValueError):
                    pass

    def _on_open(self, ws):
        ws.send(json.dumps({
            "type": "subscribe",
            "product_ids": [self._sym],
            "channel": "market_trades",
        }))
        self._on_conn(self.NAME)

    def _on_error(self, ws, err):
        self._on_fail(self.NAME, err)

    def _on_close(self, ws, *_):
        pass

    def run(self):
        self._ws = websocket.WebSocketApp(
            self.URL,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self._ws.run_forever(ping_interval=20, ping_timeout=10,
                             sslopt=_SSL)

    def stop(self):
        if self._ws:
            self._ws.close()


# ── CoinGecko REST polling (universal fallback) ─────────────────────────────

class _CoinGeckoFeed:
    NAME     = "CoinGecko"
    BASE_URL = "https://api.coingecko.com/api/v3/simple/price"
    INTERVAL = 1.5   # seconds between polls (free tier: ~30 req/min)

    # Map base symbol → CoinGecko coin id
    COIN_IDS = {"eth": "ethereum", "btc": "bitcoin", "sol": "solana"}

    def __init__(self, base_symbol: str, on_tick, on_connect, on_fail):
        self._coin   = self.COIN_IDS.get(base_symbol.lower(), base_symbol.lower())
        self._on_tick  = on_tick
        self._on_conn  = on_connect
        self._on_fail  = on_fail
        self._running  = False

    def run(self):
        session = requests.Session()
        # Test connection first
        try:
            r = session.get(self.BASE_URL,
                            params={"ids": self._coin, "vs_currencies": "usd"},
                            timeout=5, verify=False)
            r.raise_for_status()
            data = r.json()
            if self._coin not in data:
                self._on_fail(self.NAME, f"coin '{self._coin}' not found in response")
                return
        except Exception as e:
            self._on_fail(self.NAME, e)
            return

        self._on_conn(self.NAME)
        self._running = True
        while self._running:
            try:
                r = session.get(self.BASE_URL,
                                params={"ids": self._coin, "vs_currencies": "usd"},
                                timeout=5, verify=False)
                r.raise_for_status()
                price = float(r.json()[self._coin]["usd"])
                self._on_tick(price, 0.0, time.time())
            except Exception:
                pass
            time.sleep(self.INTERVAL)

    def stop(self):
        self._running = False


# ── PriceFeed (public API) ───────────────────────────────────────────────────

class PriceFeed:
    def __init__(self, symbol="ethusdt", max_history=600):
        raw = symbol.lower().replace("usdt", "").replace("usd", "")
        self.base_symbol = raw            # e.g. "eth"
        self.symbol      = raw + "usdt"   # kept for compatibility
        self.max_history = max_history
        self.prices: deque = deque(maxlen=max_history)
        self._lock       = threading.Lock()
        self.last_price: float | None = None
        self.on_price    = None
        self._source     = None   # name of active source
        self._active     = None   # active feed object
        self._running    = False

    # ── Callbacks from sub-feeds ────────────────────────────────────────────

    def _on_tick(self, price: float, volume: float, ts: float):
        with self._lock:
            self.last_price = price
            self.prices.append({"price": price, "volume": volume, "ts": ts})
        if self.on_price:
            self.on_price(price, ts)

    def _on_connect(self, name: str):
        self._source = name
        print(f"[PriceFeed] Connected via {name} — streaming {self.base_symbol.upper()}/USD")

    def _on_fail(self, name: str, err):
        # Only log first failure per source; reconnect handled by main loop
        print(f"[PriceFeed] {name} unavailable: {err}")

    # ── Source selection loop ───────────────────────────────────────────────

    def _run_with_fallback(self):
        kraken_sym   = f"{self.base_symbol.upper()}/USD"
        coinbase_sym = f"{self.base_symbol.upper()}-USD"

        sources = [
            ("Kraken",    lambda: _KrakenFeed(kraken_sym,
                                               self._on_tick, self._on_connect, self._on_fail)),
            ("Coinbase",  lambda: _CoinbaseFeed(coinbase_sym,
                                                self._on_tick, self._on_connect, self._on_fail)),
            ("CoinGecko", lambda: _CoinGeckoFeed(self.base_symbol,
                                                  self._on_tick, self._on_connect, self._on_fail)),
        ]
        # Track consecutive failures per source to decide retry vs fallback
        failures = {s[0]: 0 for s in sources}
        KRAKEN_IDX = 0

        idx = 0
        while self._running:
            name, factory = sources[idx % len(sources)]
            feed = factory()
            self._active = feed
            ticks_before = len(self.prices)

            t = threading.Thread(target=feed.run, daemon=True)
            t.start()

            # WebSocket sources can take 20s before first trade tick
            deadline = time.time() + 20
            while time.time() < deadline and self._running:
                with self._lock:
                    got_tick = len(self.prices) > ticks_before
                if got_tick:
                    break
                time.sleep(0.2)

            if not got_tick:
                feed.stop()
                t.join(timeout=2)
                failures[name] = failures.get(name, 0) + 1
                idx += 1   # try next source
                continue

            # Source delivered ticks — reset its failure count
            failures[name] = 0

            # Wait for source to die
            t.join()

            if self._running:
                # Always retry Kraken first after any fallback source dies
                # (gives Kraken a chance to reconnect after a drop)
                if idx % len(sources) != KRAKEN_IDX:
                    print(f"[PriceFeed] {name} disconnected, retrying Kraken...")
                    idx = KRAKEN_IDX
                else:
                    print(f"[PriceFeed] Kraken dropped, trying fallback...")
                    idx += 1

    def start(self):
        self._running = True
        threading.Thread(target=self._run_with_fallback, daemon=True).start()

    def stop(self):
        self._running = False
        if self._active:
            self._active.stop()

    def get_snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.prices)
