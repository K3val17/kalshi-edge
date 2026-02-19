"""
Ultra-low-latency Kalshi API client.

Optimizations:
- Persistent aiohttp session with connection pooling
- Pre-authenticated with token refresh in background
- orjson for fast serialization
- WebSocket for real-time market data
- Order payload pre-computation
- Latency measurement on every call
"""

import asyncio
import time
import logging
from typing import Optional
from dataclasses import dataclass, field

import aiohttp
import orjson

logger = logging.getLogger("kalshi.client")

KALSHI_PROD = "https://trading-api.kalshi.com/trade-api/v2"
KALSHI_DEMO = "https://demo-api.kalshi.co/trade-api/v2"
KALSHI_WS_PROD = "wss://trading-api.kalshi.com/trade-api/ws/v2"
KALSHI_WS_DEMO = "wss://demo-api.kalshi.co/trade-api/ws/v2"


@dataclass
class LatencyStats:
    """Track round-trip latencies."""
    samples: list = field(default_factory=list)
    
    def record(self, ms: float):
        self.samples.append(ms)
        if len(self.samples) > 1000:
            self.samples = self.samples[-500:]
    
    @property
    def avg(self) -> float:
        return sum(self.samples) / len(self.samples) if self.samples else 0
    
    @property
    def p50(self) -> float:
        if not self.samples: return 0
        s = sorted(self.samples)
        return s[len(s) // 2]
    
    @property
    def p99(self) -> float:
        if not self.samples: return 0
        s = sorted(self.samples)
        return s[int(len(s) * 0.99)]
    
    @property
    def min(self) -> float:
        return min(self.samples) if self.samples else 0


class KalshiClient:
    """
    Low-latency async Kalshi API client.
    
    Usage:
        client = KalshiClient(email, password, demo=True)
        await client.connect()
        markets = await client.get_markets(status="open", limit=100)
        order = await client.place_order("TICKER", "yes", "buy", count=10)
        await client.close()
    """

    def __init__(self, email: str, password: str, demo: bool = True):
        self.email = email
        self.password = password
        self.demo = demo
        self.base_url = KALSHI_DEMO if demo else KALSHI_PROD
        self.ws_url = KALSHI_WS_DEMO if demo else KALSHI_WS_PROD
        
        self.token: Optional[str] = None
        self.member_id: Optional[str] = None
        self.token_expiry: float = 0
        
        self._session: Optional[aiohttp.ClientSession] = None
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._ws_callbacks: dict = {}
        self._ws_task: Optional[asyncio.Task] = None
        
        self.latency = LatencyStats()
        self.order_latency = LatencyStats()
    
    # ─── Connection Management ────────────────────────────────────────
    
    async def connect(self):
        """Initialize session with optimized connection pool."""
        connector = aiohttp.TCPConnector(
            limit=20,              # max concurrent connections
            ttl_dns_cache=300,     # cache DNS for 5 min
            keepalive_timeout=30,  # keep connections warm
            enable_cleanup_closed=True,
        )
        
        timeout = aiohttp.ClientTimeout(
            total=10,
            connect=3,
            sock_read=5,
        )
        
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            json_serialize=lambda x: orjson.dumps(x).decode(),
        )
        
        await self._authenticate()
        logger.info(f"Connected to Kalshi ({'demo' if self.demo else 'LIVE'}) as {self.member_id}")
    
    async def close(self):
        """Clean shutdown."""
        if self._ws_task:
            self._ws_task.cancel()
        if self._ws:
            await self._ws.close()
        if self._session:
            await self._session.close()
    
    # ─── Authentication ───────────────────────────────────────────────
    
    async def _authenticate(self):
        """Login and cache token."""
        t0 = time.perf_counter()
        
        async with self._session.post(
            f"{self.base_url}/login",
            json={"email": self.email, "password": self.password},
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"Auth failed ({resp.status}): {text}")
            
            data = orjson.loads(await resp.read())
        
        self.token = data["token"]
        self.member_id = data["member_id"]
        self.token_expiry = time.time() + 23 * 3600  # refresh before 24h
        
        ms = (time.perf_counter() - t0) * 1000
        logger.info(f"Authenticated in {ms:.1f}ms")
    
    async def _ensure_auth(self):
        if time.time() > self.token_expiry:
            await self._authenticate()
    
    @property
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
    
    # ─── Low-Level Request ────────────────────────────────────────────
    
    async def _request(self, method: str, path: str, **kwargs) -> dict:
        """Execute API request with latency tracking."""
        await self._ensure_auth()
        url = f"{self.base_url}{path}"
        
        t0 = time.perf_counter()
        
        async with self._session.request(
            method, url, headers=self._headers, **kwargs
        ) as resp:
            body = await resp.read()
            ms = (time.perf_counter() - t0) * 1000
            self.latency.record(ms)
            
            if resp.status == 401:
                await self._authenticate()
                return await self._request(method, path, **kwargs)
            
            data = orjson.loads(body) if body else {}
            
            if resp.status >= 400:
                raise RuntimeError(f"API error {resp.status}: {data}")
            
            return data
    
    async def get(self, path: str, params: dict = None) -> dict:
        return await self._request("GET", path, params=params)
    
    async def post(self, path: str, body: dict = None) -> dict:
        return await self._request("POST", path, json=body)
    
    async def delete(self, path: str, body: dict = None) -> dict:
        return await self._request("DELETE", path, json=body)
    
    # ─── Market Data ──────────────────────────────────────────────────
    
    async def get_markets(self, **params) -> list:
        """Get markets with optional filters (status, limit, cursor, event_ticker, etc)."""
        data = await self.get("/markets", params=params)
        return data.get("markets", [])
    
    async def get_market(self, ticker: str) -> dict:
        return await self.get(f"/markets/{ticker}")
    
    async def get_orderbook(self, ticker: str, depth: int = 10) -> dict:
        data = await self.get(f"/markets/{ticker}/orderbook", params={"depth": depth})
        return data.get("orderbook", data)
    
    async def get_trades(self, ticker: str, limit: int = 100, **params) -> list:
        params["limit"] = limit
        data = await self.get(f"/markets/{ticker}/trades", params=params)
        return data.get("trades", [])
    
    async def get_events(self, **params) -> list:
        data = await self.get("/events", params=params)
        return data.get("events", [])
    
    async def get_event(self, event_ticker: str) -> dict:
        return await self.get(f"/events/{event_ticker}")
    
    # ─── Portfolio ────────────────────────────────────────────────────
    
    async def get_balance(self) -> dict:
        return await self.get("/portfolio/balance")
    
    async def get_positions(self, **params) -> list:
        data = await self.get("/portfolio/positions", params=params)
        return data.get("market_positions", [])
    
    async def get_orders(self, **params) -> list:
        data = await self.get("/portfolio/orders", params=params)
        return data.get("orders", [])
    
    async def get_fills(self, **params) -> list:
        data = await self.get("/portfolio/fills", params=params)
        return data.get("fills", [])
    
    # ─── ORDER EXECUTION (latency-critical) ───────────────────────────
    
    async def place_order(
        self,
        ticker: str,
        side: str,          # "yes" or "no"
        action: str,         # "buy" or "sell"
        count: int,
        order_type: str = "market",  # "market" or "limit"
        price: int = None,   # cents (1-99) for limit orders
        expiration_ts: int = None,
    ) -> dict:
        """
        Place an order with minimal latency.
        
        Returns the order confirmation including order_id, status, fill info.
        Tracks execution latency separately.
        """
        import uuid
        
        payload = {
            "ticker": ticker,
            "client_order_id": str(uuid.uuid4()),
            "type": order_type,
            "action": action,
            "side": side,
            "count": count,
        }
        
        if order_type == "limit" and price is not None:
            if side == "yes":
                payload["yes_price"] = price
            else:
                payload["no_price"] = price
        
        if expiration_ts:
            payload["expiration_ts"] = expiration_ts
        
        t0 = time.perf_counter()
        result = await self.post("/portfolio/orders", body=payload)
        ms = (time.perf_counter() - t0) * 1000
        self.order_latency.record(ms)
        
        order = result.get("order", result)
        logger.info(
            f"ORDER {action.upper()} {count}x {side.upper()} {ticker} "
            f"@ {'MKT' if order_type == 'market' else f'{price}¢'} "
            f"→ {order.get('status', '?')} in {ms:.1f}ms"
        )
        
        return result
    
    async def cancel_order(self, order_id: str) -> dict:
        return await self.delete(f"/portfolio/orders/{order_id}")
    
    async def cancel_all(self, ticker: str = None) -> dict:
        body = {}
        if ticker:
            body["ticker"] = ticker
        return await self.delete("/portfolio/orders", body=body)
    
    # ─── Pre-computed Quick Orders ────────────────────────────────────
    
    def build_order_payload(
        self, ticker: str, side: str, action: str, 
        count: int, price: int = None
    ) -> dict:
        """
        Pre-build order payload so execution only needs to POST.
        Call this ahead of time, then fire with fire_prebuilt().
        """
        import uuid
        payload = {
            "ticker": ticker,
            "client_order_id": str(uuid.uuid4()),
            "type": "limit" if price else "market",
            "action": action,
            "side": side,
            "count": count,
        }
        if price:
            payload["yes_price" if side == "yes" else "no_price"] = price
        return payload
    
    async def fire_prebuilt(self, payload: dict) -> dict:
        """Fire a pre-built order payload with minimal overhead."""
        # Regenerate client_order_id to avoid dupes
        import uuid
        payload["client_order_id"] = str(uuid.uuid4())
        
        t0 = time.perf_counter()
        result = await self.post("/portfolio/orders", body=payload)
        ms = (time.perf_counter() - t0) * 1000
        self.order_latency.record(ms)
        logger.info(f"FIRE prebuilt → {ms:.1f}ms")
        return result
    
    # ─── WebSocket (Real-Time Feed) ───────────────────────────────────
    
    async def subscribe_orderbook(self, tickers: list, callback):
        """
        Subscribe to real-time orderbook updates via WebSocket.
        callback(ticker, orderbook_data) is called on each update.
        """
        await self._ensure_auth()
        
        self._ws = await self._session.ws_connect(
            self.ws_url,
            headers={"Authorization": f"Bearer {self.token}"},
            heartbeat=15,
        )
        
        # Subscribe to orderbook channels
        sub_msg = {
            "id": 1,
            "cmd": "subscribe",
            "params": {
                "channels": ["orderbook_delta"],
                "market_tickers": tickers,
            }
        }
        await self._ws.send_json(sub_msg)
        
        async def _listen():
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = orjson.loads(msg.data)
                    if data.get("type") == "orderbook_delta":
                        ticker = data.get("msg", {}).get("market_ticker")
                        if ticker:
                            await callback(ticker, data["msg"])
                elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
        
        self._ws_task = asyncio.create_task(_listen())
    
    async def subscribe_trades(self, tickers: list, callback):
        """Subscribe to real-time trade feed."""
        await self._ensure_auth()
        
        if not self._ws:
            self._ws = await self._session.ws_connect(
                self.ws_url,
                headers={"Authorization": f"Bearer {self.token}"},
                heartbeat=15,
            )
        
        sub_msg = {
            "id": 2,
            "cmd": "subscribe",
            "params": {
                "channels": ["trade"],
                "market_tickers": tickers,
            }
        }
        await self._ws.send_json(sub_msg)
