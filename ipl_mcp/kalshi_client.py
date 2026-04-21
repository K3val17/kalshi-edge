"""
Kalshi API client for IPL MCP server.

Handles:
  - Email/password login + token refresh
  - Market search (IPL-specific)
  - Order placement (market + limit)
  - Position monitoring
  - Stop-loss / cashout order management
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import aiohttp
import orjson

logger = logging.getLogger("ipl.kalshi")

KALSHI_PROD = "https://trading-api.kalshi.com/trade-api/v2"
KALSHI_DEMO = "https://demo-api.kalshi.co/trade-api/v2"


@dataclass
class Position:
    ticker: str
    side: str                 # "yes" | "no"
    quantity: int
    entry_price: int          # cents
    current_price: int = 0
    stop_loss: int = 0
    cashout_target: int = 0
    market_title: str = ""
    opened_at: float = field(default_factory=time.time)

    @property
    def unrealised_pnl_cents(self) -> float:
        delta = self.current_price - self.entry_price if self.side == "yes" else self.entry_price - self.current_price
        return delta * self.quantity

    @property
    def unrealised_pnl_dollars(self) -> float:
        return self.unrealised_pnl_cents / 100


@dataclass
class OrderResult:
    success: bool
    order_id: str = ""
    ticker: str = ""
    side: str = ""
    price: int = 0
    count: int = 0
    error: str = ""
    latency_ms: float = 0.0


class KalshiIPLClient:
    """
    Lightweight Kalshi client focused on IPL use-case.

    Auth methods (in priority order):
      1. API key  (KALSHI_API_KEY)  — works for Google/Apple login users
      2. Email + password           — works for email signup users

    Get your API key:
      Demo:  https://demo.kalshi.com/account/api  (under Settings > API)
      Live:  https://trading.kalshi.com/account/api
    """

    def __init__(self, email: str = "", password: str = "", demo: bool = True, api_key: str = ""):
        self.email = email
        self.password = password
        self.api_key = api_key   # preferred over email/password
        self.base_url = KALSHI_DEMO if demo else KALSHI_PROD
        self.demo = demo
        self._session: Optional[aiohttp.ClientSession] = None
        self._token: str = ""
        self._token_expiry: float = 0.0
        self._positions: dict[str, Position] = {}
        self._stop_loss_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        connector = aiohttp.TCPConnector(limit=20, keepalive_timeout=30)
        self._session = aiohttp.ClientSession(
            connector=connector,
            headers={"Content-Type": "application/json"},
        )
        if self.api_key:
            # API key auth — no login call needed, key is the token
            self._token = self.api_key
            self._token_expiry = time.time() + 365 * 24 * 3600  # treat as never expiring
            logger.info(f"Kalshi API key auth (demo={self.demo})")
            # Verify the key works
            try:
                bal = await self.get_balance()
                if "balance" in bal or "portfolio_value" in bal:
                    logger.info("API key verified OK")
                    return True
                else:
                    logger.error(f"API key verification failed: {bal}")
                    return False
            except Exception as e:
                logger.error(f"API key verification error: {e}")
                return False
        elif self.email and self.password:
            return await self._login()
        else:
            logger.error("No credentials — set KALSHI_API_KEY or KALSHI_EMAIL+KALSHI_PASSWORD")
            return False

    async def close(self):
        if self._stop_loss_task:
            self._stop_loss_task.cancel()
        if self._session:
            await self._session.close()

    async def _login(self) -> bool:
        try:
            t0 = time.perf_counter()
            async with self._session.post(
                f"{self.base_url}/login",
                data=orjson.dumps({"email": self.email, "password": self.password}),
            ) as resp:
                latency = (time.perf_counter() - t0) * 1000
                if resp.status != 200:
                    body = await resp.text()
                    logger.error(f"Login failed {resp.status}: {body[:300]}")
                    return False
                data = orjson.loads(await resp.read())
                self._token = data.get("token", "")
                self._token_expiry = time.time() + 3600 * 23
                logger.info(f"Kalshi login OK ({latency:.0f}ms, demo={self.demo})")
                return bool(self._token)
        except Exception as e:
            logger.error(f"Login exception: {e}")
            return False

    async def _ensure_auth(self):
        # API key never expires; password tokens refresh 5min before expiry
        if not self.api_key and time.time() > self._token_expiry - 300:
            await self._login()

    def _auth_header(self) -> dict:
        return {"Authorization": f"Bearer {self._token}"}

    async def _get(self, path: str, params: dict = None) -> dict:
        await self._ensure_auth()
        async with self._session.get(
            f"{self.base_url}{path}",
            params=params,
            headers=self._auth_header(),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"GET {path} → {resp.status}: {body[:300]}")
            return orjson.loads(await resp.read())

    async def _post(self, path: str, body: dict) -> dict:
        await self._ensure_auth()
        async with self._session.post(
            f"{self.base_url}{path}",
            data=orjson.dumps(body),
            headers=self._auth_header(),
        ) as resp:
            data = orjson.loads(await resp.read())
            if resp.status not in (200, 201):
                raise RuntimeError(f"POST {path} → {resp.status}: {data}")
            return data

    async def _delete(self, path: str) -> dict:
        await self._ensure_auth()
        async with self._session.delete(
            f"{self.base_url}{path}",
            headers=self._auth_header(),
        ) as resp:
            if resp.status not in (200, 204):
                body = await resp.text()
                raise RuntimeError(f"DELETE {path} → {resp.status}: {body[:300]}")
            try:
                return orjson.loads(await resp.read())
            except Exception:
                return {}

    # ─── Market Discovery ────────────────────────────────────────────────

    async def find_ipl_markets(self, limit: int = 50) -> list[dict]:
        """Search Kalshi for live IPL / cricket markets."""
        results = []
        for query in ["IPL", "cricket", "Indian Premier"]:
            try:
                data = await self._get("/markets", {"status": "open", "limit": limit, "search": query})
                markets = data.get("markets", [])
                for m in markets:
                    ticker = m.get("ticker", "")
                    # Avoid dupes
                    if not any(r["ticker"] == ticker for r in results):
                        results.append(m)
            except Exception as e:
                logger.debug(f"Market search '{query}' error: {e}")
        return results

    async def get_market(self, ticker: str) -> dict:
        data = await self._get(f"/markets/{ticker}")
        return data.get("market", data)

    async def get_orderbook(self, ticker: str, depth: int = 5) -> dict:
        return await self._get(f"/markets/{ticker}/orderbook", {"depth": depth})

    async def get_balance(self) -> dict:
        return await self._get("/portfolio/balance")

    async def get_positions(self) -> list[dict]:
        data = await self._get("/portfolio/positions", {"limit": 100})
        return data.get("market_positions", [])

    async def get_orders(self, ticker: str = None, status: str = "resting") -> list[dict]:
        params = {"limit": 100, "status": status}
        if ticker:
            params["ticker"] = ticker
        data = await self._get("/portfolio/orders", params)
        return data.get("orders", [])

    # ─── Order Execution ─────────────────────────────────────────────────

    async def place_market_order(
        self,
        ticker: str,
        side: str,          # "yes" | "no"
        action: str,        # "buy" | "sell"
        count: int,
    ) -> OrderResult:
        t0 = time.perf_counter()
        try:
            body = {
                "action": action,
                "type": "market",
                "side": side,
                "ticker": ticker,
                "count": count,
            }
            data = await self._post("/portfolio/orders", body)
            order = data.get("order", data)
            latency = (time.perf_counter() - t0) * 1000
            fill_price = order.get("yes_price") or order.get("no_price") or 0
            return OrderResult(
                success=True,
                order_id=order.get("order_id", ""),
                ticker=ticker,
                side=side,
                price=fill_price,
                count=count,
                latency_ms=latency,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            logger.error(f"Market order failed {ticker} {side} {action} x{count}: {e}")
            return OrderResult(success=False, ticker=ticker, error=str(e), latency_ms=latency)

    async def place_limit_order(
        self,
        ticker: str,
        side: str,
        action: str,
        price: int,         # cents (1-99)
        count: int,
    ) -> OrderResult:
        t0 = time.perf_counter()
        try:
            price_field = "yes_price" if side == "yes" else "no_price"
            body = {
                "action": action,
                "type": "limit",
                "side": side,
                "ticker": ticker,
                "count": count,
                price_field: price,
            }
            data = await self._post("/portfolio/orders", body)
            order = data.get("order", data)
            latency = (time.perf_counter() - t0) * 1000
            return OrderResult(
                success=True,
                order_id=order.get("order_id", ""),
                ticker=ticker,
                side=side,
                price=price,
                count=count,
                latency_ms=latency,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            return OrderResult(success=False, ticker=ticker, error=str(e), latency_ms=latency)

    async def cancel_order(self, order_id: str) -> bool:
        try:
            await self._delete(f"/portfolio/orders/{order_id}")
            return True
        except Exception as e:
            logger.error(f"Cancel order {order_id}: {e}")
            return False

    # ─── Position Tracking + Auto Stop-Loss ─────────────────────────────

    def register_position(self, pos: Position):
        """Track a position for stop-loss monitoring."""
        self._positions[pos.ticker] = pos
        logger.info(
            f"Registered position: {pos.ticker} {pos.side} x{pos.quantity} @ {pos.entry_price}¢ "
            f"| SL={pos.stop_loss}¢ | TP={pos.cashout_target}¢"
        )

    def deregister_position(self, ticker: str):
        self._positions.pop(ticker, None)

    async def start_stop_loss_monitor(self, check_interval: float = 8.0):
        """Background task: poll prices, trigger stop-loss / cashout."""
        async def _loop():
            while True:
                await asyncio.sleep(check_interval)
                for ticker, pos in list(self._positions.items()):
                    try:
                        market = await self.get_market(ticker)
                        current = market.get("yes_ask") or market.get("last_price") or pos.entry_price
                        if pos.side == "no":
                            current = 100 - current
                        pos.current_price = current

                        should_exit, reason = self._check_exit(pos)
                        if should_exit:
                            logger.warning(f"AUTO EXIT {ticker}: {reason}")
                            result = await self.place_market_order(ticker, pos.side, "sell", pos.quantity)
                            if result.success:
                                logger.info(f"Exited {ticker} @ {result.price}¢: {reason}")
                                self.deregister_position(ticker)
                            else:
                                logger.error(f"Exit failed for {ticker}: {result.error}")
                    except Exception as e:
                        logger.debug(f"Stop-loss check error for {ticker}: {e}")

        self._stop_loss_task = asyncio.create_task(_loop())
        logger.info("Stop-loss monitor started")

    def _check_exit(self, pos: Position) -> tuple[bool, str]:
        p = pos.current_price
        if pos.stop_loss > 0 and p <= pos.stop_loss:
            return True, f"Stop-loss hit @ {p}¢ (SL={pos.stop_loss}¢, loss={pos.entry_price - p}¢/contract)"
        if pos.cashout_target > 0 and p >= pos.cashout_target:
            return True, f"Cashout hit @ {p}¢ (TP={pos.cashout_target}¢, profit={p - pos.entry_price}¢/contract)"
        return False, ""

    def get_tracked_positions(self) -> list[Position]:
        return list(self._positions.values())
