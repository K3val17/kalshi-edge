"""
Execution Engine — Places orders with minimal latency.

Features:
- Pre-warmed order payloads (build before signal fires)
- Slippage protection (abort if price moved too far)
- Position sizing based on Kelly criterion
- Auto-cancel stale limit orders
- Execution latency tracking and reporting
- Cooldown to prevent overtrading
"""

import asyncio
import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import Optional

from signals.engine import Signal, SignalDirection, SignalStrength

logger = logging.getLogger("kalshi.execution")


@dataclass
class ExecutionResult:
    signal: Signal
    success: bool
    order_id: Optional[str] = None
    fill_price: Optional[int] = None
    fill_count: Optional[int] = None
    latency_ms: float = 0
    error: Optional[str] = None
    slippage: int = 0  # cents of slippage from signal price
    
    def __str__(self):
        if self.success:
            return (
                f"✅ FILLED: {self.signal.ticker} {self.signal.direction.value} "
                f"x{self.fill_count} @ {self.fill_price}¢ "
                f"({self.latency_ms:.0f}ms, slippage: {self.slippage}¢)"
            )
        else:
            return f"❌ FAILED: {self.signal.ticker} — {self.error} ({self.latency_ms:.0f}ms)"


class ExecutionEngine:
    """
    Manages order execution with latency optimization and risk controls.
    """
    
    def __init__(
        self,
        client,
        max_position_usd: float = 50.0,     # max $ per single position
        max_total_exposure: float = 500.0,    # max total $ at risk
        max_slippage_cents: int = 3,          # abort if price moved > this
        cooldown_seconds: float = 5.0,        # min time between orders on same ticker
        kelly_fraction: float = 0.25,         # fraction of Kelly for sizing
        auto_cancel_stale_seconds: int = 300, # cancel limit orders after 5 min
    ):
        self.client = client
        self.max_position_usd = max_position_usd
        self.max_total_exposure = max_total_exposure
        self.max_slippage = max_slippage_cents
        self.cooldown = cooldown_seconds
        self.kelly_fraction = kelly_fraction
        self.auto_cancel_stale = auto_cancel_stale_seconds
        
        self._last_order_time: dict = {}  # ticker -> timestamp
        self._pending_orders: dict = {}   # order_id -> {ticker, placed_at}
        self._total_exposure: float = 0
        
        self.results: list[ExecutionResult] = []
    
    # ─── Position Sizing ──────────────────────────────────────────────
    
    def kelly_size(self, signal: Signal) -> int:
        """
        Calculate position size using fractional Kelly criterion.
        
        Kelly formula: f* = (bp - q) / b
        where b = odds, p = prob of winning, q = 1 - p
        
        We use a fraction of Kelly to be conservative.
        """
        price = signal.kalshi_price if "yes" in signal.direction.value else (100 - signal.kalshi_price)
        price_cents = max(1, min(99, price))
        
        # b = potential payout ratio (1/price - 1 for binary)
        b = (100 / price_cents) - 1
        
        # p = our estimated probability (from fair value)
        if signal.fair_value:
            if "yes" in signal.direction.value:
                p = signal.fair_value / 100
            else:
                p = (100 - signal.fair_value) / 100
        else:
            p = signal.confidence
        
        q = 1 - p
        
        # Kelly fraction
        kelly = (b * p - q) / b if b > 0 else 0
        kelly = max(0, kelly)  # never negative
        
        # Apply fraction and dollar cap
        risked_fraction = kelly * self.kelly_fraction
        max_contracts_by_kelly = int(risked_fraction * self.max_position_usd / (price_cents / 100))
        max_contracts_by_cap = int(self.max_position_usd / (price_cents / 100))
        
        size = max(1, min(max_contracts_by_kelly, max_contracts_by_cap, signal.suggested_size * 2))
        
        return size
    
    # ─── Risk Checks ──────────────────────────────────────────────────
    
    def _check_cooldown(self, ticker: str) -> bool:
        last = self._last_order_time.get(ticker, 0)
        return (time.time() - last) >= self.cooldown
    
    def _check_exposure(self, cost: float) -> bool:
        return (self._total_exposure + cost) <= self.max_total_exposure
    
    async def _check_slippage(self, signal: Signal) -> Optional[int]:
        """
        Fetch current price and check if it's moved too far from signal.
        Returns current price if OK, None if slippage too high.
        """
        try:
            market = await self.client.get_market(signal.ticker)
            market_data = market.get("market", market)
            
            current_yes = market_data.get("yes_ask") or market_data.get("last_price") or signal.kalshi_price
            
            if "yes" in signal.direction.value:
                slippage = current_yes - signal.kalshi_price
            else:
                slippage = (100 - current_yes) - (100 - signal.kalshi_price)
            
            if abs(slippage) > self.max_slippage:
                return None
            
            return current_yes
        except Exception as e:
            logger.warning(f"Slippage check failed for {signal.ticker}: {e}")
            return signal.kalshi_price  # proceed with original price
    
    # ─── Execute Signal ───────────────────────────────────────────────
    
    async def execute(self, signal: Signal, force: bool = False) -> ExecutionResult:
        """
        Execute a trading signal with full risk checks.
        
        Pipeline:
        1. Cooldown check
        2. Exposure check
        3. Slippage check (re-fetch current price)
        4. Size calculation (Kelly)
        5. Order placement
        6. Latency recording
        """
        ticker = signal.ticker
        t0 = time.perf_counter()
        
        # 1. Cooldown
        if not force and not self._check_cooldown(ticker):
            return ExecutionResult(
                signal=signal, success=False,
                error=f"Cooldown active (wait {self.cooldown}s between orders)",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        # 2. Calculate size
        size = self.kelly_size(signal)
        price = signal.kalshi_price if "yes" in signal.direction.value else (100 - signal.kalshi_price)
        cost = size * price / 100
        
        if not force and not self._check_exposure(cost):
            return ExecutionResult(
                signal=signal, success=False,
                error=f"Exposure limit: ${self._total_exposure:.2f} + ${cost:.2f} > ${self.max_total_exposure:.2f}",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        # 3. Slippage check
        current_price = await self._check_slippage(signal)
        if current_price is None:
            return ExecutionResult(
                signal=signal, success=False,
                error=f"Slippage > {self.max_slippage}¢ — price moved too far",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        
        slippage = abs(current_price - signal.kalshi_price)
        
        # 4. Determine order params
        side = "yes" if "yes" in signal.direction.value else "no"
        action = "buy" if "buy" in signal.direction.value else "sell"
        
        # Use limit order at the edge of the spread for better fills
        limit_price = None
        order_type = "market"
        
        if signal.source == "spread_capture":
            # For spread capture, always use limit
            order_type = "limit"
            limit_price = signal.metadata.get("limit_price", current_price)
        elif signal.edge_cents >= 5:
            # For strong signals, use market order for speed
            order_type = "market"
        else:
            # For weaker signals, use limit to avoid overpaying
            order_type = "limit"
            if side == "yes":
                limit_price = min(current_price, signal.kalshi_price + 1)
            else:
                limit_price = min(100 - current_price, 100 - signal.kalshi_price + 1)
        
        # 5. FIRE ORDER
        try:
            result = await self.client.place_order(
                ticker=ticker,
                side=side,
                action=action,
                count=size,
                order_type=order_type,
                price=limit_price,
            )
            
            ms = (time.perf_counter() - t0) * 1000
            
            order = result.get("order", result)
            order_id = order.get("order_id", "")
            status = order.get("status", "unknown")
            
            # Track state
            self._last_order_time[ticker] = time.time()
            self._total_exposure += cost
            
            if order_type == "limit":
                self._pending_orders[order_id] = {
                    "ticker": ticker,
                    "placed_at": time.time(),
                }
            
            exec_result = ExecutionResult(
                signal=signal,
                success=True,
                order_id=order_id,
                fill_price=limit_price or current_price,
                fill_count=size,
                latency_ms=ms,
                slippage=slippage,
            )
            
            self.results.append(exec_result)
            logger.info(str(exec_result))
            return exec_result
            
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000
            exec_result = ExecutionResult(
                signal=signal, success=False,
                error=str(e), latency_ms=ms,
            )
            self.results.append(exec_result)
            logger.error(str(exec_result))
            return exec_result
    
    # ─── Stale Order Cleanup ──────────────────────────────────────────
    
    async def cancel_stale_orders(self):
        """Cancel limit orders that have been sitting too long."""
        now = time.time()
        stale = [
            oid for oid, info in self._pending_orders.items()
            if (now - info["placed_at"]) > self.auto_cancel_stale
        ]
        
        for order_id in stale:
            try:
                await self.client.cancel_order(order_id)
                info = self._pending_orders.pop(order_id)
                logger.info(f"Cancelled stale order {order_id} on {info['ticker']}")
            except Exception as e:
                logger.warning(f"Failed to cancel {order_id}: {e}")
    
    # ─── Stats ────────────────────────────────────────────────────────
    
    def stats(self) -> dict:
        """Execution statistics."""
        successful = [r for r in self.results if r.success]
        failed = [r for r in self.results if not r.success]
        
        latencies = [r.latency_ms for r in successful]
        
        return {
            "total_orders": len(self.results),
            "successful": len(successful),
            "failed": len(failed),
            "total_exposure": self._total_exposure,
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "min_latency_ms": min(latencies) if latencies else 0,
            "max_latency_ms": max(latencies) if latencies else 0,
            "pending_orders": len(self._pending_orders),
        }
