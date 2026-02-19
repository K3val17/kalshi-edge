"""
Signal Engine — Finds edges in Kalshi markets.

Generates BUY/SELL signals by:
1. Cross-platform arbitrage (Kalshi vs Polymarket/Metaculus/PredictIt)
2. Volume anomaly detection (unusual activity = informed traders)
3. Price momentum / mean reversion
4. News-driven signals (headline sentiment vs market price)
5. Orderbook imbalance (bid/ask depth skew)
6. Stale market detection (markets that haven't moved but should have)
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger("kalshi.signals")


class SignalStrength(Enum):
    WEAK = 1
    MODERATE = 2
    STRONG = 3
    VERY_STRONG = 4


class SignalDirection(Enum):
    BUY_YES = "buy_yes"
    BUY_NO = "buy_no"
    SELL_YES = "sell_yes"
    SELL_NO = "sell_no"


@dataclass
class Signal:
    """A trading signal with all context needed to decide + execute."""
    ticker: str
    title: str
    direction: SignalDirection
    strength: SignalStrength
    edge_cents: float          # estimated edge in cents (e.g., 5 = market is 5¢ mispriced)
    confidence: float          # 0-1 confidence in the signal
    reason: str                # human-readable explanation
    source: str                # which signal generator produced this
    kalshi_price: int          # current Kalshi price (cents)
    fair_value: Optional[int]  # our estimated fair value (cents)
    suggested_size: int        # recommended contract count
    max_cost: float            # max dollar cost at suggested size
    expected_ev: float         # expected value in dollars
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)
    
    @property
    def ev_ratio(self) -> float:
        """Expected value as ratio of cost."""
        return self.expected_ev / self.max_cost if self.max_cost > 0 else 0
    
    def __str__(self):
        arrow = "🟢" if "buy" in self.direction.value else "🔴"
        stars = "★" * self.strength.value + "☆" * (4 - self.strength.value)
        return (
            f"{arrow} [{stars}] {self.direction.value.upper()} {self.ticker}\n"
            f"   {self.title}\n"
            f"   Price: {self.kalshi_price}¢ → Fair: {self.fair_value}¢ | Edge: {self.edge_cents:.1f}¢\n"
            f"   Size: {self.suggested_size} contracts | Cost: ${self.max_cost:.2f} | EV: ${self.expected_ev:.2f}\n"
            f"   Reason: {self.reason}\n"
            f"   Source: {self.source}"
        )


class OrderbookImbalanceSignal:
    """
    Detects orderbook imbalance — when one side has significantly
    more depth, price is likely to move toward the thinner side.
    """
    
    def __init__(self, imbalance_threshold: float = 2.0):
        self.threshold = imbalance_threshold  # ratio needed to trigger
    
    async def analyze(self, client, ticker: str, market: dict) -> Optional[Signal]:
        try:
            ob = await client.get_orderbook(ticker, depth=10)
        except Exception as e:
            logger.debug(f"Orderbook fetch failed for {ticker}: {e}")
            return None
        
        # Sum bid and ask depth
        bids = ob.get("yes", {}).get("bids", ob.get("bids", []))
        asks = ob.get("yes", {}).get("asks", ob.get("asks", []))
        
        bid_depth = sum(level[1] for level in bids) if bids else 0
        ask_depth = sum(level[1] for level in asks) if asks else 0
        
        if bid_depth == 0 or ask_depth == 0:
            return None
        
        ratio = bid_depth / ask_depth
        
        yes_price = market.get("yes_ask") or market.get("last_price") or 50
        
        if ratio >= self.threshold:
            # Heavy bids → price likely to go up → buy YES
            edge = min(ratio * 2, 10)
            fair = min(99, yes_price + int(edge))
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_YES,
                strength=SignalStrength.MODERATE if ratio < 3 else SignalStrength.STRONG,
                edge_cents=edge,
                confidence=min(0.7, 0.3 + ratio * 0.1),
                reason=f"Bid depth {bid_depth} vs ask depth {ask_depth} (ratio {ratio:.1f}x) — heavy buying pressure",
                source="orderbook_imbalance",
                kalshi_price=yes_price,
                fair_value=fair,
                suggested_size=max(1, int(10 / (yes_price / 100))),
                max_cost=max(1, int(10 / (yes_price / 100))) * yes_price / 100,
                expected_ev=edge * max(1, int(10 / (yes_price / 100))) / 100,
                metadata={"bid_depth": bid_depth, "ask_depth": ask_depth, "ratio": ratio},
            )
        
        elif 1 / ratio >= self.threshold:
            # Heavy asks → price likely to go down → buy NO
            inv_ratio = ask_depth / bid_depth
            edge = min(inv_ratio * 2, 10)
            no_price = 100 - yes_price
            fair = min(99, no_price + int(edge))
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_NO,
                strength=SignalStrength.MODERATE if inv_ratio < 3 else SignalStrength.STRONG,
                edge_cents=edge,
                confidence=min(0.7, 0.3 + inv_ratio * 0.1),
                reason=f"Ask depth {ask_depth} vs bid depth {bid_depth} (ratio {inv_ratio:.1f}x) — heavy selling pressure",
                source="orderbook_imbalance",
                kalshi_price=yes_price,
                fair_value=100 - fair,
                suggested_size=max(1, int(10 / (no_price / 100))),
                max_cost=max(1, int(10 / (no_price / 100))) * no_price / 100,
                expected_ev=edge * max(1, int(10 / (no_price / 100))) / 100,
                metadata={"bid_depth": bid_depth, "ask_depth": ask_depth, "ratio": 1/ratio},
            )
        
        return None


class VolumeAnomalySignal:
    """
    Detects unusual volume spikes — when recent volume is significantly
    above average, informed traders may be moving the market.
    """
    
    def __init__(self, spike_threshold: float = 3.0):
        self.threshold = spike_threshold
    
    async def analyze(self, client, ticker: str, market: dict) -> Optional[Signal]:
        try:
            trades = await client.get_trades(ticker, limit=200)
        except Exception:
            return None
        
        if len(trades) < 20:
            return None
        
        now = time.time()
        
        # Count trades in last hour vs average hourly rate
        recent = [t for t in trades if (now - self._parse_ts(t)) < 3600]
        older = [t for t in trades if (now - self._parse_ts(t)) >= 3600]
        
        if not older:
            return None
        
        # Estimate time span of older trades
        oldest_ts = min(self._parse_ts(t) for t in older)
        hours_span = max(1, (now - 3600 - oldest_ts) / 3600)
        avg_hourly = len(older) / hours_span
        
        if avg_hourly == 0:
            return None
        
        spike_ratio = len(recent) / avg_hourly
        
        if spike_ratio < self.threshold:
            return None
        
        # Determine direction of the spike
        if not recent:
            return None
        
        recent_prices = [t.get("yes_price", t.get("price", 50)) for t in recent]
        price_trend = recent_prices[-1] - recent_prices[0] if len(recent_prices) > 1 else 0
        
        yes_price = market.get("yes_ask") or market.get("last_price") or 50
        
        if price_trend > 0:
            direction = SignalDirection.BUY_YES
            edge = min(spike_ratio * 1.5, 8)
            fair = min(99, yes_price + int(edge))
        else:
            direction = SignalDirection.BUY_NO
            edge = min(spike_ratio * 1.5, 8)
            fair = max(1, yes_price - int(edge))
        
        return Signal(
            ticker=ticker,
            title=market.get("title", ticker),
            direction=direction,
            strength=SignalStrength.MODERATE if spike_ratio < 5 else SignalStrength.STRONG,
            edge_cents=edge,
            confidence=min(0.65, 0.3 + spike_ratio * 0.05),
            reason=f"Volume spike: {len(recent)} trades/hr vs {avg_hourly:.0f} avg ({spike_ratio:.1f}x). Price trend: {price_trend:+d}¢",
            source="volume_anomaly",
            kalshi_price=yes_price,
            fair_value=fair,
            suggested_size=max(1, int(5 / (yes_price / 100))),
            max_cost=max(1, int(5 / (yes_price / 100))) * yes_price / 100,
            expected_ev=edge * max(1, int(5 / (yes_price / 100))) / 100,
            metadata={"recent_count": len(recent), "avg_hourly": avg_hourly, "spike_ratio": spike_ratio},
        )
    
    def _parse_ts(self, trade: dict) -> float:
        ct = trade.get("created_time", "")
        if ct:
            from datetime import datetime
            try:
                return datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
            except Exception:
                pass
        return trade.get("ts", time.time())


class MidpointEdgeSignal:
    """
    Compares the market's last price to the orderbook midpoint.
    If they diverge significantly, there's a potential edge.
    """
    
    def __init__(self, min_edge_cents: int = 3):
        self.min_edge = min_edge_cents
    
    async def analyze(self, client, ticker: str, market: dict) -> Optional[Signal]:
        try:
            ob = await client.get_orderbook(ticker, depth=5)
        except Exception:
            return None
        
        bids = ob.get("yes", {}).get("bids", ob.get("bids", []))
        asks = ob.get("yes", {}).get("asks", ob.get("asks", []))
        
        if not bids or not asks:
            return None
        
        best_bid = bids[0][0]
        best_ask = asks[0][0]
        midpoint = (best_bid + best_ask) / 2
        
        yes_price = market.get("yes_ask") or market.get("last_price") or 50
        
        edge = abs(midpoint - yes_price)
        
        if edge < self.min_edge:
            return None
        
        if midpoint > yes_price:
            # Midpoint suggests YES is underpriced → buy YES
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_YES,
                strength=SignalStrength.MODERATE if edge < 5 else SignalStrength.STRONG,
                edge_cents=edge,
                confidence=min(0.6, 0.3 + edge * 0.05),
                reason=f"Orderbook mid {midpoint:.0f}¢ vs last price {yes_price}¢ — YES underpriced by {edge:.0f}¢",
                source="midpoint_edge",
                kalshi_price=yes_price,
                fair_value=int(midpoint),
                suggested_size=max(1, int(10 / (yes_price / 100))),
                max_cost=max(1, int(10 / (yes_price / 100))) * yes_price / 100,
                expected_ev=edge * max(1, int(10 / (yes_price / 100))) / 100,
                metadata={"best_bid": best_bid, "best_ask": best_ask, "midpoint": midpoint},
            )
        else:
            no_price = 100 - yes_price
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_NO,
                strength=SignalStrength.MODERATE if edge < 5 else SignalStrength.STRONG,
                edge_cents=edge,
                confidence=min(0.6, 0.3 + edge * 0.05),
                reason=f"Orderbook mid {midpoint:.0f}¢ vs last price {yes_price}¢ — NO underpriced by {edge:.0f}¢",
                source="midpoint_edge",
                kalshi_price=yes_price,
                fair_value=int(midpoint),
                suggested_size=max(1, int(10 / (no_price / 100))),
                max_cost=max(1, int(10 / (no_price / 100))) * no_price / 100,
                expected_ev=edge * max(1, int(10 / (no_price / 100))) / 100,
                metadata={"best_bid": best_bid, "best_ask": best_ask, "midpoint": midpoint},
            )


class CrossPlatformArbitrageSignal:
    """
    Compares Kalshi prices against other prediction market platforms.
    Requires scraped data from Polymarket, Metaculus, or PredictIt.
    """
    
    def __init__(self, min_edge_cents: int = 5):
        self.min_edge = min_edge_cents
        self.external_prices: dict = {}  # ticker -> {"platform": price}
    
    def update_external(self, ticker: str, platform: str, price: int):
        """Feed in scraped prices from other platforms."""
        if ticker not in self.external_prices:
            self.external_prices[ticker] = {}
        self.external_prices[ticker][platform] = price
    
    async def analyze(self, client, ticker: str, market: dict) -> Optional[Signal]:
        external = self.external_prices.get(ticker)
        if not external:
            return None
        
        yes_price = market.get("yes_ask") or market.get("last_price") or 50
        
        # Average external price
        avg_external = sum(external.values()) / len(external)
        edge = abs(avg_external - yes_price)
        
        if edge < self.min_edge:
            return None
        
        platforms_str = ", ".join(f"{p}: {v}¢" for p, v in external.items())
        
        if avg_external > yes_price:
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_YES,
                strength=SignalStrength.STRONG if edge >= 8 else SignalStrength.MODERATE,
                edge_cents=edge,
                confidence=min(0.8, 0.4 + edge * 0.04),
                reason=f"Cross-platform arb: Kalshi {yes_price}¢ vs [{platforms_str}] — Kalshi YES is cheap by {edge:.0f}¢",
                source="cross_platform_arb",
                kalshi_price=yes_price,
                fair_value=int(avg_external),
                suggested_size=max(1, int(20 / (yes_price / 100))),
                max_cost=max(1, int(20 / (yes_price / 100))) * yes_price / 100,
                expected_ev=edge * max(1, int(20 / (yes_price / 100))) / 100,
                metadata={"external": external, "avg_external": avg_external},
            )
        else:
            no_price = 100 - yes_price
            return Signal(
                ticker=ticker,
                title=market.get("title", ticker),
                direction=SignalDirection.BUY_NO,
                strength=SignalStrength.STRONG if edge >= 8 else SignalStrength.MODERATE,
                edge_cents=edge,
                confidence=min(0.8, 0.4 + edge * 0.04),
                reason=f"Cross-platform arb: Kalshi {yes_price}¢ vs [{platforms_str}] — Kalshi NO is cheap by {edge:.0f}¢",
                source="cross_platform_arb",
                kalshi_price=yes_price,
                fair_value=int(avg_external),
                suggested_size=max(1, int(20 / (no_price / 100))),
                max_cost=max(1, int(20 / (no_price / 100))) * no_price / 100,
                expected_ev=edge * max(1, int(20 / (no_price / 100))) / 100,
                metadata={"external": external, "avg_external": avg_external},
            )


class SpreadCaptureSignal:
    """
    Finds markets with wide spreads where you can place limit orders
    inside the spread to capture the bid-ask as profit.
    """
    
    def __init__(self, min_spread_cents: int = 5):
        self.min_spread = min_spread_cents
    
    async def analyze(self, client, ticker: str, market: dict) -> Optional[Signal]:
        try:
            ob = await client.get_orderbook(ticker, depth=5)
        except Exception:
            return None
        
        bids = ob.get("yes", {}).get("bids", ob.get("bids", []))
        asks = ob.get("yes", {}).get("asks", ob.get("asks", []))
        
        if not bids or not asks:
            return None
        
        best_bid = bids[0][0]
        best_ask = asks[0][0]
        spread = best_ask - best_bid
        
        if spread < self.min_spread:
            return None
        
        # Place a limit order inside the spread
        limit_price = best_bid + (spread // 2)
        
        return Signal(
            ticker=ticker,
            title=market.get("title", ticker),
            direction=SignalDirection.BUY_YES,
            strength=SignalStrength.MODERATE if spread < 8 else SignalStrength.STRONG,
            edge_cents=spread / 2,
            confidence=0.5,  # spread capture is probabilistic
            reason=f"Wide spread: bid {best_bid}¢ / ask {best_ask}¢ (spread {spread}¢). Limit buy at {limit_price}¢ captures ~{spread//2}¢ edge",
            source="spread_capture",
            kalshi_price=best_ask,
            fair_value=limit_price,
            suggested_size=5,
            max_cost=5 * limit_price / 100,
            expected_ev=(spread / 2) * 5 / 100 * 0.5,
            metadata={"spread": spread, "best_bid": best_bid, "best_ask": best_ask, "limit_price": limit_price},
        )


class SignalEngine:
    """
    Orchestrates all signal generators and produces ranked recommendations.
    """
    
    def __init__(self):
        self.generators = [
            OrderbookImbalanceSignal(imbalance_threshold=2.0),
            VolumeAnomalySignal(spike_threshold=3.0),
            MidpointEdgeSignal(min_edge_cents=3),
            CrossPlatformArbitrageSignal(min_edge_cents=5),
            SpreadCaptureSignal(min_spread_cents=5),
        ]
        self.signals: list[Signal] = []
    
    @property
    def arb_signal(self) -> CrossPlatformArbitrageSignal:
        """Access the cross-platform arb signal to feed external prices."""
        for g in self.generators:
            if isinstance(g, CrossPlatformArbitrageSignal):
                return g
        return None
    
    async def scan_market(self, client, ticker: str, market: dict) -> list[Signal]:
        """Run all signal generators on a single market."""
        signals = []
        tasks = [gen.analyze(client, ticker, market) for gen in self.generators]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, Signal):
                signals.append(result)
            elif isinstance(result, Exception):
                logger.debug(f"Signal generator error on {ticker}: {result}")
        
        return signals
    
    async def scan_all_markets(
        self, client, limit: int = 100, min_volume: int = 100
    ) -> list[Signal]:
        """
        Scan all open markets and return ranked signals.
        
        This is the main entry point — call this periodically to get
        fresh trading recommendations.
        """
        logger.info(f"Scanning markets for signals (limit={limit})...")
        t0 = time.perf_counter()
        
        markets = await client.get_markets(status="open", limit=limit)
        
        # Filter to markets with meaningful activity
        active_markets = [
            m for m in markets 
            if (m.get("volume", 0) or 0) >= min_volume
        ]
        
        logger.info(f"Found {len(active_markets)} active markets (of {len(markets)} total)")
        
        all_signals = []
        
        # Scan in batches to avoid rate limits
        batch_size = 10
        for i in range(0, len(active_markets), batch_size):
            batch = active_markets[i:i+batch_size]
            tasks = [
                self.scan_market(client, m["ticker"], m) 
                for m in batch
            ]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in batch_results:
                if isinstance(result, list):
                    all_signals.extend(result)
            
            # Small delay between batches to be nice to the API
            if i + batch_size < len(active_markets):
                await asyncio.sleep(0.5)
        
        # Rank by expected value ratio (EV per dollar risked)
        all_signals.sort(key=lambda s: s.edge_cents * s.confidence, reverse=True)
        
        self.signals = all_signals
        
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"Scan complete: {len(all_signals)} signals in {elapsed:.0f}ms")
        
        return all_signals
    
    def top_signals(self, n: int = 10, min_strength: SignalStrength = SignalStrength.MODERATE) -> list[Signal]:
        """Get top N signals above minimum strength."""
        filtered = [s for s in self.signals if s.strength.value >= min_strength.value]
        return filtered[:n]
