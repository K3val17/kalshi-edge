# Kalshi Edge — Signal Scanner + Low-Latency Execution

A Python system that scans Kalshi prediction markets for mispriced contracts, tells you what to bet on (and why), and executes trades with minimal latency.

## What This Actually Does

**1. Finds edges** — Scans 100+ open markets using 5 signal strategies:

| Signal | What It Detects | Typical Edge |
|---|---|---|
| **Orderbook Imbalance** | Bid depth ≫ ask depth (or vice versa) = someone knows something | 2-10¢ |
| **Volume Anomaly** | Sudden trade spike = informed traders moving | 2-8¢ |
| **Midpoint Edge** | Orderbook midpoint diverges from last price | 3-7¢ |
| **Cross-Platform Arb** | Kalshi price ≠ Polymarket/Metaculus price on same event | 5-15¢ |
| **Spread Capture** | Wide bid/ask spread = place limit inside to capture | 2-5¢ |

**2. Ranks opportunities** by edge size × confidence and tells you exactly what to buy, how much, and why.

**3. Executes with speed** — Pre-warmed connections, async I/O, `orjson` fast serialization, with full latency tracking on every order.

## Quick Start

```bash
# Install (3 lightweight dependencies, no bloat)
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env → add Kalshi email/password

# Run interactive mode
python run.py

# Or scan once and print signals
python run.py --scan

# Or auto-execute strong signals every 60s
python run.py --auto --interval 60
```

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                      KALSHI EDGE                            │
│                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ SCRAPERS │───▶│ SIGNAL ENGINE│───▶│ EXECUTION ENGINE │  │
│  └──────────┘    └──────────────┘    └──────────────────┘  │
│       │                │                     │              │
│  • Polymarket    • OB Imbalance       • Kelly sizing       │
│  • Metaculus     • Volume Anomaly     • Slippage check     │
│  • News RSS     • Midpoint Edge      • Pre-warmed conn    │
│                 • Cross-Platform     • Latency tracking    │
│                 • Spread Capture     • Risk limits         │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              KALSHI API CLIENT                        │  │
│  │  • aiohttp connection pool (20 concurrent)           │  │
│  │  • orjson serialization                              │  │
│  │  • Auto token refresh                                │  │
│  │  • WebSocket for real-time orderbook                 │  │
│  │  • Latency stats: avg / p50 / p99 / min             │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Commands (Interactive Mode)

| Command | Description |
|---|---|
| `scan` | Scan all markets, rank signals by edge × confidence |
| `exec N` | Execute signal #N (with confirmation) |
| `exec all` | Execute all STRONG signals automatically |
| `look TICKER` | Deep-dive: orderbook, trades, cross-platform comparison |
| `balance` | Check cash + portfolio value |
| `positions` | View all open positions |
| `orders` | View pending limit orders |
| `stats` | Latency stats: API avg/p50/p99, order execution times |
| `refresh` | Re-scrape Polymarket/Metaculus/News |
| `quit` | Exit |

## CLI Flags

```bash
python run.py                         # Interactive mode (default)
python run.py --scan                  # Scan once, print signals, exit
python run.py --auto                  # Auto-execute strong signals
python run.py --auto --interval 30    # Auto-scan every 30 seconds
python run.py --monitor FED-26MAR     # Deep-dive a specific ticker
python run.py --live                  # USE REAL MONEY (requires confirmation)
python run.py --max-position 100      # Max $100 per trade (default $50)
python run.py --max-exposure 1000     # Max $1000 total (default $500)
```

## Low-Latency Architecture

What makes this fast:

1. **aiohttp with connection pooling** — 20 persistent TCP connections to Kalshi, no connection setup overhead per request
2. **orjson** — 3-10x faster JSON serialization than stdlib `json`
3. **Pre-built order payloads** — Construct the order JSON before the signal fires, then just POST it
4. **WebSocket feed** — Real-time orderbook updates without polling
5. **Async everything** — Market scanning runs signal generators in parallel with `asyncio.gather`
6. **DNS caching** — 5 min DNS TTL cache so we never re-resolve Kalshi's IP
7. **Keep-alive connections** — 30s keepalive so TCP connections stay warm between orders

Typical latency on a decent connection: **50-150ms** round-trip for order placement.

## Risk Controls

| Control | Default | Description |
|---|---|---|
| Max position | $50 | Max dollar amount per single trade |
| Max exposure | $500 | Max total portfolio exposure |
| Slippage limit | 3¢ | Abort if price moved >3¢ since signal |
| Cooldown | 5s | Min time between orders on same ticker |
| Kelly fraction | 0.25 | Conservative quarter-Kelly sizing |
| Stale cancel | 5 min | Auto-cancel unfilled limit orders |

## What You Need

**Just a Kalshi account.** That's it.

- Sign up at [kalshi.com](https://kalshi.com) and verify identity
- For demo/paper trading: [demo.kalshi.co](https://demo.kalshi.co)
- No separate API keys — authenticates with your email/password
- Python 3.10+ and the 3 pip dependencies listed in requirements.txt

No paid APIs, no external services, no databases. The cross-platform scrapers use free public endpoints (Polymarket public API, Metaculus public API, news RSS feeds).

## Extending

**Add a new signal strategy:**

```python
# In signals/engine.py, create a class with:
class MySignal:
    async def analyze(self, client, ticker, market) -> Optional[Signal]:
        # Your logic here
        return Signal(...)

# Then add it to SignalEngine.__init__:
self.generators.append(MySignal())
```

**Ideas for additional signals:**
- Twitter/X sentiment analysis on market topics
- Weather API data for weather markets
- Economic data releases (BLS, Fed) vs market expectations
- Machine learning model trained on historical Kalshi data
- Options-implied probabilities from Deribit/CME for financial markets

## Disclaimer

This is a tool for your own analysis and execution on a regulated exchange. Prediction market contracts are financial instruments. Use demo mode first. This is not financial advice.
