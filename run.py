#!/usr/bin/env python3
"""
Kalshi Edge — Signal Scanner + Low-Latency Execution

Usage:
    python run.py                  # Interactive mode
    python run.py --scan           # Scan once, print signals, exit
    python run.py --auto           # Auto-execute strong signals
    python run.py --monitor TICK   # Monitor a specific ticker
"""

import asyncio
import argparse
import os
import sys
import time
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.client import KalshiClient
from signals.engine import SignalEngine, SignalStrength
from execution.engine import ExecutionEngine
from scrapers.platforms import ScraperOrchestrator

load_dotenv()

# ─── Logging Setup ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kalshi.main")


# ─── Colors for Terminal Output ───────────────────────────────────────
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"
    WHITE = "\033[97m"
    BG_GREEN = "\033[42m"
    BG_RED = "\033[41m"


def banner():
    print(f"""
{C.CYAN}{C.BOLD}╔═══════════════════════════════════════════════════════╗
║                                                       ║
║   ██╗  ██╗ █████╗ ██╗     ███████╗██╗  ██╗██╗        ║
║   ██║ ██╔╝██╔══██╗██║     ██╔════╝██║  ██║██║        ║
║   █████╔╝ ███████║██║     ███████╗███████║██║        ║
║   ██╔═██╗ ██╔══██║██║     ╚════██║██╔══██║██║        ║
║   ██║  ██╗██║  ██║███████╗███████║██║  ██║██║        ║
║   ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝        ║
║                                                       ║
║   {C.WHITE}E D G E    F I N D E R{C.CYAN}                              ║
║   {C.DIM}Signal Scanner + Low-Latency Execution{C.CYAN}              ║
║                                                       ║
╚═══════════════════════════════════════════════════════╝{C.RESET}
""")


def print_signal(signal, index: int = 0):
    """Pretty-print a signal with colors."""
    arrow = f"{C.GREEN}▲ BUY" if "buy" in signal.direction.value else f"{C.RED}▼ SELL"
    side = "YES" if "yes" in signal.direction.value else "NO"
    
    stars = signal.strength.value
    strength_bar = f"{'█' * stars}{'░' * (4 - stars)}"
    strength_color = [C.DIM, C.YELLOW, C.CYAN, C.GREEN, C.MAGENTA][stars]
    
    edge_color = C.GREEN if signal.edge_cents >= 5 else C.YELLOW
    
    print(f"""
{C.BOLD}{'─' * 60}{C.RESET}
{C.WHITE}{C.BOLD} [{index+1}] {signal.ticker}{C.RESET}
     {signal.title}
     
     {arrow} {side}{C.RESET}  │  {strength_color}{C.BOLD}{strength_bar} {signal.strength.name}{C.RESET}
     
     {C.DIM}Price:{C.RESET} {signal.kalshi_price}¢  →  {C.BOLD}Fair: {signal.fair_value}¢{C.RESET}  │  {edge_color}Edge: {signal.edge_cents:.1f}¢{C.RESET}
     {C.DIM}Size:{C.RESET} {signal.suggested_size} contracts  │  {C.DIM}Cost:{C.RESET} ${signal.max_cost:.2f}  │  {C.GREEN}EV: ${signal.expected_ev:.2f}{C.RESET}
     {C.DIM}Confidence:{C.RESET} {signal.confidence:.0%}  │  {C.DIM}EV Ratio:{C.RESET} {signal.ev_ratio:.1%}
     
     {C.CYAN}Reason:{C.RESET} {signal.reason}
     {C.DIM}Source: {signal.source}{C.RESET}""")


def print_stats(client, execution):
    """Print latency and execution stats."""
    stats = execution.stats()
    print(f"""
{C.BOLD}{'═' * 60}{C.RESET}
{C.WHITE}{C.BOLD} STATS{C.RESET}
  {C.DIM}API Latency:{C.RESET}  avg={client.latency.avg:.0f}ms  p50={client.latency.p50:.0f}ms  p99={client.latency.p99:.0f}ms  min={client.latency.min:.0f}ms
  {C.DIM}Order Latency:{C.RESET} avg={client.order_latency.avg:.0f}ms  min={client.order_latency.min:.0f}ms
  {C.DIM}Orders:{C.RESET}       {stats['successful']} filled / {stats['failed']} failed / {stats['pending_orders']} pending
  {C.DIM}Exposure:{C.RESET}     ${stats['total_exposure']:.2f}
{'═' * 60}""")


async def interactive_mode(client, signals_engine, execution, scrapers):
    """Main interactive loop — scan, review, execute."""
    
    while True:
        print(f"\n{C.BOLD}{C.CYAN}Commands:{C.RESET}")
        print(f"  {C.WHITE}scan{C.RESET}      — Scan all markets for signals")
        print(f"  {C.WHITE}exec N{C.RESET}    — Execute signal #N")
        print(f"  {C.WHITE}exec all{C.RESET}  — Execute all strong signals")
        print(f"  {C.WHITE}look TICK{C.RESET} — Deep-dive on a specific ticker")
        print(f"  {C.WHITE}balance{C.RESET}   — Check account balance")
        print(f"  {C.WHITE}positions{C.RESET} — View current positions")
        print(f"  {C.WHITE}orders{C.RESET}    — View open orders")
        print(f"  {C.WHITE}stats{C.RESET}     — Latency and execution stats")
        print(f"  {C.WHITE}refresh{C.RESET}   — Refresh external platform data")
        print(f"  {C.WHITE}quit{C.RESET}      — Exit")
        
        try:
            cmd = input(f"\n{C.GREEN}❯{C.RESET} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        
        if not cmd:
            continue
        
        parts = cmd.split()
        action = parts[0]
        
        # ─── SCAN ─────────────────────────────────────────
        if action == "scan":
            print(f"\n{C.YELLOW}Scanning markets for edges...{C.RESET}")
            
            # Feed cross-platform data into signal engine
            signals = await signals_engine.scan_all_markets(client, limit=100, min_volume=50)
            
            if not signals:
                print(f"{C.DIM}No signals found. Markets may be efficiently priced.{C.RESET}")
                continue
            
            print(f"\n{C.GREEN}{C.BOLD}Found {len(signals)} signals:{C.RESET}")
            
            for i, sig in enumerate(signals[:15]):
                print_signal(sig, i)
            
            if len(signals) > 15:
                print(f"\n{C.DIM}... and {len(signals) - 15} more. Showing top 15.{C.RESET}")
        
        # ─── EXECUTE ──────────────────────────────────────
        elif action == "exec":
            if len(parts) < 2:
                print(f"{C.RED}Usage: exec N or exec all{C.RESET}")
                continue
            
            if parts[1] == "all":
                strong = signals_engine.top_signals(n=5, min_strength=SignalStrength.STRONG)
                if not strong:
                    print(f"{C.YELLOW}No strong signals to execute.{C.RESET}")
                    continue
                
                print(f"\n{C.YELLOW}Executing {len(strong)} strong signals...{C.RESET}")
                for sig in strong:
                    result = await execution.execute(sig)
                    if result.success:
                        print(f"  {C.GREEN}{result}{C.RESET}")
                    else:
                        print(f"  {C.RED}{result}{C.RESET}")
            else:
                try:
                    idx = int(parts[1]) - 1
                    if 0 <= idx < len(signals_engine.signals):
                        sig = signals_engine.signals[idx]
                        print(f"\n{C.YELLOW}Executing signal #{idx+1}: {sig.ticker} {sig.direction.value}...{C.RESET}")
                        
                        # Confirm
                        confirm = input(f"  {C.WHITE}Confirm? [y/N]{C.RESET} ").strip().lower()
                        if confirm != "y":
                            print(f"{C.DIM}Cancelled.{C.RESET}")
                            continue
                        
                        result = await execution.execute(sig)
                        if result.success:
                            print(f"\n  {C.GREEN}{C.BOLD}{result}{C.RESET}")
                        else:
                            print(f"\n  {C.RED}{result}{C.RESET}")
                    else:
                        print(f"{C.RED}Invalid signal number.{C.RESET}")
                except ValueError:
                    print(f"{C.RED}Usage: exec N (number){C.RESET}")
        
        # ─── LOOK (deep dive) ────────────────────────────
        elif action == "look":
            if len(parts) < 2:
                print(f"{C.RED}Usage: look TICKER{C.RESET}")
                continue
            
            ticker = parts[1].upper()
            print(f"\n{C.YELLOW}Fetching {ticker}...{C.RESET}")
            
            try:
                market_data = await client.get_market(ticker)
                m = market_data.get("market", market_data)
                ob = await client.get_orderbook(ticker, depth=5)
                trades = await client.get_trades(ticker, limit=20)
                
                yes_price = m.get("yes_ask") or m.get("last_price") or 0
                no_price = 100 - yes_price
                
                print(f"""
{C.BOLD}{'═' * 60}{C.RESET}
{C.WHITE}{C.BOLD} {ticker}{C.RESET}
  {m.get('title', '')}
  
  {C.GREEN}YES: {yes_price}¢{C.RESET}  │  {C.RED}NO: {no_price}¢{C.RESET}
  Volume: {m.get('volume', 0):,}  │  OI: {m.get('open_interest', 0):,}  │  24h Vol: {m.get('volume_24h', 0):,}
  
  {C.CYAN}Orderbook:{C.RESET}""")
                
                bids = ob.get("yes", {}).get("bids", ob.get("bids", []))[:5]
                asks = ob.get("yes", {}).get("asks", ob.get("asks", []))[:5]
                
                for a in reversed(asks):
                    bar = "█" * min(20, a[1] // 10)
                    print(f"    {C.RED}{a[0]:3d}¢{C.RESET} │ {bar} {a[1]}")
                
                if bids and asks:
                    spread = asks[0][0] - bids[0][0]
                    print(f"    {C.DIM}{'─' * 30} spread: {spread}¢{C.RESET}")
                
                for b in bids:
                    bar = "█" * min(20, b[1] // 10)
                    print(f"    {C.GREEN}{b[0]:3d}¢{C.RESET} │ {bar} {b[1]}")
                
                print(f"\n  {C.CYAN}Recent Trades:{C.RESET}")
                for t in trades[:10]:
                    tp = t.get("yes_price", t.get("price", "?"))
                    tc = t.get("count", 1)
                    tt = t.get("created_time", "")[:19]
                    print(f"    {tt}  │  {tp}¢  ×{tc}")
                
                # Cross-platform comparison
                ext = scrapers.find_cross_platform_prices(m.get("title", ""))
                if ext:
                    print(f"\n  {C.MAGENTA}Cross-Platform:{C.RESET}")
                    for platform, price in ext.items():
                        diff = price - yes_price
                        color = C.GREEN if diff > 0 else C.RED if diff < 0 else C.DIM
                        print(f"    {platform:15s}  {price}¢  ({color}{diff:+d}¢{C.RESET})")
                
                # Run signals on this market
                sigs = await signals_engine.scan_market(client, ticker, m)
                if sigs:
                    print(f"\n  {C.YELLOW}Signals:{C.RESET}")
                    for sig in sigs:
                        print_signal(sig, 0)
                
                print(f"{'═' * 60}")
                
            except Exception as e:
                print(f"{C.RED}Error: {e}{C.RESET}")
        
        # ─── BALANCE ──────────────────────────────────────
        elif action == "balance":
            try:
                bal = await client.get_balance()
                cash = bal.get("balance", 0) / 100
                port = bal.get("portfolio_value", 0) / 100
                print(f"\n  {C.GREEN}Cash:{C.RESET}      ${cash:.2f}")
                print(f"  {C.CYAN}Portfolio:{C.RESET} ${port:.2f}")
                print(f"  {C.WHITE}{C.BOLD}Total:{C.RESET}     ${cash + port:.2f}")
            except Exception as e:
                print(f"{C.RED}Error: {e}{C.RESET}")
        
        # ─── POSITIONS ────────────────────────────────────
        elif action == "positions":
            try:
                positions = await client.get_positions(limit=50)
                if not positions:
                    print(f"{C.DIM}No open positions.{C.RESET}")
                    continue
                
                print(f"\n{'Ticker':<25} {'Side':<6} {'Qty':<6} {'Exposure':<10}")
                print(f"{'─' * 50}")
                for pos in positions:
                    print(f"{pos.get('ticker', '?'):<25} {pos.get('side', '?'):<6} "
                          f"{pos.get('total_traded', 0):<6} "
                          f"${pos.get('market_exposure', 0) / 100:.2f}")
            except Exception as e:
                print(f"{C.RED}Error: {e}{C.RESET}")
        
        # ─── ORDERS ───────────────────────────────────────
        elif action == "orders":
            try:
                orders = await client.get_orders(limit=50)
                resting = [o for o in orders if o.get("status") == "resting"]
                if not resting:
                    print(f"{C.DIM}No open orders.{C.RESET}")
                    continue
                
                print(f"\n{'ID':<12} {'Ticker':<22} {'Side':<5} {'Price':<7} {'Qty':<5}")
                print(f"{'─' * 55}")
                for o in resting:
                    price = o.get("yes_price") or o.get("no_price") or "MKT"
                    print(f"{o.get('order_id', '?')[:10]:<12} {o.get('ticker', '?'):<22} "
                          f"{o.get('side', '?'):<5} {price:<7} {o.get('remaining_count', '?'):<5}")
            except Exception as e:
                print(f"{C.RED}Error: {e}{C.RESET}")
        
        # ─── STATS ────────────────────────────────────────
        elif action == "stats":
            print_stats(client, execution)
        
        # ─── REFRESH ──────────────────────────────────────
        elif action == "refresh":
            print(f"{C.YELLOW}Refreshing external platforms...{C.RESET}")
            await scrapers.refresh_all()
            print(f"{C.GREEN}Done.{C.RESET}")
        
        # ─── QUIT ─────────────────────────────────────────
        elif action in ("quit", "exit", "q"):
            break
        
        else:
            print(f"{C.DIM}Unknown command: {action}{C.RESET}")


async def auto_mode(client, signals_engine, execution, scrapers, interval: int = 60):
    """Auto-scan and execute strong signals on a loop."""
    print(f"{C.YELLOW}AUTO MODE: Scanning every {interval}s, executing STRONG+ signals{C.RESET}")
    
    while True:
        try:
            # Refresh external data periodically
            await scrapers.refresh_all()
            
            # Scan for signals
            signals = await signals_engine.scan_all_markets(client, limit=100)
            strong = signals_engine.top_signals(n=3, min_strength=SignalStrength.STRONG)
            
            if strong:
                print(f"\n{C.GREEN}{C.BOLD}Found {len(strong)} strong signals:{C.RESET}")
                for sig in strong:
                    print_signal(sig, 0)
                    result = await execution.execute(sig)
                    print(f"  → {C.GREEN if result.success else C.RED}{result}{C.RESET}")
            else:
                print(f"{C.DIM}[{time.strftime('%H:%M:%S')}] No strong signals. Waiting...{C.RESET}")
            
            # Clean up stale orders
            await execution.cancel_stale_orders()
            
            await asyncio.sleep(interval)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Auto-mode error: {e}")
            await asyncio.sleep(10)


async def scan_once(client, signals_engine, scrapers):
    """Scan once, print all signals, exit."""
    await scrapers.refresh_all()
    signals = await signals_engine.scan_all_markets(client, limit=200)
    
    if not signals:
        print(f"{C.DIM}No signals found.{C.RESET}")
        return
    
    print(f"\n{C.GREEN}{C.BOLD}Found {len(signals)} signals:{C.RESET}")
    for i, sig in enumerate(signals):
        print_signal(sig, i)


async def main():
    parser = argparse.ArgumentParser(description="Kalshi Edge — Signal Scanner + Execution")
    parser.add_argument("--scan", action="store_true", help="Scan once and exit")
    parser.add_argument("--auto", action="store_true", help="Auto-execute strong signals")
    parser.add_argument("--interval", type=int, default=60, help="Scan interval in seconds (auto mode)")
    parser.add_argument("--monitor", type=str, help="Monitor a specific ticker")
    parser.add_argument("--demo", action="store_true", default=True, help="Use demo environment")
    parser.add_argument("--live", action="store_true", help="Use LIVE environment (real money!)")
    parser.add_argument("--max-position", type=float, default=50, help="Max $ per position")
    parser.add_argument("--max-exposure", type=float, default=500, help="Max total $ exposure")
    args = parser.parse_args()
    
    banner()
    
    email = os.getenv("KALSHI_EMAIL")
    password = os.getenv("KALSHI_PASSWORD")
    
    if not email or not password:
        print(f"{C.RED}Set KALSHI_EMAIL and KALSHI_PASSWORD in .env{C.RESET}")
        sys.exit(1)
    
    demo = not args.live
    if not demo:
        print(f"{C.BG_RED}{C.WHITE}{C.BOLD} ⚠ LIVE MODE — REAL MONEY ⚠ {C.RESET}")
        confirm = input(f"Type 'CONFIRM' to proceed: ").strip()
        if confirm != "CONFIRM":
            print("Aborted.")
            sys.exit(0)
    
    # ─── Initialize ───────────────────────────────────────
    client = KalshiClient(email, password, demo=demo)
    signals_engine = SignalEngine()
    scrapers = ScraperOrchestrator()
    
    print(f"{C.YELLOW}Connecting...{C.RESET}")
    
    await client.connect()
    await scrapers.connect_all()
    
    execution = ExecutionEngine(
        client,
        max_position_usd=args.max_position,
        max_total_exposure=args.max_exposure,
    )
    
    # Initial external data refresh
    print(f"{C.YELLOW}Loading external platform data...{C.RESET}")
    await scrapers.refresh_all()
    
    # Feed cross-platform data into signal engine
    # (This happens in the scan loop too, but seed it now)
    
    bal = await client.get_balance()
    cash = bal.get("balance", 0) / 100
    env_str = f"{C.YELLOW}DEMO{C.RESET}" if demo else f"{C.RED}LIVE{C.RESET}"
    print(f"\n{C.GREEN}Connected!{C.RESET} [{env_str}] Balance: ${cash:.2f}")
    print(f"  API latency: {client.latency.avg:.0f}ms avg")
    
    try:
        if args.scan:
            await scan_once(client, signals_engine, scrapers)
        elif args.auto:
            await auto_mode(client, signals_engine, execution, scrapers, args.interval)
        elif args.monitor:
            # Quick look at one ticker then interactive
            market_data = await client.get_market(args.monitor.upper())
            m = market_data.get("market", market_data)
            print(f"\n  {C.BOLD}{m.get('title', args.monitor)}{C.RESET}")
            print(f"  YES: {m.get('yes_ask', '?')}¢ │ Volume: {m.get('volume', 0):,}")
            await interactive_mode(client, signals_engine, execution, scrapers)
        else:
            await interactive_mode(client, signals_engine, execution, scrapers)
    finally:
        print(f"\n{C.DIM}Shutting down...{C.RESET}")
        await scrapers.close_all()
        await client.close()
        print(f"{C.DIM}Goodbye.{C.RESET}")


if __name__ == "__main__":
    asyncio.run(main())
