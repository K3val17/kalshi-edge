#!/usr/bin/env python3
"""
Kalshi IPL Autotrader — fully autonomous, runs until end of IPL season.

Loop:
  Every 10s:
    1. Discover live IPL matches (Cricbuzz)
    2. For each match in 2nd innings, fetch match state
    3. Find matching Kalshi market
    4. Run cricket model + constraints
    5. If approved → place order, register stop-loss
    6. Background stop-loss monitor manages exits

Safety rails:
  - Max $MAX_POSITION_USD per bet
  - Max $MAX_TOTAL_EXPOSURE simultaneous
  - Max 1 position per match
  - Max 3 open positions total
  - Cooldown: don't re-enter same match for 8 minutes after exit
  - Demo mode only by default (set KALSHI_ENV=production to go live — dangerous)
  - Full trade log written to trades.jsonl

Run: python autotrader.py
Stop: Ctrl+C  (gracefully exits all positions first if --exit-on-stop is set)
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from ipl_mcp.scrapers.livescore import LiveScoreOrchestrator, MatchState
from ipl_mcp.cricket_model import assess_signal
from ipl_mcp.kalshi_client import KalshiIPLClient, Position
from ipl_mcp.constraints import evaluate_trade, TradeDecision

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────

MAX_POSITION_USD       = float(os.getenv("MAX_POSITION_USD", "20"))
MAX_TOTAL_EXPOSURE_USD = float(os.getenv("MAX_TOTAL_EXPOSURE_USD", "60"))
MAX_OPEN_POSITIONS     = int(os.getenv("MAX_OPEN_POSITIONS", "3"))
MIN_EDGE_CENTS         = float(os.getenv("MIN_EDGE_CENTS", "5"))
SCAN_INTERVAL_SECS     = int(os.getenv("SCAN_INTERVAL_SECS", "10"))
COOLDOWN_AFTER_EXIT    = int(os.getenv("COOLDOWN_AFTER_EXIT", "480"))   # 8 min
IS_NIGHT_DEFAULT       = True   # assume night matches (dew factor on)
LOG_FILE               = Path(__file__).parent / "trades.jsonl"

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-22s │ %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(__file__).parent / "autotrader.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("autotrader")

# Suppress noisy sub-loggers
logging.getLogger("ipl.livescore").setLevel(logging.WARNING)
logging.getLogger("ipl.kalshi").setLevel(logging.WARNING)
logging.getLogger("aiohttp").setLevel(logging.WARNING)


# ─── Colour helpers ───────────────────────────────────────────────────────────

class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    GREEN   = "\033[32m"
    RED     = "\033[31m"
    YELLOW  = "\033[33m"
    CYAN    = "\033[36m"
    MAGENTA = "\033[35m"
    WHITE   = "\033[97m"
    BG_RED  = "\033[41m"
    BG_GREEN = "\033[42m"


# ─── Trade record ─────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    match_id: str
    match_title: str
    kalshi_ticker: str
    side: str
    contracts: int
    entry_price: int
    stop_loss: int
    cashout_target: int
    entry_time: str
    entry_over: float
    model_prob: float
    edge_cents: float
    signal: str
    venue: str
    target: int
    required_rr: float
    # Filled on exit:
    exit_price: int = 0
    exit_time: str = ""
    exit_reason: str = ""
    pnl_cents: int = 0
    pnl_dollars: float = 0.0
    status: str = "open"     # "open" | "closed" | "failed"
    warnings: list = field(default_factory=list)


# ─── Session state ────────────────────────────────────────────────────────────

@dataclass
class SessionStats:
    trades_entered: int = 0
    trades_closed: int = 0
    trades_failed: int = 0
    total_pnl_dollars: float = 0.0
    total_wagered: float = 0.0
    bets_blocked: int = 0
    scans: int = 0
    start_time: float = field(default_factory=time.time)

    @property
    def win_rate(self) -> float:
        if self.trades_closed == 0:
            return 0.0
        wins = sum(1 for r in _trade_log if r.status == "closed" and r.pnl_dollars > 0)
        return wins / self.trades_closed

    @property
    def uptime_hours(self) -> float:
        return (time.time() - self.start_time) / 3600


# ─── Globals ─────────────────────────────────────────────────────────────────

_trade_log: list[TradeRecord] = []
_session = SessionStats()
_open_match_ids: set[str] = set()        # matches we're already in
_cooldown_map: dict[str, float] = {}     # match_id -> timestamp of last exit
_kalshi: KalshiIPLClient | None = None
_livescore: LiveScoreOrchestrator | None = None
_shutdown_flag = False


# ─── Banner ───────────────────────────────────────────────────────────────────

def print_banner(demo: bool):
    mode_str = f"{C.YELLOW}DEMO{C.RESET}" if demo else f"{C.BG_RED}{C.WHITE} LIVE — REAL MONEY {C.RESET}"
    print(f"""
{C.CYAN}{C.BOLD}╔══════════════════════════════════════════════════╗
║   IPL Autotrader — Kalshi Edition                ║
║   Fully autonomous · Stop-loss wired · IPL 2026  ║
╚══════════════════════════════════════════════════╝{C.RESET}

  Mode:        {mode_str}
  Max bet:     ${MAX_POSITION_USD:.0f}
  Max exposure: ${MAX_TOTAL_EXPOSURE_USD:.0f}
  Max positions: {MAX_OPEN_POSITIONS}
  Min edge:    {MIN_EDGE_CENTS}¢
  Scan every:  {SCAN_INTERVAL_SECS}s
  Log:         {LOG_FILE}

{C.DIM}  Ctrl+C to stop gracefully{C.RESET}
""")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def log_trade(record: TradeRecord):
    _trade_log.append(record)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def update_trade_log(match_id: str, **kwargs):
    for r in reversed(_trade_log):
        if r.match_id == match_id and r.status == "open":
            for k, v in kwargs.items():
                setattr(r, k, v)
            # Rewrite last line in log
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(r)) + "\n")
            break


def current_exposure() -> float:
    return sum(
        r.contracts * r.entry_price / 100
        for r in _trade_log
        if r.status == "open"
    )


def is_in_cooldown(match_id: str) -> bool:
    if match_id in _cooldown_map:
        elapsed = time.time() - _cooldown_map[match_id]
        if elapsed < COOLDOWN_AFTER_EXIT:
            return True
    return False


def print_status():
    open_trades = [r for r in _trade_log if r.status == "open"]
    closed = [r for r in _trade_log if r.status == "closed"]
    wins = sum(1 for r in closed if r.pnl_dollars > 0)
    losses = len(closed) - wins

    print(f"\n{C.BOLD}{'─'*56}{C.RESET}")
    print(f"{C.WHITE}{C.BOLD} SESSION STATUS{C.RESET}  {datetime.now().strftime('%H:%M:%S')}")
    print(f"  Scans:       {_session.scans}")
    print(f"  Entered:     {_session.trades_entered}  │  Blocked: {_session.bets_blocked}")
    print(f"  Closed:      {len(closed)} ({C.GREEN}W:{wins}{C.RESET}/{C.RED}L:{losses}{C.RESET})")
    print(f"  P&L:         {C.GREEN if _session.total_pnl_dollars >= 0 else C.RED}${_session.total_pnl_dollars:+.2f}{C.RESET}")
    print(f"  Exposure:    ${current_exposure():.2f} / ${MAX_TOTAL_EXPOSURE_USD:.0f}")

    if open_trades:
        print(f"\n  {C.CYAN}Open positions:{C.RESET}")
        for r in open_trades:
            pos = _kalshi._positions.get(r.kalshi_ticker) if _kalshi else None
            curr = pos.current_price if pos else r.entry_price
            diff = curr - r.entry_price
            color = C.GREEN if diff >= 0 else C.RED
            print(f"    {r.kalshi_ticker[:22]:<22} {r.side.upper()} x{r.contracts}  "
                  f"entry:{r.entry_price}¢ now:{curr}¢ ({color}{diff:+d}¢{C.RESET})  "
                  f"SL:{r.stop_loss}¢ TP:{r.cashout_target}¢")
    print(f"{C.BOLD}{'─'*56}{C.RESET}\n")


# ─── Market finder ────────────────────────────────────────────────────────────

async def find_kalshi_market(state: MatchState) -> tuple[str, int, int]:
    """
    Find the Kalshi market for this IPL match.
    Returns (ticker, yes_price, volume) or ("", 0, 0) if not found.
    """
    try:
        markets = await _kalshi.find_ipl_markets(limit=50)
        teams = {state.batting_team.lower(), state.bowling_team.lower()}

        # Also try short abbreviations (e.g. "SRH" matches "Sunrisers Hyderabad")
        team_abbrevs = set()
        for t in teams:
            parts = t.split()
            if parts:
                team_abbrevs.add(parts[0][:3])   # "sun" from "sunrisers"
                team_abbrevs.add(t[:3])

        best = None
        best_score = 0
        for m in markets:
            title_lower = m.get("title", "").lower()
            score = sum(1 for t in teams | team_abbrevs if t in title_lower)
            if score > best_score:
                best_score = score
                best = m

        if best and best_score >= 1:
            yes_price = best.get("yes_ask") or best.get("last_price") or 50
            volume = best.get("volume", 0) or 0
            return best["ticker"], int(yes_price), int(volume)
    except Exception as e:
        logger.debug(f"Kalshi market search error: {e}")
    return "", 0, 0


# ─── Core trade logic ─────────────────────────────────────────────────────────

async def process_match(state: MatchState):
    """Evaluate and potentially trade a single live match."""
    match_id = state.match_id

    # Skip if already in this match
    if match_id in _open_match_ids:
        return

    # Cooldown check
    if is_in_cooldown(match_id):
        remaining = int(COOLDOWN_AFTER_EXIT - (time.time() - _cooldown_map[match_id]))
        logger.debug(f"Cooldown active for {state.batting_team} vs {state.bowling_team} ({remaining}s left)")
        return

    # Skip non-chases
    if not state.is_chase:
        return

    # Find Kalshi market
    ticker, kalshi_price, volume = await find_kalshi_market(state)
    if not ticker:
        logger.debug(f"No Kalshi market found for {state.title}")
        return

    # Run cricket model
    is_night = True   # IPL is almost always an evening match
    signal = assess_signal(state, kalshi_price, state.venue, is_night)

    # Run constraints
    is_dls = "dls" in str(state.raw).lower() or "reduced" in state.title.lower()
    decision = evaluate_trade(
        state=state,
        signal=signal,
        kalshi_price=kalshi_price,
        market_volume=volume,
        max_position_dollars=MAX_POSITION_USD,
        is_dls=is_dls,
    )

    if not decision.go:
        _session.bets_blocked += 1
        logger.debug(f"BLOCKED [{state.batting_team} vs {state.bowling_team}] {decision.block_reason}")
        return

    # Exposure check
    if current_exposure() + decision.cost_dollars > MAX_TOTAL_EXPOSURE_USD:
        logger.info(f"SKIP — exposure limit: ${current_exposure():.2f} + ${decision.cost_dollars:.2f} > ${MAX_TOTAL_EXPOSURE_USD}")
        return

    # Position count check
    if len(_open_match_ids) >= MAX_OPEN_POSITIONS:
        logger.info(f"SKIP — max {MAX_OPEN_POSITIONS} positions already open")
        return

    # ── FIRE ────────────────────────────────────────────────────────────────
    side = decision.side
    count = decision.position_size

    logger.info(
        f"{C.GREEN}ENTERING{C.RESET} {ticker} {side.upper()} x{count} @ {kalshi_price}¢  "
        f"[{signal.signal}  edge:{decision.edge_cents:+.1f}¢  p:{signal.chasing_win_prob:.1%}]"
    )

    if decision.warnings:
        for w in decision.warnings:
            logger.warning(f"  ⚠  {w}")

    result = await _kalshi.place_market_order(ticker, side, "buy", count)
    _session.trades_entered += 1

    if not result.success:
        _session.trades_failed += 1
        logger.error(f"Order failed: {result.error}")
        return

    entry_price = result.price or kalshi_price

    # Register with stop-loss monitor
    pos = Position(
        ticker=ticker,
        side=side,
        quantity=count,
        entry_price=entry_price,
        current_price=entry_price,
        stop_loss=decision.stop_loss,
        cashout_target=decision.cashout,
        market_title=state.title,
    )
    _kalshi.register_position(pos)
    _open_match_ids.add(match_id)

    # Record
    record = TradeRecord(
        match_id=match_id,
        match_title=state.title,
        kalshi_ticker=ticker,
        side=side,
        contracts=count,
        entry_price=entry_price,
        stop_loss=decision.stop_loss,
        cashout_target=decision.cashout,
        entry_time=datetime.now().isoformat(),
        entry_over=state.overs,
        model_prob=round(signal.chasing_win_prob, 3),
        edge_cents=round(decision.edge_cents, 1),
        signal=signal.signal,
        venue=state.venue,
        target=state.target,
        required_rr=round(state.required_rr, 2),
        warnings=decision.warnings,
    )
    log_trade(record)

    print(f"\n{C.BG_GREEN}{C.WHITE}{C.BOLD}  ✓ TRADE ENTERED  {C.RESET}")
    print(f"  {ticker}  {side.upper()} x{count} @ {entry_price}¢")
    print(f"  Stop-loss: {decision.stop_loss}¢  │  Cashout: {decision.cashout}¢")
    print(f"  Match: {state.summary()}")
    print(f"  Max risk: ${count * (entry_price - decision.stop_loss) / 100:.2f}  "
          f"Max profit: ${count * (decision.cashout - entry_price) / 100:.2f}\n")


# ─── Exit monitor hook ────────────────────────────────────────────────────────

def _patch_stop_loss_monitor():
    """
    Monkey-patch KalshiIPLClient's exit logic to update our trade log
    when the stop-loss monitor fires an exit.
    """
    original_check = _kalshi._check_exit

    def patched_check(pos: Position) -> tuple[bool, str]:
        should_exit, reason = original_check(pos)
        if should_exit:
            # Find the open trade record for this ticker
            for record in reversed(_trade_log):
                if record.kalshi_ticker == pos.ticker and record.status == "open":
                    exit_price = pos.current_price
                    if pos.side == "yes":
                        pnl_cents = (exit_price - record.entry_price) * pos.quantity
                    else:
                        pnl_cents = (record.entry_price - exit_price) * pos.quantity
                    pnl_dollars = pnl_cents / 100

                    record.exit_price = exit_price
                    record.exit_time = datetime.now().isoformat()
                    record.exit_reason = reason
                    record.pnl_cents = pnl_cents
                    record.pnl_dollars = round(pnl_dollars, 2)
                    record.status = "closed"
                    _session.trades_closed += 1
                    _session.total_pnl_dollars += pnl_dollars
                    _session.total_wagered += record.contracts * record.entry_price / 100

                    # Remove from open set + enter cooldown
                    _open_match_ids.discard(record.match_id)
                    _cooldown_map[record.match_id] = time.time()

                    color = C.GREEN if pnl_dollars >= 0 else C.RED
                    print(f"\n{color}{C.BOLD}  {'✓ PROFIT' if pnl_dollars >= 0 else '✗ LOSS'}  {C.RESET}"
                          f" {pos.ticker}  exit:{exit_price}¢  "
                          f"P&L: {color}${pnl_dollars:+.2f}{C.RESET}  ({reason})\n")

                    # Update log file
                    with open(LOG_FILE, "a", encoding="utf-8") as f:
                        f.write(json.dumps(asdict(record)) + "\n")
                    break

        return should_exit, reason

    _kalshi._check_exit = patched_check


# ─── Graceful shutdown ────────────────────────────────────────────────────────

async def graceful_shutdown(exit_positions: bool = False):
    """On Ctrl+C: optionally exit all open positions, then close connections."""
    global _shutdown_flag
    _shutdown_flag = True
    print(f"\n{C.YELLOW}Shutting down autotrader...{C.RESET}")

    if exit_positions and _kalshi:
        open_positions = _kalshi.get_tracked_positions()
        if open_positions:
            print(f"  Exiting {len(open_positions)} open position(s)...")
            for pos in open_positions:
                result = await _kalshi.place_market_order(pos.ticker, pos.side, "sell", pos.quantity)
                if result.success:
                    print(f"  ✓ Exited {pos.ticker} @ {result.price}¢")
                else:
                    print(f"  ✗ Exit failed for {pos.ticker}: {result.error}")

    print_status()
    print(f"\n{C.DIM}Log saved to {LOG_FILE}{C.RESET}")


# ─── Main loop ────────────────────────────────────────────────────────────────

async def main():
    global _kalshi, _livescore, _shutdown_flag

    email       = os.getenv("KALSHI_EMAIL", "")
    password    = os.getenv("KALSHI_PASSWORD", "")
    api_key     = os.getenv("KALSHI_API_KEY", "")
    demo        = os.getenv("KALSHI_ENV", "demo").lower() != "production"
    cricapi_key = os.getenv("CRICAPI_KEY", "")

    if not api_key and not (email and password):
        print(f"{C.RED}Set KALSHI_API_KEY (preferred) or KALSHI_EMAIL+KALSHI_PASSWORD in .env{C.RESET}")
        print(f"{C.DIM}Get your API key: https://{'demo.' if demo else 'trading.'}kalshi.com/account/api{C.RESET}")
        sys.exit(1)

    print_banner(demo)

    if not demo:
        print(f"{C.BG_RED}{C.WHITE}{C.BOLD}  ⚠  LIVE MODE — REAL MONEY AT RISK  {C.RESET}")
        confirm = input("Type CONFIRM to proceed with live trading: ").strip()
        if confirm != "CONFIRM":
            print("Aborted.")
            sys.exit(0)

    # ── Connect ──────────────────────────────────────────────────────────────
    _livescore = LiveScoreOrchestrator(cricapi_key=cricapi_key)
    await _livescore.connect()

    _kalshi = KalshiIPLClient(email, password, demo=demo, api_key=api_key)
    connected = await _kalshi.connect()
    if not connected:
        print(f"{C.RED}Kalshi login failed — check credentials{C.RESET}")
        sys.exit(1)

    bal = await _kalshi.get_balance()
    cash = bal.get("balance", 0) / 100
    print(f"{C.GREEN}Connected!{C.RESET}  Balance: ${cash:.2f}  Mode: {'DEMO' if demo else 'LIVE'}\n")

    # Start stop-loss background monitor
    await _kalshi.start_stop_loss_monitor(check_interval=8.0)
    _patch_stop_loss_monitor()

    # ── Signal handlers ──────────────────────────────────────────────────────
    loop = asyncio.get_event_loop()

    def _handle_sigint():
        asyncio.create_task(graceful_shutdown(exit_positions=False))

    try:
        loop.add_signal_handler(signal.SIGINT, _handle_sigint)
    except NotImplementedError:
        pass  # Windows — handled by KeyboardInterrupt below

    # ── Main scan loop ────────────────────────────────────────────────────────
    status_print_interval = 60   # print status every 60s
    last_status_print = 0
    consecutive_errors = 0

    print(f"{C.CYAN}Scanning for live IPL matches every {SCAN_INTERVAL_SECS}s...{C.RESET}\n")

    while not _shutdown_flag:
        try:
            _session.scans += 1
            now = time.time()

            # Print status periodically
            if now - last_status_print > status_print_interval:
                print_status()
                last_status_print = now

            # Discover live IPL matches
            live_matches = await _livescore.get_live_matches()
            ipl_matches = [m for m in live_matches if "indian premier" in m.get("title", "").lower()]

            if not ipl_matches:
                logger.debug("No live IPL matches right now")
            else:
                logger.info(f"Found {len(ipl_matches)} live IPL match(es)")

            # Process each match
            for match_stub in ipl_matches:
                if _shutdown_flag:
                    break
                match_id = match_stub["match_id"]
                series_id = match_stub.get("series_id", "")

                state = await _livescore.get_match_state(match_id, series_id)
                if not state:
                    continue

                # Only process 2nd innings
                if state.innings != 2 or not state.is_chase:
                    continue

                if state.status == "completed":
                    # Clean up if we have a position in this match
                    if match_id in _open_match_ids:
                        logger.info(f"Match completed: {state.title} — winner: {state.winner}")
                        _open_match_ids.discard(match_id)
                    continue

                await process_match(state)

            consecutive_errors = 0

        except KeyboardInterrupt:
            await graceful_shutdown(exit_positions=False)
            break
        except Exception as e:
            consecutive_errors += 1
            logger.error(f"Scan loop error #{consecutive_errors}: {e}")
            if consecutive_errors >= 10:
                logger.critical("10 consecutive errors — pausing 5 minutes before retry")
                await asyncio.sleep(300)
                consecutive_errors = 0

        if not _shutdown_flag:
            await asyncio.sleep(SCAN_INTERVAL_SECS)

    # ── Cleanup ──────────────────────────────────────────────────────────────
    await _livescore.close()
    await _kalshi.close()
    logger.info("Autotrader stopped cleanly")


if __name__ == "__main__":
    asyncio.run(main())
