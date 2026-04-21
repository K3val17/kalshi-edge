"""
Kalshi IPL MCP Server

Exposes tools to Claude Desktop for:
  - Live IPL match scores and state
  - Win probability (chasing team model)
  - Kalshi market discovery for IPL matches
  - Trade entry with stop-loss / cashout wiring
  - Position monitoring and exit management
  - Claude AI advisor for match analysis
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, Optional

import mcp.server.stdio
import mcp.types as types
from mcp.server import Server

from .kalshi_client import KalshiIPLClient, Position
from .scrapers.livescore import LiveScoreOrchestrator
from .cricket_model import assess_signal, get_venue_profile, BettingStrategy
from .tools.advisor import get_claude_advice, get_underpriced_signal

logger = logging.getLogger("ipl.mcp")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(message)s",
    datefmt="%H:%M:%S",
)

# ─── Global singletons ────────────────────────────────────────────────────────

server = Server("kalshi-ipl")
kalshi: Optional[KalshiIPLClient] = None
livescore: Optional[LiveScoreOrchestrator] = None
strategy: BettingStrategy = BettingStrategy()

# In-memory match cache: match_id -> {state, kalshi_ticker, series_id}
active_matches: dict[str, dict] = {}


# ─── Tool definitions ──────────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    tools = [
        types.Tool(
            name="ipl_live_matches",
            description="Fetch all currently live IPL matches from Cricbuzz/ESPNcricinfo. Returns match IDs, scores, teams, and match status.",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        types.Tool(
            name="ipl_match_state",
            description="Get detailed live state for a specific IPL match: score, overs, required rate, recent balls, batting/bowling lineups.",
            inputSchema={
                "type": "object",
                "properties": {
                    "match_id": {"type": "string", "description": "Cricbuzz match ID"},
                    "series_id": {"type": "string", "description": "ESPN series ID (optional, for fallback)"},
                },
                "required": ["match_id"],
            },
        ),
        types.Tool(
            name="ipl_win_probability",
            description=(
                "Calculate chasing team win probability using the IPL model. "
                "Accounts for required run rate, wickets in hand, venue dew factor, pitch character, and recent momentum. "
                "Returns signal (strong_buy/buy/hold/sell/strong_sell), edge vs Kalshi price, stop-loss and cashout levels."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "match_id": {"type": "string", "description": "Cricbuzz match ID"},
                    "kalshi_ticker": {"type": "string", "description": "Kalshi market ticker for this match (e.g. CRICKET-IPL-...)"},
                    "is_night_match": {"type": "boolean", "description": "True if played under lights (default true, dew factor applies)", "default": True},
                },
                "required": ["match_id"],
            },
        ),
        types.Tool(
            name="kalshi_find_ipl_markets",
            description="Search Kalshi for open IPL / cricket markets. Returns tickers, current YES/NO prices, volume, and market titles.",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max markets to return (default 30)", "default": 30},
                },
                "required": [],
            },
        ),
        types.Tool(
            name="kalshi_market_detail",
            description="Get full detail for a specific Kalshi market: orderbook, recent trades, current price, volume.",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Kalshi market ticker"},
                },
                "required": ["ticker"],
            },
        ),
        types.Tool(
            name="kalshi_enter_trade",
            description=(
                "Enter a Kalshi position. Automatically registers stop-loss and cashout targets. "
                "For IPL chasing team bets: buys YES if chaser is favoured, NO if setter is favoured. "
                "DEMO mode safe by default — set live=true to use real money."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Kalshi market ticker"},
                    "side": {"type": "string", "enum": ["yes", "no"], "description": "Which side to buy"},
                    "count": {"type": "integer", "description": "Number of contracts (each contract is $1 max payout)"},
                    "order_type": {"type": "string", "enum": ["market", "limit"], "default": "market"},
                    "limit_price": {"type": "integer", "description": "Price in cents for limit orders (1-99)"},
                    "stop_loss_cents": {"type": "integer", "description": "Sell if price drops this many cents from entry (default 10)"},
                    "cashout_cents": {"type": "integer", "description": "Sell if price rises this many cents from entry (default 8)"},
                    "match_id": {"type": "string", "description": "Attach this trade to a match for auto-monitoring (optional)"},
                },
                "required": ["ticker", "side", "count"],
            },
        ),
        types.Tool(
            name="kalshi_exit_trade",
            description="Immediately exit (sell) a Kalshi position by ticker. Uses market order for fastest execution.",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Kalshi market ticker to exit"},
                    "count": {"type": "integer", "description": "Contracts to sell (omit for full position)"},
                },
                "required": ["ticker"],
            },
        ),
        types.Tool(
            name="kalshi_positions",
            description="View all tracked IPL positions with current prices, unrealised P&L, stop-loss and cashout levels.",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        types.Tool(
            name="kalshi_balance",
            description="Check Kalshi account balance and total portfolio value.",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        types.Tool(
            name="kalshi_cancel_all_orders",
            description="Cancel all resting (unfilled) limit orders on Kalshi.",
            inputSchema={"type": "object", "properties": {}, "required": []},
        ),
        types.Tool(
            name="ipl_full_analysis",
            description=(
                "Run a complete IPL match analysis: fetch live score, calculate win probability, "
                "find matching Kalshi market, and return a full trade recommendation with entry/exit plan. "
                "This is the one-stop tool for a quick betting decision."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "match_id": {"type": "string", "description": "Cricbuzz match ID (use ipl_live_matches to find this)"},
                    "series_id": {"type": "string", "description": "ESPN series ID (optional fallback)"},
                    "is_night_match": {"type": "boolean", "default": True},
                },
                "required": ["match_id"],
            },
        ),
        types.Tool(
            name="ipl_underpriced_signal",
            description=(
                "Find underpriced teams: runs the quant model + Claude together to identify when "
                "Kalshi's price is lower than it should be. Best used in overs 2-8 of a chase when "
                "there's still enough variance for a good entry price. Returns blended probability, "
                "edge in cents, and exact entry/exit levels."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "match_id": {"type": "string"},
                    "series_id": {"type": "string"},
                    "kalshi_ticker": {"type": "string", "description": "Kalshi ticker for this match"},
                    "is_night_match": {"type": "boolean", "default": True},
                    "extra_context": {"type": "string", "description": "Player news, pitch info, team changes, etc."},
                },
                "required": ["match_id"],
            },
        ),
        types.Tool(
            name="ipl_claude_advisor",
            description=(
                "Ask Claude (AI) for a second opinion on a specific IPL betting situation. "
                "Combines model output with Claude's cricket knowledge to give sharp, opinionated advice. "
                "Requires ANTHROPIC_API_KEY in .env."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "match_id": {"type": "string"},
                    "series_id": {"type": "string"},
                    "kalshi_ticker": {"type": "string"},
                    "is_night_match": {"type": "boolean", "default": True},
                    "extra_context": {"type": "string", "description": "Any extra info you want to feed in (e.g. 'Bumrah is injured', 'Rohit on 80')"},
                },
                "required": ["match_id"],
            },
        ),
        types.Tool(
            name="ipl_set_stop_loss",
            description="Update stop-loss and cashout targets for an existing tracked position.",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "stop_loss": {"type": "integer", "description": "New stop-loss price in cents"},
                    "cashout": {"type": "integer", "description": "New cashout target in cents"},
                },
                "required": ["ticker"],
            },
        ),
    ]
    return tools


# ─── Tool call handler ─────────────────────────────────────────────────────────

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    try:
        result = await _dispatch(name, arguments)
        return [types.TextContent(type="text", text=json.dumps(result, indent=2, default=str))]
    except Exception as e:
        logger.error(f"Tool {name} error: {e}", exc_info=True)
        return [types.TextContent(type="text", text=json.dumps({"error": str(e), "tool": name}))]


async def _dispatch(name: str, args: dict) -> Any:

    # ── ipl_live_matches ──────────────────────────────────────────────────
    if name == "ipl_live_matches":
        matches = await livescore.get_live_matches()
        if not matches:
            return {"matches": [], "message": "No live IPL matches found right now. IPL season runs April-May."}
        return {"matches": matches, "count": len(matches)}

    # ── ipl_match_state ───────────────────────────────────────────────────
    elif name == "ipl_match_state":
        match_id = args["match_id"]
        series_id = args.get("series_id", "")
        state = await livescore.get_match_state(match_id, series_id)
        if not state:
            return {"error": f"Could not fetch match state for {match_id}. Check match ID."}
        return {
            "match_id": match_id,
            "title": state.title,
            "venue": state.venue,
            "status": state.status,
            "innings": state.innings,
            "batting_team": state.batting_team,
            "bowling_team": state.bowling_team,
            "score": f"{state.runs}/{state.wickets}",
            "overs": state.overs,
            "current_rr": round(state.current_rr, 2),
            "target": state.target,
            "required_runs": state.required_runs,
            "required_rr": round(state.required_rr, 2),
            "balls_remaining": state.balls_remaining,
            "wickets_remaining": state.wickets_remaining,
            "recent_balls": state.recent_balls,
            "batsmen": {
                "striker": f"{state.batting.batsman1_name} {state.batting.batsman1_runs}({state.batting.batsman1_balls})",
                "non_striker": f"{state.batting.batsman2_name} {state.batting.batsman2_runs}({state.batting.batsman2_balls})",
            },
            "bowler": f"{state.bowling.bowler_name} {state.bowling.bowler_wickets}/{state.bowling.bowler_runs} ({state.bowling.bowler_overs}ov)",
            "summary": state.summary(),
            "source": state.source,
            "fetched_at": time.strftime("%H:%M:%S", time.localtime(state.fetched_at)),
        }

    # ── ipl_win_probability ───────────────────────────────────────────────
    elif name == "ipl_win_probability":
        match_id = args["match_id"]
        series_id = args.get("series_id", "")
        kalshi_ticker = args.get("kalshi_ticker", "")
        is_night = args.get("is_night_match", True)

        state = await livescore.get_match_state(match_id, series_id)
        if not state:
            return {"error": f"Cannot fetch match state for {match_id}"}
        if not state.is_chase:
            return {
                "message": "Match is in first innings — model applies to 2nd innings chase only.",
                "innings": state.innings,
                "score": state.summary(),
            }

        # Get Kalshi price if ticker provided
        kalshi_price = 50  # default neutral
        if kalshi_ticker and kalshi:
            try:
                market = await kalshi.get_market(kalshi_ticker)
                kalshi_price = market.get("yes_ask") or market.get("last_price") or 50
            except Exception:
                pass

        result = assess_signal(state, kalshi_price, state.venue, is_night)

        return {
            "match": state.summary(),
            "chasing_team": state.batting_team,
            "model_win_probability": f"{result.chasing_win_prob:.1%}",
            "fair_value_cents": int(result.chasing_win_prob * 100),
            "kalshi_price_cents": kalshi_price,
            "edge_cents": round(result.edge_vs_kalshi, 1),
            "signal": result.signal,
            "confidence": result.confidence,
            "suggested_action": result.suggested_action,
            "stop_loss_at": result.stop_loss_price,
            "cashout_at": result.cashout_price,
            "reasoning": result.reasoning,
            "key_stats": {
                "overs": state.overs,
                "score": f"{state.runs}/{state.wickets}",
                "required_rr": round(state.required_rr, 2),
                "current_rr": round(state.current_rr, 2),
                "wickets_remaining": state.wickets_remaining,
                "balls_remaining": state.balls_remaining,
                "venue": state.venue,
            },
        }

    # ── kalshi_find_ipl_markets ───────────────────────────────────────────
    elif name == "kalshi_find_ipl_markets":
        _require_kalshi()
        limit = args.get("limit", 30)
        markets = await kalshi.find_ipl_markets(limit=limit)
        formatted = []
        for m in markets:
            yes_price = m.get("yes_ask") or m.get("last_price") or "?"
            no_price = (100 - yes_price) if isinstance(yes_price, int) else "?"
            formatted.append({
                "ticker": m.get("ticker"),
                "title": m.get("title", ""),
                "yes_price": yes_price,
                "no_price": no_price,
                "volume": m.get("volume", 0),
                "open_interest": m.get("open_interest", 0),
                "close_time": m.get("close_time", ""),
            })
        return {"markets": formatted, "count": len(formatted)}

    # ── kalshi_market_detail ──────────────────────────────────────────────
    elif name == "kalshi_market_detail":
        _require_kalshi()
        ticker = args["ticker"]
        market, orderbook = await asyncio.gather(
            kalshi.get_market(ticker),
            kalshi.get_orderbook(ticker, depth=5),
        )
        yes_price = market.get("yes_ask") or market.get("last_price") or 0
        bids = orderbook.get("yes", {}).get("bids", orderbook.get("bids", []))[:5]
        asks = orderbook.get("yes", {}).get("asks", orderbook.get("asks", []))[:5]
        spread = (asks[0][0] - bids[0][0]) if bids and asks else 0
        return {
            "ticker": ticker,
            "title": market.get("title", ""),
            "yes_price": yes_price,
            "no_price": 100 - yes_price,
            "volume": market.get("volume", 0),
            "volume_24h": market.get("volume_24h", 0),
            "open_interest": market.get("open_interest", 0),
            "spread_cents": spread,
            "orderbook": {
                "asks": asks,
                "bids": bids,
            },
        }

    # ── kalshi_enter_trade ────────────────────────────────────────────────
    elif name == "kalshi_enter_trade":
        _require_kalshi()
        ticker = args["ticker"]
        side = args["side"]
        count = args["count"]
        order_type = args.get("order_type", "market")
        limit_price = args.get("limit_price")
        sl_offset = args.get("stop_loss_cents", 10)
        tp_offset = args.get("cashout_cents", 8)
        match_id = args.get("match_id", "")

        # Get current price for position registration
        market = await kalshi.get_market(ticker)
        current_price = market.get("yes_ask") or market.get("last_price") or 50
        if side == "no":
            current_price = 100 - current_price

        if order_type == "limit" and limit_price:
            result = await kalshi.place_limit_order(ticker, side, "buy", limit_price, count)
            entry_price = limit_price
        else:
            result = await kalshi.place_market_order(ticker, side, "buy", count)
            entry_price = result.price or current_price

        if not result.success:
            return {"success": False, "error": result.error, "ticker": ticker}

        # Register stop-loss
        pos = Position(
            ticker=ticker,
            side=side,
            quantity=count,
            entry_price=entry_price,
            current_price=entry_price,
            stop_loss=max(2, entry_price - sl_offset),
            cashout_target=min(98, entry_price + tp_offset),
            market_title=market.get("title", ""),
        )
        kalshi.register_position(pos)

        # Link to match if provided
        if match_id:
            active_matches[match_id] = active_matches.get(match_id, {})
            active_matches[match_id]["kalshi_ticker"] = ticker

        return {
            "success": True,
            "order_id": result.order_id,
            "ticker": ticker,
            "side": side,
            "count": count,
            "entry_price": entry_price,
            "stop_loss": pos.stop_loss,
            "cashout_target": pos.cashout_target,
            "max_risk_dollars": round(count * sl_offset / 100, 2),
            "max_profit_dollars": round(count * tp_offset / 100, 2),
            "latency_ms": round(result.latency_ms, 1),
            "note": "Stop-loss monitor is running in background.",
        }

    # ── kalshi_exit_trade ─────────────────────────────────────────────────
    elif name == "kalshi_exit_trade":
        _require_kalshi()
        ticker = args["ticker"]
        pos = kalshi._positions.get(ticker)
        count = args.get("count") or (pos.quantity if pos else 1)

        side = pos.side if pos else "yes"
        result = await kalshi.place_market_order(ticker, side, "sell", count)
        if result.success:
            pnl = ""
            if pos:
                pnl_cents = (result.price - pos.entry_price) * count if side == "yes" else (pos.entry_price - result.price) * count
                pnl = f"${pnl_cents / 100:+.2f}"
                kalshi.deregister_position(ticker)
            return {
                "success": True,
                "ticker": ticker,
                "exit_price": result.price,
                "count": count,
                "pnl": pnl,
                "latency_ms": round(result.latency_ms, 1),
            }
        return {"success": False, "error": result.error}

    # ── kalshi_positions ──────────────────────────────────────────────────
    elif name == "kalshi_positions":
        _require_kalshi()
        positions = kalshi.get_tracked_positions()
        if not positions:
            return {"positions": [], "message": "No tracked positions. Use kalshi_enter_trade to open one."}
        out = []
        for p in positions:
            out.append({
                "ticker": p.ticker,
                "title": p.market_title,
                "side": p.side,
                "quantity": p.quantity,
                "entry_price": p.entry_price,
                "current_price": p.current_price,
                "stop_loss": p.stop_loss,
                "cashout_target": p.cashout_target,
                "unrealised_pnl": f"${p.unrealised_pnl_dollars:+.2f}",
            })
        return {"positions": out, "count": len(out)}

    # ── kalshi_balance ────────────────────────────────────────────────────
    elif name == "kalshi_balance":
        _require_kalshi()
        bal = await kalshi.get_balance()
        cash = bal.get("balance", 0) / 100
        port = bal.get("portfolio_value", 0) / 100
        return {
            "cash_available": f"${cash:.2f}",
            "portfolio_value": f"${port:.2f}",
            "total": f"${cash + port:.2f}",
            "mode": "DEMO" if kalshi.demo else "LIVE",
        }

    # ── kalshi_cancel_all_orders ──────────────────────────────────────────
    elif name == "kalshi_cancel_all_orders":
        _require_kalshi()
        orders = await kalshi.get_orders(status="resting")
        cancelled = 0
        failed = 0
        for o in orders:
            ok = await kalshi.cancel_order(o["order_id"])
            if ok:
                cancelled += 1
            else:
                failed += 1
        return {"cancelled": cancelled, "failed": failed, "total_found": len(orders)}

    # ── ipl_full_analysis ─────────────────────────────────────────────────
    elif name == "ipl_full_analysis":
        match_id = args["match_id"]
        series_id = args.get("series_id", "")
        is_night = args.get("is_night_match", True)

        state = await livescore.get_match_state(match_id, series_id)
        if not state:
            return {"error": f"Cannot fetch state for match {match_id}"}

        # Find matching Kalshi market
        kalshi_markets = []
        kalshi_ticker = ""
        kalshi_price = 50
        if kalshi:
            try:
                all_markets = await kalshi.find_ipl_markets(limit=50)
                # Fuzzy match on team names
                teams = [state.batting_team.lower(), state.bowling_team.lower()]
                for m in all_markets:
                    title_lower = m.get("title", "").lower()
                    if any(t in title_lower for t in teams if len(t) >= 2):
                        kalshi_markets.append(m)
                        if not kalshi_ticker:
                            kalshi_ticker = m.get("ticker", "")
                            kalshi_price = m.get("yes_ask") or m.get("last_price") or 50
            except Exception as e:
                logger.debug(f"Kalshi market lookup: {e}")

        # Win probability
        signal_result = None
        if state.is_chase:
            signal_result = assess_signal(state, kalshi_price, state.venue, is_night)

        output = {
            "live_score": state.summary(),
            "match_details": {
                "title": state.title,
                "venue": state.venue,
                "innings": state.innings,
                "batting_team": state.batting_team,
                "bowling_team": state.bowling_team,
                "score": f"{state.runs}/{state.wickets} ({state.overs:.1f} ov)",
                "target": state.target if state.innings == 2 else "TBD",
                "required_rr": round(state.required_rr, 2) if state.is_chase else None,
                "current_rr": round(state.current_rr, 2),
                "wickets_remaining": state.wickets_remaining,
                "balls_remaining": state.balls_remaining,
                "recent_balls": state.recent_balls,
            },
            "kalshi_markets_found": [
                {"ticker": m.get("ticker"), "title": m.get("title", ""), "yes": m.get("yes_ask"), "volume": m.get("volume", 0)}
                for m in kalshi_markets[:5]
            ],
        }

        if signal_result:
            output["trade_signal"] = {
                "chasing_team": state.batting_team,
                "model_win_prob": f"{signal_result.chasing_win_prob:.1%}",
                "fair_value": f"{int(signal_result.chasing_win_prob * 100)}¢",
                "kalshi_price": f"{kalshi_price}¢",
                "edge": f"{signal_result.edge_vs_kalshi:+.1f}¢",
                "signal": signal_result.signal,
                "confidence": signal_result.confidence,
                "action": signal_result.suggested_action,
                "stop_loss": f"{signal_result.stop_loss_price}¢",
                "cashout": f"{signal_result.cashout_price}¢",
                "reasoning": signal_result.reasoning,
            }
        elif state.innings == 1:
            output["note"] = "First innings in progress — no chase signal yet. Come back in 2nd innings."

        return output

    # ── ipl_underpriced_signal ────────────────────────────────────────────
    elif name == "ipl_underpriced_signal":
        match_id = args["match_id"]
        series_id = args.get("series_id", "")
        kalshi_ticker = args.get("kalshi_ticker", "")
        is_night = args.get("is_night_match", True)
        extra = args.get("extra_context", "")

        state = await livescore.get_match_state(match_id, series_id)
        if not state:
            return {"error": f"Cannot fetch match state for {match_id}"}
        if not state.is_chase:
            return {"message": "First innings in progress — underpriced signal only works during chase.", "score": state.summary()}

        kalshi_price = 50
        if kalshi_ticker and kalshi:
            try:
                market = await kalshi.get_market(kalshi_ticker)
                kalshi_price = market.get("yes_ask") or market.get("last_price") or 50
            except Exception:
                pass

        # Get quant signal
        from .cricket_model import assess_signal
        quant = assess_signal(state, kalshi_price, state.venue, is_night)

        # Blend with Claude
        blended = await get_underpriced_signal(
            match_summary=state.summary(),
            kalshi_price=kalshi_price,
            quant_prob=quant.chasing_win_prob,
            quant_signal=quant.signal,
            required_rr=state.required_rr,
            wickets_remaining=state.wickets_remaining,
            recent_balls=state.recent_balls,
            extra_context=extra,
        )

        return {
            "match": state.summary(),
            "over": state.overs,
            "score": f"{state.runs}/{state.wickets}",
            "kalshi_price": f"{kalshi_price}¢",
            "quant_model": {
                "prob": f"{quant.chasing_win_prob:.1%}",
                "signal": quant.signal,
                "fair_value": f"{int(quant.chasing_win_prob * 100)}¢",
            },
            "claude_model": {
                "prob": f"{blended['claude_prob']:.1%}" if blended.get("claude_prob") else "unavailable",
            },
            "blended": {
                "prob": f"{blended['blended_prob']:.1%}",
                "fair_value": f"{int(blended['blended_prob'] * 100)}¢",
                "edge": f"{blended['edge_cents']:+d}¢",
                "signal": blended["blended_signal"],
                "models_agree": blended["model_agreement"],
            },
            "trade": {
                "action": blended["action"],
                "stop_loss": f"{blended['stop_loss']}¢",
                "cashout": f"{blended['cashout']}¢",
            },
            "reasoning": blended.get("reasoning", quant.reasoning),
            "risk_factors": blended.get("risk_factors", []),
        }

    # ── ipl_claude_advisor ────────────────────────────────────────────────
    elif name == "ipl_claude_advisor":
        match_id = args["match_id"]
        series_id = args.get("series_id", "")
        kalshi_ticker = args.get("kalshi_ticker", "")
        is_night = args.get("is_night_match", True)
        extra = args.get("extra_context", "")

        state = await livescore.get_match_state(match_id, series_id)
        if not state:
            return {"error": f"Cannot fetch match state for {match_id}"}

        kalshi_price = 50
        if kalshi_ticker and kalshi:
            try:
                market = await kalshi.get_market(kalshi_ticker)
                kalshi_price = market.get("yes_ask") or market.get("last_price") or 50
            except Exception:
                pass

        if not state.is_chase:
            return {
                "message": "First innings still in progress. Advisor most useful in 2nd innings.",
                "score": state.summary(),
            }

        result = assess_signal(state, kalshi_price, state.venue, is_night)
        advice = await get_claude_advice(
            match_summary=state.summary(),
            win_prob=result.chasing_win_prob,
            kalshi_price=kalshi_price,
            edge=result.edge_vs_kalshi,
            signal=result.signal,
            reasoning=result.reasoning,
            extra_context=extra,
        )
        return {
            "match": state.summary(),
            "model_signal": result.signal,
            "model_edge": f"{result.edge_vs_kalshi:+.1f}¢",
            "claude_advice": advice,
        }

    # ── ipl_set_stop_loss ─────────────────────────────────────────────────
    elif name == "ipl_set_stop_loss":
        _require_kalshi()
        ticker = args["ticker"]
        pos = kalshi._positions.get(ticker)
        if not pos:
            return {"error": f"No tracked position for {ticker}"}
        if "stop_loss" in args:
            pos.stop_loss = args["stop_loss"]
        if "cashout" in args:
            pos.cashout_target = args["cashout"]
        return {
            "updated": True,
            "ticker": ticker,
            "new_stop_loss": pos.stop_loss,
            "new_cashout": pos.cashout_target,
        }

    else:
        return {"error": f"Unknown tool: {name}"}


def _require_kalshi():
    if not kalshi:
        raise RuntimeError("Kalshi client not connected. Check KALSHI_EMAIL and KALSHI_PASSWORD in .env")


# ─── Resources ────────────────────────────────────────────────────────────────

@server.list_resources()
async def list_resources() -> list[types.Resource]:
    return [
        types.Resource(
            uri="kalshi-ipl://status",
            name="Server Status",
            description="Connection status for Kalshi and live score feeds",
            mimeType="application/json",
        ),
        types.Resource(
            uri="kalshi-ipl://positions",
            name="Active Positions",
            description="Currently tracked IPL positions with P&L",
            mimeType="application/json",
        ),
    ]


@server.read_resource()
async def read_resource(uri: str) -> str:
    if uri == "kalshi-ipl://status":
        return json.dumps({
            "kalshi_connected": kalshi is not None and bool(kalshi._token),
            "kalshi_mode": ("DEMO" if kalshi.demo else "LIVE") if kalshi else "not connected",
            "livescore_connected": livescore is not None,
            "tracked_positions": len(kalshi._positions) if kalshi else 0,
            "active_matches": len(active_matches),
        })
    elif uri == "kalshi-ipl://positions":
        if not kalshi:
            return json.dumps([])
        positions = [
            {
                "ticker": p.ticker,
                "side": p.side,
                "quantity": p.quantity,
                "entry_price": p.entry_price,
                "current_price": p.current_price,
                "pnl": f"${p.unrealised_pnl_dollars:+.2f}",
            }
            for p in kalshi.get_tracked_positions()
        ]
        return json.dumps(positions)
    return json.dumps({"error": "unknown resource"})


# ─── Startup / teardown ────────────────────────────────────────────────────────

async def main():
    global kalshi, livescore

    from dotenv import load_dotenv
    load_dotenv()

    email = os.getenv("KALSHI_EMAIL", "")
    password = os.getenv("KALSHI_PASSWORD", "")
    demo = os.getenv("KALSHI_ENV", "demo").lower() != "production"
    cricapi_key = os.getenv("CRICAPI_KEY", "")

    # Live score setup (always available)
    livescore = LiveScoreOrchestrator(cricapi_key=cricapi_key)
    await livescore.connect()
    logger.info("Live score feeds connected")

    # Kalshi setup (optional — read-only tools work without it)
    api_key = os.getenv("KALSHI_API_KEY", "")
    if api_key or (email and password):
        kalshi = KalshiIPLClient(email, password, demo=demo, api_key=api_key)
        connected = await kalshi.connect()
        if connected:
            await kalshi.start_stop_loss_monitor(check_interval=8.0)
            logger.info(f"Kalshi connected ({'DEMO' if demo else 'LIVE'})")
        else:
            logger.warning("Kalshi connection failed — trading tools unavailable")
            kalshi = None
    else:
        logger.warning("No Kalshi credentials — trading tools unavailable (live score still works)")

    logger.info("Kalshi IPL MCP server ready")

    try:
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        logger.info("Shutting down...")
        if kalshi:
            await kalshi.close()
        if livescore:
            await livescore.close()


if __name__ == "__main__":
    asyncio.run(main())
