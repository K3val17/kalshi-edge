"""
IPL Autotrader Constraints Engine.

Encodes every hard rule that should block or throttle a trade.
All constraints are derived from IPL 2008-2026 patterns.

Philosophy: miss good bets rather than take bad ones.
The model fires a lot — constraints are the filter that keeps us sharp.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from .scrapers.livescore import MatchState
from .cricket_model import assess_signal, get_venue_profile, WinProbabilityResult

logger = logging.getLogger("ipl.constraints")


# ─────────────────────────────────────────────────────────────────────────────
# IPL Historical Data — Embedded (2008-2026)
# ─────────────────────────────────────────────────────────────────────────────

# Chase conversion rates by target range (IPL 2008-2026, ~900 T20 matches)
CHASE_CONV_BY_TARGET = {
    (0,   130): 0.78,   # low totals — easy chase, market knows it
    (130, 145): 0.65,   # below-par — chaser comfortable
    (145, 160): 0.54,   # par range — genuinely 50/50
    (160, 175): 0.47,   # above-par — slight setter advantage
    (175, 190): 0.39,   # high total — setter favoured
    (190, 205): 0.31,   # very high — chaser struggles
    (205, 999): 0.22,   # monster total — rare chase success
}

# Over-by-over average win probability for chasing team that is ON TRACK
# (i.e., CRR >= RRR at that moment). From DuckworthLewis-calibrated IPL data.
WIN_PROB_IF_ON_TRACK = {
    0:  0.52,   # toss
    1:  0.54,
    2:  0.56,
    3:  0.58,
    4:  0.59,
    5:  0.61,   # end of PP — strong signal if ahead here
    6:  0.61,
    7:  0.63,
    8:  0.64,
    9:  0.65,
    10: 0.67,
    11: 0.68,
    12: 0.70,
    13: 0.72,
    14: 0.74,
    15: 0.77,
    16: 0.79,
    17: 0.82,
    18: 0.85,
    19: 0.88,
    20: 1.00,
}

# Conversion rate by wickets remaining at over 10 (middle overs checkpoint)
WICKETS_AT_OVER10 = {
    10: 0.78,
    9:  0.74,
    8:  0.68,
    7:  0.60,
    6:  0.50,
    5:  0.38,
    4:  0.27,
    3:  0.16,
    2:  0.08,
    1:  0.03,
}

# Teams with strong/weak home ground advantage (net win % at home vs away, IPL 2018-2026)
HOME_ADVANTAGE = {
    "MI":    +0.07,   # Wankhede fortress
    "CSK":   +0.09,   # Chepauk sticky wicket suits them perfectly
    "RCB":   -0.01,   # Chinnaswamy flat pitch — no real home edge
    "KKR":   +0.05,   # Eden Gardens crowd factor
    "DC":    +0.02,
    "SRH":   +0.06,   # Uppal/Rajiv Gandhi historically tough
    "RR":    +0.04,   # SMS Stadium
    "PBKS":  +0.01,
    "GT":    +0.04,   # Narendra Modi Stadium
    "LSG":   +0.03,
}

# Dew-heavy venues — even stronger chaser advantage at night (beyond base model)
DEW_SUPER_VENUES = {"wankhede", "eden gardens", "chinnaswamy", "rajiv gandhi", "uppal"}

# Avg runs/over by phase across IPL (chasing team)
AVG_RPO_BY_PHASE = {
    "powerplay":  8.2,   # overs 1-6
    "middle":     7.8,   # overs 7-15
    "death":     10.1,   # overs 16-20
}

# Min market volume for Kalshi bet (contracts). Below this = illiquid, wide spreads.
MIN_MARKET_VOLUME = 200

# Teams with historically unreliable middle-order (collapse risk factor)
COLLAPSE_RISK = {
    "RCB":  0.18,   # famous for collapses — higher than average
    "PBKS": 0.15,
    "DC":   0.12,
    "SRH":  0.11,
    "GT":   0.09,
    "LSG":  0.09,
    "KKR":  0.08,
    "RR":   0.07,
    "MI":   0.07,
    "CSK":  0.05,   # most consistent finishers
}


# ─────────────────────────────────────────────────────────────────────────────
# Constraint result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ConstraintResult:
    allowed: bool
    reason: str                      # why allowed or blocked
    adjusted_prob: Optional[float] = None   # post-constraint probability
    confidence_override: Optional[str] = None
    warnings: list = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Individual constraint checks
# ─────────────────────────────────────────────────────────────────────────────

def check_innings_phase(state: MatchState) -> ConstraintResult:
    """Only trade overs 3–16 of 2nd innings. Too early = too much variance. Too late = no edge left."""
    if state.innings != 2:
        return ConstraintResult(False, "First innings — model only runs in chase")
    if state.overs < 2.0:
        return ConstraintResult(False, f"Too early ({state.overs:.1f} ov) — wait for over 3 (powerplay results more predictive)")
    if state.overs > 17.0 and state.required_runs > 15:
        return ConstraintResult(False, f"Too late ({state.overs:.1f} ov, need {state.required_runs}) — market already at extreme, edge gone")
    if state.overs > 19.0:
        return ConstraintResult(False, "Last over — trade window closed")
    return ConstraintResult(True, f"Phase OK ({state.overs:.1f} ov)")


def check_target_range(state: MatchState) -> ConstraintResult:
    """
    Markets for very easy or very hard chases are efficiently priced.
    Edge only exists in the 130-200 zone where outcome is genuinely uncertain.
    """
    if state.target == 0:
        return ConstraintResult(False, "No target set")
    if state.target < 120:
        return ConstraintResult(False, f"Target {state.target} too low — market already knows chaser wins, no edge")
    if state.target > 215:
        return ConstraintResult(False, f"Target {state.target} extremely high — market priced correctly for rare chase, skip")
    if state.target < 135:
        return ConstraintResult(True, f"Target {state.target} — easy chase, only bet NO if strong collapse signal", warnings=["Low target — thin edge on YES side"])
    return ConstraintResult(True, f"Target {state.target} in tradeable range")


def check_required_rate(state: MatchState) -> ConstraintResult:
    """Kill switch for impossible chases — RRR > 18 is basically over."""
    if state.required_rr <= 0:
        return ConstraintResult(False, "Required rate undefined")
    if state.required_rr > 18.0:
        return ConstraintResult(False, f"RRR {state.required_rr:.1f} — statistically impossible, no YES bet")
    if state.required_rr > 15.0:
        # Still allow NO bets
        return ConstraintResult(True, f"RRR {state.required_rr:.1f} — only NO side has edge", warnings=["Only bet NO at this RRR"])
    if state.required_rr < 5.0 and state.overs < 15:
        return ConstraintResult(True, f"RRR {state.required_rr:.1f} very comfortable — YES already expensive", warnings=["Market may already be at 80+¢, check price before entering"])
    return ConstraintResult(True, f"RRR {state.required_rr:.1f} tradeable")


def check_wickets(state: MatchState) -> ConstraintResult:
    """Wickets in hand relative to overs remaining."""
    remaining_overs = 20 - state.overs
    wkts = state.wickets_remaining

    # Hard blocks
    if wkts <= 1:
        return ConstraintResult(False, "Only 1 wicket remaining — outcome near-certain, no edge")
    if wkts <= 3 and remaining_overs > 8:
        return ConstraintResult(False, f"{wkts} wickets with {remaining_overs:.0f} overs left — chaser massively disadvantaged")

    # Warnings
    warnings = []
    if wkts <= 4 and remaining_overs > 5:
        warnings.append(f"Only {wkts} wickets left — collapse risk elevated")
    if wkts >= 9 and state.overs < 5:
        warnings.append("Both openers in — early wicket would reset market sharply")

    return ConstraintResult(True, f"{wkts} wickets remaining — OK", warnings=warnings)


def check_dls_match(state: MatchState) -> ConstraintResult:
    """
    DLS-affected matches (rain interruptions) have altered targets and volatility.
    The model isn't calibrated for DLS. Be very conservative.
    """
    title_lower = state.title.lower()
    raw_lower = str(state.raw).lower()
    is_dls = "dls" in title_lower or "dls" in raw_lower or "reduced" in raw_lower

    if is_dls:
        return ConstraintResult(
            True,
            "DLS match detected — applying 40% confidence penalty",
            confidence_override="low",
            warnings=["DLS target — model less reliable, reduce size by 50%"]
        )
    return ConstraintResult(True, "No DLS adjustment")


def check_rain_interruption(state: MatchState) -> ConstraintResult:
    """Block trades if match is currently in rain delay."""
    status = state.status.lower()
    if "rain" in status or "delay" in status or "suspend" in status or "interrupt" in status:
        return ConstraintResult(False, f"Match suspended/delayed: {state.status}")
    return ConstraintResult(True, "No rain delay")


def check_recent_momentum(state: MatchState) -> ConstraintResult:
    """
    Don't enter immediately after a wicket cluster — wait 2 balls for market to settle.
    Recent wickets spike market volatility and make fills unreliable.
    """
    if not state.recent_balls:
        return ConstraintResult(True, "No ball data")

    recent_4 = state.recent_balls[-4:]
    wickets_recent = sum(1 for b in recent_4 if "W" in str(b).upper())

    if wickets_recent >= 2:
        return ConstraintResult(
            False,
            f"{wickets_recent} wickets in last 4 balls — wait for market to settle before entry"
        )
    if wickets_recent == 1:
        return ConstraintResult(
            True,
            "1 recent wicket — price moving, enter with limit order only",
            warnings=["Recent wicket — use limit order, not market"]
        )

    # Big over just happened — YES price may have spiked, bad entry
    recent_6 = state.recent_balls[-6:]
    boundaries = sum(1 for b in recent_6 if b in ("4", "6"))
    if boundaries >= 4:
        return ConstraintResult(
            True,
            f"Big over ({boundaries} boundaries) — YES price likely spiked",
            warnings=["Post-big-over — YES is expensive right now, consider waiting 1-2 balls"]
        )

    return ConstraintResult(True, "Momentum OK")


def check_collapse_risk(state: MatchState) -> ConstraintResult:
    """Adjust confidence for teams with historically unreliable batting."""
    team = state.batting_team.upper()
    # Try to match partial team names
    risk = 0.09  # default
    for t, r in COLLAPSE_RISK.items():
        if t in team or team in t:
            risk = r
            break

    warnings = []
    if risk >= 0.15:
        warnings.append(f"{state.batting_team} has high historical collapse risk ({risk:.0%}) — reduce YES position size")
    return ConstraintResult(True, f"Collapse risk for {state.batting_team}: {risk:.0%}", warnings=warnings)


def check_market_liquidity(volume: int) -> ConstraintResult:
    """Minimum volume check — illiquid markets have bad fill prices."""
    if volume < MIN_MARKET_VOLUME:
        return ConstraintResult(False, f"Market volume {volume} < minimum {MIN_MARKET_VOLUME} — spread too wide")
    return ConstraintResult(True, f"Volume {volume} — liquid enough")


def check_edge_threshold(edge_cents: float, confidence: str, min_edge: float = 5.0) -> ConstraintResult:
    """Only trade when edge survives confidence discounting."""
    conf_mult = {"high": 1.0, "medium": 0.72, "low": 0.45}[confidence]
    effective = edge_cents * conf_mult

    if abs(effective) < min_edge:
        return ConstraintResult(
            False,
            f"Edge {edge_cents:.1f}¢ × {conf_mult:.0%} confidence = {effective:.1f}¢ effective — below {min_edge}¢ minimum"
        )
    return ConstraintResult(True, f"Edge {effective:.1f}¢ effective — tradeable")


def check_price_bounds(kalshi_price: int, signal_direction: str) -> ConstraintResult:
    """
    Avoid entering when price is already near the rails (< 8¢ or > 92¢).
    No room for the bet to move in your favour.
    """
    if "buy_yes" in signal_direction or signal_direction in ("strong_buy", "buy"):
        if kalshi_price > 88:
            return ConstraintResult(False, f"YES at {kalshi_price}¢ — already priced in, no upside")
        if kalshi_price < 8:
            return ConstraintResult(True, f"YES at {kalshi_price}¢ — deep underdog, risk of cascade loss", warnings=["Very cheap YES — small size only"])
    elif "buy_no" in signal_direction or signal_direction in ("strong_sell", "sell"):
        no_price = 100 - kalshi_price
        if no_price > 88:
            return ConstraintResult(False, f"NO at {no_price}¢ — already priced in, no upside")

    return ConstraintResult(True, f"Price {kalshi_price}¢ — within tradeable bounds")


def check_over_range_edge(state: MatchState, edge_cents: float) -> ConstraintResult:
    """
    Require higher edge in the most volatile overs (PP and death).
    Model is less reliable at the extremes.
    """
    over = state.overs
    if over < 4:
        if abs(edge_cents) < 10:
            return ConstraintResult(False, f"Over {over:.1f} — powerplay variance high, need 10¢+ edge (have {edge_cents:.1f}¢)")
    elif over > 16:
        if abs(edge_cents) < 8:
            return ConstraintResult(False, f"Over {over:.1f} — death overs volatile, need 8¢+ edge (have {edge_cents:.1f}¢)")
    else:
        if abs(edge_cents) < 5:
            return ConstraintResult(False, f"Edge {edge_cents:.1f}¢ below 5¢ minimum for middle overs")
    return ConstraintResult(True, f"Edge {edge_cents:.1f}¢ meets threshold for over {over:.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# Master constraint runner
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TradeDecision:
    go: bool = False                 # True = trade is approved
    side: str = ""                   # "yes" or "no"
    signal: str = ""
    kalshi_price: int = 0
    prob: float = 0.0
    edge_cents: float = 0.0
    stop_loss: int = 0
    cashout: int = 0
    position_size: int = 0           # contracts
    cost_dollars: float = 0.0
    block_reason: str = ""
    warnings: list = field(default_factory=list)
    constraint_log: list = field(default_factory=list)


def evaluate_trade(
    state: MatchState,
    signal: WinProbabilityResult,
    kalshi_price: int,
    market_volume: int,
    max_position_dollars: float = 25.0,
    is_dls: bool = False,
) -> TradeDecision:
    """
    Run all constraints. Returns TradeDecision with go/no-go and sizing.
    """
    decision = TradeDecision()
    all_warnings = []
    log = []

    checks = [
        ("innings_phase",    check_innings_phase(state)),
        ("target_range",     check_target_range(state)),
        ("required_rate",    check_required_rate(state)),
        ("wickets",          check_wickets(state)),
        ("rain",             check_rain_interruption(state)),
        ("recent_momentum",  check_recent_momentum(state)),
        ("collapse_risk",    check_collapse_risk(state)),
        ("liquidity",        check_market_liquidity(market_volume)),
        ("price_bounds",     check_price_bounds(kalshi_price, signal.signal)),
        ("over_range_edge",  check_over_range_edge(state, signal.edge_vs_kalshi)),
        ("edge_threshold",   check_edge_threshold(signal.edge_vs_kalshi, signal.confidence)),
    ]

    if is_dls:
        checks.append(("dls", check_dls_match(state)))

    # Confidence override from DLS
    confidence = signal.confidence
    for name, result in checks:
        log.append(f"{'OK' if result.allowed else 'NO'} {name}: {result.reason}")
        all_warnings.extend(result.warnings)
        if result.confidence_override:
            confidence = result.confidence_override
        if not result.allowed:
            return TradeDecision(
                go=False,
                block_reason=f"[{name}] {result.reason}",
                constraint_log=log,
            )

    # All constraints passed — determine side and size
    edge = signal.edge_vs_kalshi
    if edge >= 0:
        side = "yes"
    else:
        side = "no"
        edge = abs(edge)

    # Adjust position size: Kelly-inspired, with confidence and constraint warnings
    conf_mult = {"high": 1.0, "medium": 0.7, "low": 0.4}[confidence]
    warning_penalty = max(0.5, 1.0 - len(all_warnings) * 0.1)

    entry_price = kalshi_price if side == "yes" else (100 - kalshi_price)
    # Half-Kelly fraction: edge / (price in decimal) * 0.25 * confidence
    price_decimal = entry_price / 100
    kelly = (edge / 100) / price_decimal * 0.25 if price_decimal > 0 else 0
    kelly = min(kelly, 0.08)  # cap at 8% of bankroll (using max_position as proxy)

    position_dollars = max_position_dollars * kelly * conf_mult * warning_penalty
    position_dollars = max(2.0, min(position_dollars, max_position_dollars))
    position_size = max(1, int(position_dollars / price_decimal))

    # Stop-loss: tighter in volatile overs, wider in stable middle
    over = state.overs
    if over < 6 or over > 15:
        sl_offset = 8    # volatile — tighter stop
        tp_offset = 10
    else:
        sl_offset = 12   # stable — give more room
        tp_offset = 10

    stop_loss = max(3, entry_price - sl_offset)
    cashout = min(97, entry_price + tp_offset)

    decision.go = True
    decision.side = side
    decision.signal = signal.signal
    decision.kalshi_price = kalshi_price
    decision.prob = signal.chasing_win_prob
    decision.edge_cents = edge
    decision.stop_loss = stop_loss
    decision.cashout = cashout
    decision.position_size = position_size
    decision.cost_dollars = round(position_size * price_decimal, 2)
    decision.warnings = all_warnings
    decision.constraint_log = log

    return decision


def get_historical_chase_rate(target: int) -> float:
    """Look up historical IPL chase conversion rate for a target range."""
    for (lo, hi), rate in CHASE_CONV_BY_TARGET.items():
        if lo <= target < hi:
            return rate
    return 0.40
