"""
Claude AI Cricket Advisor — two modes:

1. Quick advice: prompt + match state → sharp opinion paragraph
2. Deep analysis: structured JSON probability estimate from Claude
   Acts as a powerful ML model using Claude's embedded cricket knowledge
   (trained on thousands of IPL match reports, scorecards, and analyses).
"""

import json
import os
import logging
from typing import Optional

logger = logging.getLogger("ipl.advisor")

SYSTEM_PROMPT = """You are a world-class IPL cricket betting analyst with:
- Deep knowledge of every IPL team, player, venue, and season from 2008-2026
- Understanding of pitch/dew/weather effects at each ground
- Expertise in reading match momentum from ball-by-ball data
- Sharp intuition for when market prices are wrong

When asked for a probability estimate, you output ONLY valid JSON.
When asked for advice, you are direct, specific, and confident. No hedging."""

PROBABILITY_PROMPT = """You are an IPL win probability model. Given a live match situation, return ONLY a JSON object (no markdown, no explanation).

Required JSON format:
{{
  "chasing_win_probability": <float 0.0-1.0>,
  "confidence": <"high"|"medium"|"low">,
  "key_factors": [<list of 2-4 strings>],
  "risk_factors": [<list of 1-3 strings that could flip the outcome>],
  "market_edge_assessment": <string: is the Kalshi price fair/cheap/expensive>,
  "recommended_action": <"strong_buy_yes"|"buy_yes"|"hold"|"buy_no"|"strong_buy_no">,
  "stop_loss_cents": <int>,
  "cashout_cents": <int>
}}

Match situation:
{match_summary}

Current Kalshi price for chasing team to win: {kalshi_price}c
My quantitative model estimate: {quant_prob:.1%}
My quantitative signal: {quant_signal}

Additional context: {extra_context}

Think carefully about:
- Historical IPL chase conversion rates at this venue
- Current required run rate ({required_rr:.1f}) vs. what's achievable at this stage
- Wickets in hand ({wickets_remaining} remaining) vs. what's needed
- Whether dew will help the chasing team in later overs
- Recent momentum (last balls: {recent_balls})
- Any player-specific factors (star batsmen in, power hitters to come, etc.)

Return ONLY the JSON object."""

ADVICE_PROMPT = """You are an expert IPL betting advisor. Be sharp, direct, and specific.

Match situation: {match_summary}

My model says:
- Win probability (chasing team): {win_prob:.1%}
- Fair value: {fair_value}c
- Current Kalshi price: {kalshi_price}c
- Edge: {edge:+.1f}c
- Signal: {signal}

Model reasoning:
{reasoning}

Additional context: {extra_context}

Give me a tight 3-4 sentence take:
1. Do you agree with the model signal? Why or why not?
2. What's the ONE biggest risk to this bet?
3. Your exact recommended action (price, size, timing)?"""


async def get_claude_probability(
    match_summary: str,
    kalshi_price: int,
    quant_prob: float,
    quant_signal: str,
    required_rr: float,
    wickets_remaining: int,
    recent_balls: list,
    extra_context: str = "",
) -> Optional[dict]:
    """
    Use Claude as a powerful IPL win probability model.

    Returns structured JSON with probability, confidence, and trade parameters.
    Falls back to None if API unavailable (caller uses quant model instead).
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return None

    try:
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=api_key)

        prompt = PROBABILITY_PROMPT.format(
            match_summary=match_summary,
            kalshi_price=kalshi_price,
            quant_prob=quant_prob,
            quant_signal=quant_signal,
            extra_context=extra_context or "None",
            required_rr=required_rr,
            wickets_remaining=wickets_remaining,
            recent_balls=" ".join(recent_balls[-6:]) if recent_balls else "N/A",
        )

        message = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()
        # Strip markdown code blocks if present
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)

    except json.JSONDecodeError as e:
        logger.warning(f"Claude probability response was not valid JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"Claude probability error: {e}")
        return None


async def get_claude_advice(
    match_summary: str,
    win_prob: float,
    kalshi_price: int,
    edge: float,
    signal: str,
    reasoning: list[str],
    extra_context: str = "",
) -> str:
    """
    Ask Claude for sharp, opinionated commentary on a betting situation.
    Returns a text paragraph.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return "(Claude advisor unavailable — add ANTHROPIC_API_KEY to .env)"

    try:
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=api_key)

        prompt = ADVICE_PROMPT.format(
            match_summary=match_summary,
            win_prob=win_prob,
            fair_value=int(win_prob * 100),
            kalshi_price=kalshi_price,
            edge=edge,
            signal=signal,
            reasoning="\n".join(f"- {r}" for r in reasoning),
            extra_context=extra_context or "None",
        )

        message = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=350,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    except Exception as e:
        logger.error(f"Claude advice error: {e}")
        return f"(Claude error: {e})"


async def get_underpriced_signal(
    match_summary: str,
    kalshi_price: int,
    quant_prob: float,
    quant_signal: str,
    required_rr: float,
    wickets_remaining: int,
    recent_balls: list,
    extra_context: str = "",
) -> dict:
    """
    Combined signal: run both quant model AND Claude model, then blend.

    This is the main entry point for the 'underpriced team' strategy:
    - Quant model gives fast base signal
    - Claude adds IPL domain knowledge and context
    - They're averaged (weighted: Claude 60%, quant 40%)
    - If they disagree strongly, flag for human review
    """
    from .advisor import get_claude_probability

    result = {
        "quant_prob": quant_prob,
        "quant_signal": quant_signal,
        "claude_prob": None,
        "blended_prob": quant_prob,
        "blended_signal": quant_signal,
        "edge_cents": int(quant_prob * 100) - kalshi_price,
        "model_agreement": "quant_only",
        "action": "",
        "stop_loss": max(5, kalshi_price - 10),
        "cashout": min(95, kalshi_price + 8),
        "reasoning": [],
    }

    claude_data = await get_claude_probability(
        match_summary=match_summary,
        kalshi_price=kalshi_price,
        quant_prob=quant_prob,
        quant_signal=quant_signal,
        required_rr=required_rr,
        wickets_remaining=wickets_remaining,
        recent_balls=recent_balls,
        extra_context=extra_context,
    )

    if claude_data and "chasing_win_probability" in claude_data:
        cp = float(claude_data["chasing_win_probability"])
        result["claude_prob"] = cp

        # Blend: Claude 60%, quant 40%
        blended = cp * 0.6 + quant_prob * 0.4
        result["blended_prob"] = blended
        result["edge_cents"] = int(blended * 100) - kalshi_price

        # Agreement check
        quant_direction = 1 if quant_prob > 0.5 else -1
        claude_direction = 1 if cp > 0.5 else -1
        if quant_direction == claude_direction:
            result["model_agreement"] = "both_agree"
        else:
            result["model_agreement"] = "DISAGREEMENT — review manually"

        # Use Claude's structured output
        result["stop_loss"] = claude_data.get("stop_loss_cents", result["stop_loss"])
        result["cashout"] = claude_data.get("cashout_cents", result["cashout"])
        result["reasoning"] = claude_data.get("key_factors", [])
        result["risk_factors"] = claude_data.get("risk_factors", [])
        result["claude_action"] = claude_data.get("recommended_action", "")
        result["market_edge_assessment"] = claude_data.get("market_edge_assessment", "")

        # Final signal from blended prob + edge
        edge = result["edge_cents"]
        conf = claude_data.get("confidence", "medium")
        conf_mult = {"high": 1.0, "medium": 0.75, "low": 0.45}[conf]
        eff_edge = edge * conf_mult

        if eff_edge >= 8:
            result["blended_signal"] = "strong_buy"
        elif eff_edge >= 4:
            result["blended_signal"] = "buy"
        elif eff_edge <= -8:
            result["blended_signal"] = "strong_sell"
        elif eff_edge <= -4:
            result["blended_signal"] = "sell"
        else:
            result["blended_signal"] = "hold"

        edge_sign = "+" if edge >= 0 else ""
        result["action"] = (
            f"Blended model ({int(blended * 100)}¢ fair value vs {kalshi_price}¢ Kalshi, "
            f"edge {edge_sign}{edge}¢). "
            f"Signal: {result['blended_signal'].upper()}. "
            f"Models {'AGREE' if result['model_agreement'] == 'both_agree' else 'DISAGREE — caution'}."
        )

    else:
        # No Claude — use quant only
        edge = result["edge_cents"]
        result["action"] = (
            f"Quant model only ({int(quant_prob * 100)}¢ fair value vs {kalshi_price}¢). "
            f"Edge: {edge:+d}¢. Add ANTHROPIC_API_KEY for Claude-enhanced signal."
        )

    return result
