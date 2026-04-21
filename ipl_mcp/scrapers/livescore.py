"""
IPL Live Score Scraper — multi-source with fallback chain.

Priority order:
  1. CricAPI (cricapi.com — 150 free req/day, needs API key)
  2. Cricbuzz HTML scraper (no-key fallback, parses their web scorecard)
  3. Google search snippet scraper (emergency fallback)

Returns a normalised MatchState dataclass regardless of source.

Get a free CricAPI key at: https://cricapi.com (takes 30 seconds, no CC needed)
"""

import asyncio
import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import aiohttp
import orjson

logger = logging.getLogger("ipl.livescore")

# Rotate user agents to avoid scraper detection
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
]

HEADERS = lambda ua=None: {
    "User-Agent": ua or USER_AGENTS[0],
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.google.com/",
}


@dataclass
class BattingState:
    batsman1_name: str = ""
    batsman1_runs: int = 0
    batsman1_balls: int = 0
    batsman2_name: str = ""
    batsman2_runs: int = 0
    batsman2_balls: int = 0
    last_wicket: str = ""


@dataclass
class BowlingState:
    bowler_name: str = ""
    bowler_overs: float = 0.0
    bowler_runs: int = 0
    bowler_wickets: int = 0


@dataclass
class MatchState:
    """Normalised state for a live IPL match — source-agnostic."""
    match_id: str = ""
    title: str = ""                   # e.g. "MI vs CSK, IPL 2025, Match 14"
    venue: str = ""
    status: str = ""                  # "live" | "completed" | "upcoming" | "rain_delay"

    # Innings
    innings: int = 1                  # 1 or 2
    batting_team: str = ""
    bowling_team: str = ""

    # Current innings score
    runs: int = 0
    wickets: int = 0
    overs: float = 0.0                # e.g. 14.3

    # Target / first innings total
    target: int = 0
    first_innings_score: int = 0

    # Required rate
    balls_remaining: int = 0
    required_runs: int = 0
    required_rr: float = 0.0
    current_rr: float = 0.0

    # Recent ball-by-ball
    recent_balls: list = field(default_factory=list)

    # Players
    batting: BattingState = field(default_factory=BattingState)
    bowling: BowlingState = field(default_factory=BowlingState)

    # Result
    winner: str = ""
    win_margin: str = ""

    # Meta
    source: str = ""
    fetched_at: float = field(default_factory=time.time)
    raw: dict = field(default_factory=dict)

    @property
    def total_overs(self) -> int:
        return 20

    @property
    def balls_bowled(self) -> int:
        complete = int(self.overs)
        partial = round((self.overs - complete) * 10)
        return complete * 6 + partial

    @property
    def wickets_remaining(self) -> int:
        return 10 - self.wickets

    @property
    def is_chase(self) -> bool:
        return self.innings == 2 and self.target > 0

    def summary(self) -> str:
        if self.status == "upcoming":
            return f"{self.title} — Not started"
        if self.status == "completed":
            return f"{self.title} — {self.winner} won ({self.win_margin})"
        score = f"{self.batting_team}: {self.runs}/{self.wickets} ({self.overs:.1f} ov)"
        if self.is_chase:
            score += (
                f" | Need {self.required_runs} off "
                f"{self.balls_remaining} balls "
                f"(RRR {self.required_rr:.2f})"
            )
        return score


# ─────────────────────────────────────────────────────────────────────────────
# CricAPI  (primary — clean free API, 150 req/day on free tier)
# Get key at: https://cricapi.com
# ─────────────────────────────────────────────────────────────────────────────

class CricAPIScraper:
    BASE = "https://api.cricapi.com/v1"

    def __init__(self, api_key: str, session: aiohttp.ClientSession):
        self.api_key = api_key
        self.session = session

    async def get_live_ipl_matches(self) -> list[dict]:
        if not self.api_key:
            return []
        try:
            async with self.session.get(
                f"{self.BASE}/currentMatches",
                params={"apikey": self.api_key, "offset": 0},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return []
                data = orjson.loads(await resp.read())
                matches = []
                for m in data.get("data", []):
                    name = m.get("name", "").lower()
                    series = m.get("series_id", "")
                    if "ipl" in name or "indian premier" in name:
                        matches.append({
                            "match_id": m.get("id", ""),
                            "series_id": series,
                            "title": m.get("name", ""),
                            "status": "live" if m.get("matchStarted") and not m.get("matchEnded") else "completed",
                            "venue": m.get("venue", ""),
                            "source": "cricapi",
                        })
                return matches
        except Exception as e:
            logger.debug(f"CricAPI live list error: {e}")
            return []

    async def get_match_state(self, match_id: str) -> Optional[MatchState]:
        if not self.api_key:
            return None
        try:
            async with self.session.get(
                f"{self.BASE}/match_info",
                params={"apikey": self.api_key, "id": match_id},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return None
                data = orjson.loads(await resp.read())
                return self._parse(data.get("data", {}))
        except Exception as e:
            logger.debug(f"CricAPI match {match_id} error: {e}")
            return None

    def _parse(self, d: dict) -> Optional[MatchState]:
        if not d:
            return None
        try:
            state = MatchState(
                match_id=d.get("id", ""),
                title=d.get("name", ""),
                venue=d.get("venue", ""),
                source="cricapi",
                raw=d,
            )

            if d.get("matchEnded"):
                state.status = "completed"
                state.winner = d.get("winner", "")
            elif d.get("matchStarted"):
                state.status = "live"
            else:
                state.status = "upcoming"

            scores = d.get("score", [])
            if len(scores) >= 2:
                state.innings = 2
                first = scores[0]
                second = scores[1]
                state.first_innings_score = first.get("r", 0)
                state.target = state.first_innings_score + 1
                state.runs = second.get("r", 0)
                state.wickets = second.get("w", 0)
                overs_str = str(second.get("o", "0"))
                try:
                    state.overs = float(overs_str)
                except Exception:
                    pass
                state.batting_team = second.get("inning", "").replace(" Inning 1", "").replace(" Inning 2", "")
                state.bowling_team = first.get("inning", "").replace(" Inning 1", "").replace(" Inning 2", "")
                state.required_runs = max(0, state.target - state.runs)
                balls_done = state.balls_bowled
                state.balls_remaining = max(0, 120 - balls_done)
                if state.balls_remaining > 0:
                    state.required_rr = (state.required_runs / state.balls_remaining) * 6
            elif len(scores) == 1:
                state.innings = 1
                first = scores[0]
                state.runs = first.get("r", 0)
                state.wickets = first.get("w", 0)
                overs_str = str(first.get("o", "0"))
                try:
                    state.overs = float(overs_str)
                except Exception:
                    pass
                state.batting_team = first.get("inning", "")

            if state.overs > 0:
                state.current_rr = state.runs / state.overs

            return state
        except Exception as e:
            logger.warning(f"CricAPI parse error: {e}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Cricbuzz HTML scraper  (no-key fallback — parses the matches list page)
# ─────────────────────────────────────────────────────────────────────────────

class CricbuzzHTMLScraper:
    """
    Scrapes Cricbuzz's public HTML scorecard pages.
    Slower than an API but requires no key.
    """
    MATCHES_URL = "https://www.cricbuzz.com/cricket-match/live-scores"

    def __init__(self, session: aiohttp.ClientSession):
        self.session = session
        self._match_urls: dict[str, str] = {}  # match_id -> /live-cricket-scores/...

    async def get_live_ipl_matches(self) -> list[dict]:
        """Scrape the Cricbuzz live scores page to find IPL match links."""
        try:
            import html
            async with self.session.get(
                self.MATCHES_URL,
                headers=HEADERS(USER_AGENTS[2]),  # mobile UA often less blocked
                timeout=aiohttp.ClientTimeout(total=12),
            ) as resp:
                if resp.status != 200:
                    logger.debug(f"Cricbuzz HTML {resp.status}")
                    return []
                text = await resp.text()

            # Find IPL match blocks  — look for links like /live-cricket-scores/NNNNNN/
            matches = []
            # Pattern: /live-cricket-scores/{id}/{slug}
            links = re.findall(r'href="(/live-cricket-scores/(\d+)/[^"]+)"', text)
            seen = set()
            for path, match_id in links:
                if match_id in seen:
                    continue
                seen.add(match_id)

                # Get surrounding text for title
                idx = text.find(path)
                snippet = text[max(0, idx-200):idx+300]

                # Check if IPL related
                snippet_lower = snippet.lower()
                if not any(kw in snippet_lower for kw in ["ipl", "indian premier", "t20", "mi", "csk", "rcb", "kkr", "dc", "srh", "rr", "lsg", "gt", "pbks"]):
                    continue

                # Extract team names from the link slug
                slug = path.split("/")[-1]
                title = slug.replace("-", " ").title()

                self._match_urls[match_id] = path
                matches.append({
                    "match_id": match_id,
                    "series_id": "",
                    "title": title,
                    "status": "live",
                    "venue": "",
                    "source": "cricbuzz_html",
                })

            return matches[:10]
        except Exception as e:
            logger.debug(f"Cricbuzz HTML scrape error: {e}")
            return []

    async def get_match_state(self, match_id: str, path: str = "") -> Optional[MatchState]:
        """Parse a Cricbuzz scorecard page."""
        if not path:
            path = self._match_urls.get(match_id, f"/live-cricket-scores/{match_id}/")
        url = f"https://www.cricbuzz.com{path}"
        try:
            async with self.session.get(
                url,
                headers=HEADERS(USER_AGENTS[1]),
                timeout=aiohttp.ClientTimeout(total=12),
            ) as resp:
                if resp.status != 200:
                    return None
                text = await resp.text()
            return self._parse_scorecard(match_id, text)
        except Exception as e:
            logger.debug(f"Cricbuzz HTML scorecard {match_id} error: {e}")
            return None

    def _parse_scorecard(self, match_id: str, html: str) -> Optional[MatchState]:
        """Extract key fields from Cricbuzz scorecard HTML."""
        try:
            state = MatchState(match_id=match_id, source="cricbuzz_html")

            # ── Page title has the live score in a reliable format ──────────
            # e.g. "IPL | SRH 50/0 (4.4) (Head 15(13) Sharma 34(15)) | Sunrise"
            # or   "IPL | MI vs GT (Match Result: MI won by 6 wkts)"
            title_m = re.search(r'<title[^>]*>([^<]+)</title>', html)
            if title_m:
                raw_title = title_m.group(1).strip()
                state.title = re.sub(r'\s*[-|]\s*Cricbuzz.*$', '', raw_title).strip()
                state.title = re.sub(r'^IPL\s*\|\s*', '', state.title).strip()

            # Extract teams from title (e.g. "SRH vs DC" or "SRH 50/0...")
            teams_m = re.search(r'([A-Z]{2,5})\s+(?:vs|v)\s+([A-Z]{2,5})', raw_title if title_m else html)
            if teams_m:
                state.batting_team = teams_m.group(1)
                state.bowling_team = teams_m.group(2)

            # ── Score from title: "TEAM RR/WW (OV.B)" ──────────────────────
            # Also handles "TEAM1 F1/W1 (OV) & TEAM2 R2/W2 (OV)" for multi-innings display
            score_m = re.search(
                r'([A-Z]{2,5})\s+(\d+)[/&](\d+)\s*\((\d+\.?\d*)\)',
                raw_title if title_m else html
            )
            if score_m:
                team = score_m.group(1)
                state.runs = int(score_m.group(2))
                state.wickets = int(score_m.group(3))
                try:
                    state.overs = float(score_m.group(4))
                except Exception:
                    pass
                state.batting_team = team

            # ── Target from embedded JSON blob ────────────────────────────
            target_m = re.search(r'"target":(\d+)', html)
            if target_m:
                state.target = int(target_m.group(1))
                state.innings = 2
            else:
                # Fallback: DLS target or plain "Target: NN"
                target_m2 = re.search(r'(?:DLS\s+)?[Tt]arget[:\s]+(\d+)', html)
                if target_m2:
                    state.target = int(target_m2.group(1))
                    state.innings = 2

            # ── First innings score: if 2nd innings, target - 1 ─────────
            if state.innings == 2 and state.target > 0:
                state.first_innings_score = state.target - 1
                state.required_runs = max(0, state.target - state.runs)
                balls_done = state.balls_bowled
                state.balls_remaining = max(0, 120 - balls_done)
                if state.balls_remaining > 0:
                    state.required_rr = (state.required_runs / state.balls_remaining) * 6
            else:
                state.innings = 1

            # ── CRR from span ────────────────────────────────────────────
            crr_m = re.search(r'CRR[:\s]*</span><span[^>]*>([\d.]+)', html)
            if crr_m:
                try:
                    state.current_rr = float(crr_m.group(1))
                except Exception:
                    pass
            elif state.overs > 0:
                state.current_rr = state.runs / state.overs

            # ── RRR ───────────────────────────────────────────────────────
            rrr_m = re.search(r'RRR[:\s]*</span><span[^>]*>([\d.]+)', html)
            if rrr_m:
                try:
                    state.required_rr = float(rrr_m.group(1))
                except Exception:
                    pass

            # ── Venue from JSON blob ───────────────────────────────────────
            venue_m = re.search(r'"ground"\s*:\s*"([^"]{5,80})"', html)
            if not venue_m:
                venue_m = re.search(r'"venue"\s*:\s*"([^"]{5,80})"', html)
            if venue_m:
                state.venue = venue_m.group(1)

            # ── Status / result ────────────────────────────────────────────
            result_m = re.search(r'([A-Z]{2,5})\s+won\s+by\s+([^\\"<\n]{3,60})', html)
            if result_m:
                state.status = "completed"
                state.winner = result_m.group(1)
                state.win_margin = result_m.group(2).strip(' "')
            else:
                state.status = "live"

            # Only return if we got a meaningful score
            if state.runs == 0 and state.status != "completed":
                return None

            return state
        except Exception as e:
            logger.warning(f"Cricbuzz HTML parse error: {e}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator — tries sources in order, caches result
# ─────────────────────────────────────────────────────────────────────────────

class LiveScoreOrchestrator:
    CACHE_TTL = 10  # seconds

    def __init__(self, cricapi_key: str = ""):
        self._session: Optional[aiohttp.ClientSession] = None
        self.cricapi_key = cricapi_key
        self._cache: dict[str, tuple[float, MatchState]] = {}
        self._live_matches: list[dict] = []
        self._cricapi: Optional[CricAPIScraper] = None
        self._cricbuzz: Optional[CricbuzzHTMLScraper] = None

    async def connect(self):
        connector = aiohttp.TCPConnector(ssl=False, limit=10)
        self._session = aiohttp.ClientSession(connector=connector)
        self._cricapi = CricAPIScraper(self.cricapi_key, self._session)
        self._cricbuzz = CricbuzzHTMLScraper(self._session)

    async def close(self):
        if self._session:
            await self._session.close()

    async def get_live_matches(self) -> list[dict]:
        """Discover all live IPL matches across sources."""
        # Try CricAPI first (fast, structured)
        if self.cricapi_key:
            matches = await self._cricapi.get_live_ipl_matches()
            if matches:
                self._live_matches = matches
                return matches

        # Fall back to Cricbuzz HTML
        matches = await self._cricbuzz.get_live_ipl_matches()
        self._live_matches = matches
        return matches

    async def get_match_state(self, match_id: str, series_id: str = "") -> Optional[MatchState]:
        now = time.monotonic()
        if match_id in self._cache:
            ts, cached = self._cache[match_id]
            if now - ts < self.CACHE_TTL:
                return cached

        state = None

        # Try CricAPI first
        if self.cricapi_key:
            state = await self._cricapi.get_match_state(match_id)

        # Fall back to Cricbuzz HTML
        if state is None:
            path = self._cricbuzz._match_urls.get(match_id, "")
            state = await self._cricbuzz.get_match_state(match_id, path)

        if state:
            self._cache[match_id] = (now, state)

        return state

    async def get_match_by_teams(self, team1: str, team2: str) -> Optional[MatchState]:
        """Find a live match by team abbreviations (e.g. 'MI', 'CSK')."""
        matches = await self.get_live_matches()
        t1l, t2l = team1.lower(), team2.lower()
        for m in matches:
            title = m.get("title", "").lower()
            if (t1l in title or t2l in title):
                return await self.get_match_state(m["match_id"], m.get("series_id", ""))
        return None

    async def poll_match(
        self,
        match_id: str,
        series_id: str = "",
        interval: float = 10.0,
        max_polls: int = 900,
    ):
        """Async generator — yields MatchState whenever score changes."""
        last_summary = ""
        polls = 0
        while polls < max_polls:
            state = await self.get_match_state(match_id, series_id)
            if state:
                summary = state.summary()
                if summary != last_summary:
                    last_summary = summary
                    yield state
                if state.status == "completed":
                    break
            polls += 1
            await asyncio.sleep(interval)
