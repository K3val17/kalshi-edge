"""
Scrapers for external prediction market platforms.

Used to find cross-platform arbitrage opportunities.
Feeds data into the CrossPlatformArbitrageSignal.
"""

import asyncio
import logging
import re
from typing import Optional

import aiohttp
import orjson

logger = logging.getLogger("kalshi.scrapers")


class PolymarketScraper:
    """
    Scrape Polymarket's public API for market prices.
    
    Polymarket uses the CLOB (Central Limit Order Book) API.
    Docs: https://docs.polymarket.com/
    """
    
    BASE_URL = "https://clob.polymarket.com"
    GAMMA_URL = "https://gamma-api.polymarket.com"
    
    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
        self.markets: dict = {}  # slug -> {title, yes_price, volume, ...}
    
    async def connect(self):
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15)
        )
    
    async def close(self):
        if self._session:
            await self._session.close()
    
    async def fetch_markets(self, limit: int = 100) -> list:
        """Fetch active Polymarket markets."""
        try:
            async with self._session.get(
                f"{self.GAMMA_URL}/markets",
                params={"limit": limit, "active": True, "closed": False}
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"Polymarket API returned {resp.status}")
                    return []
                data = orjson.loads(await resp.read())
                
                for market in data:
                    slug = market.get("slug", "")
                    tokens = market.get("tokens", [])
                    
                    yes_price = None
                    for token in tokens:
                        if token.get("outcome", "").lower() == "yes":
                            yes_price = int(float(token.get("price", 0)) * 100)
                            break
                    
                    if yes_price is not None:
                        self.markets[slug] = {
                            "title": market.get("question", ""),
                            "yes_price": yes_price,
                            "volume": market.get("volume", 0),
                            "slug": slug,
                        }
                
                logger.info(f"Fetched {len(self.markets)} Polymarket markets")
                return list(self.markets.values())
        
        except Exception as e:
            logger.error(f"Polymarket fetch error: {e}")
            return []
    
    def find_match(self, kalshi_title: str) -> Optional[dict]:
        """
        Fuzzy match a Kalshi market title to a Polymarket market.
        Returns the Polymarket market data if found.
        """
        kalshi_lower = kalshi_title.lower()
        
        # Extract key terms from Kalshi title
        kalshi_words = set(re.findall(r'\b\w{4,}\b', kalshi_lower))
        
        best_match = None
        best_score = 0
        
        for slug, market in self.markets.items():
            poly_lower = market["title"].lower()
            poly_words = set(re.findall(r'\b\w{4,}\b', poly_lower))
            
            # Jaccard similarity on significant words
            if not kalshi_words or not poly_words:
                continue
            
            overlap = len(kalshi_words & poly_words)
            union = len(kalshi_words | poly_words)
            score = overlap / union if union > 0 else 0
            
            if score > best_score and score > 0.3:  # 30% word overlap threshold
                best_score = score
                best_match = market
        
        return best_match


class MetaculusScraper:
    """
    Scrape Metaculus community predictions.
    These are well-calibrated forecasts useful as "fair value" references.
    """
    
    BASE_URL = "https://www.metaculus.com/api2"
    
    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
        self.questions: dict = {}
    
    async def connect(self):
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15)
        )
    
    async def close(self):
        if self._session:
            await self._session.close()
    
    async def fetch_questions(self, limit: int = 50) -> list:
        """Fetch open binary questions from Metaculus."""
        try:
            async with self._session.get(
                f"{self.BASE_URL}/questions/",
                params={
                    "limit": limit,
                    "status": "open",
                    "type": "binary",
                    "order_by": "-activity",
                }
            ) as resp:
                if resp.status != 200:
                    return []
                data = orjson.loads(await resp.read())
                
                results = data.get("results", [])
                for q in results:
                    community_pred = q.get("community_prediction", {})
                    if isinstance(community_pred, dict):
                        prob = community_pred.get("full", {}).get("q2")
                    else:
                        prob = community_pred
                    
                    if prob is not None:
                        self.questions[q["id"]] = {
                            "title": q.get("title", ""),
                            "yes_price": int(float(prob) * 100),
                            "id": q["id"],
                            "url": q.get("url", ""),
                        }
                
                logger.info(f"Fetched {len(self.questions)} Metaculus questions")
                return list(self.questions.values())
        
        except Exception as e:
            logger.error(f"Metaculus fetch error: {e}")
            return []
    
    def find_match(self, kalshi_title: str) -> Optional[dict]:
        """Fuzzy match against Metaculus questions."""
        kalshi_lower = kalshi_title.lower()
        kalshi_words = set(re.findall(r'\b\w{4,}\b', kalshi_lower))
        
        best_match = None
        best_score = 0
        
        for qid, question in self.questions.items():
            q_lower = question["title"].lower()
            q_words = set(re.findall(r'\b\w{4,}\b', q_lower))
            
            if not kalshi_words or not q_words:
                continue
            
            overlap = len(kalshi_words & q_words)
            union = len(kalshi_words | q_words)
            score = overlap / union if union > 0 else 0
            
            if score > best_score and score > 0.25:
                best_score = score
                best_match = question
        
        return best_match


class NewsHeadlineScraper:
    """
    Scrapes news headlines and estimates their impact on market prices.
    Uses free RSS feeds and news APIs.
    """
    
    # Free RSS feeds for key categories
    RSS_FEEDS = {
        "politics": [
            "https://rss.nytimes.com/services/xml/rss/nyt/Politics.xml",
            "https://feeds.reuters.com/Reuters/PoliticsNews",
        ],
        "economics": [
            "https://rss.nytimes.com/services/xml/rss/nyt/Economy.xml",
            "https://feeds.reuters.com/reuters/businessNews",
        ],
        "finance": [
            "https://feeds.reuters.com/reuters/businessNews",
        ],
        "tech": [
            "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
        ],
        "climate": [
            "https://rss.nytimes.com/services/xml/rss/nyt/Climate.xml",
        ],
    }
    
    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
        self.headlines: list = []
    
    async def connect(self):
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15)
        )
    
    async def close(self):
        if self._session:
            await self._session.close()
    
    async def fetch_headlines(self, category: str = None) -> list:
        """Fetch recent headlines from RSS feeds."""
        import xml.etree.ElementTree as ET
        
        feeds = []
        if category and category in self.RSS_FEEDS:
            feeds = self.RSS_FEEDS[category]
        else:
            for f_list in self.RSS_FEEDS.values():
                feeds.extend(f_list)
        
        headlines = []
        
        for feed_url in feeds:
            try:
                async with self._session.get(feed_url) as resp:
                    if resp.status != 200:
                        continue
                    text = await resp.text()
                    root = ET.fromstring(text)
                    
                    for item in root.findall(".//item")[:20]:
                        title = item.findtext("title", "")
                        desc = item.findtext("description", "")
                        pub_date = item.findtext("pubDate", "")
                        link = item.findtext("link", "")
                        
                        if title:
                            headlines.append({
                                "title": title,
                                "description": desc,
                                "date": pub_date,
                                "link": link,
                                "source": feed_url,
                            })
            except Exception as e:
                logger.debug(f"RSS fetch error for {feed_url}: {e}")
        
        self.headlines = headlines
        logger.info(f"Fetched {len(headlines)} headlines")
        return headlines
    
    def match_headline_to_market(self, market_title: str) -> list:
        """Find headlines relevant to a specific market."""
        market_lower = market_title.lower()
        market_words = set(re.findall(r'\b\w{4,}\b', market_lower))
        
        matches = []
        for headline in self.headlines:
            h_lower = headline["title"].lower()
            h_words = set(re.findall(r'\b\w{4,}\b', h_lower))
            
            overlap = len(market_words & h_words)
            if overlap >= 2:  # At least 2 significant words in common
                matches.append({
                    **headline,
                    "relevance_score": overlap / len(market_words) if market_words else 0
                })
        
        matches.sort(key=lambda x: x["relevance_score"], reverse=True)
        return matches[:5]


class ScraperOrchestrator:
    """
    Coordinates all scrapers and feeds data into the signal engine.
    """
    
    def __init__(self):
        self.polymarket = PolymarketScraper()
        self.metaculus = MetaculusScraper()
        self.news = NewsHeadlineScraper()
    
    async def connect_all(self):
        await asyncio.gather(
            self.polymarket.connect(),
            self.metaculus.connect(),
            self.news.connect(),
        )
    
    async def close_all(self):
        await asyncio.gather(
            self.polymarket.close(),
            self.metaculus.close(),
            self.news.close(),
        )
    
    async def refresh_all(self):
        """Fetch fresh data from all external sources."""
        await asyncio.gather(
            self.polymarket.fetch_markets(limit=200),
            self.metaculus.fetch_questions(limit=100),
            self.news.fetch_headlines(),
            return_exceptions=True,
        )
    
    def find_cross_platform_prices(self, kalshi_title: str) -> dict:
        """
        Find matching prices on other platforms for a Kalshi market.
        Returns {platform_name: price_in_cents}
        """
        prices = {}
        
        poly_match = self.polymarket.find_match(kalshi_title)
        if poly_match:
            prices["polymarket"] = poly_match["yes_price"]
        
        meta_match = self.metaculus.find_match(kalshi_title)
        if meta_match:
            prices["metaculus"] = meta_match["yes_price"]
        
        return prices
