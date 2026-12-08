"""Thin client for Polymarket's public read-only APIs (no auth needed).

Gamma API  -> event / market metadata
CLOB API   -> live order books and price history
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

_session = requests.Session()
_session.headers["User-Agent"] = "cobm-research/0.1"


def _get(url: str, params: dict | None = None, retries: int = 3):
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


@dataclass
class Market:
    slug: str
    question: str
    label: str            # short name (groupItemTitle or question)
    token_id: str         # YES token
    price: float          # last displayed YES price
    volume24h: float
    book_bids: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (price, size)
    book_asks: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    history_t: np.ndarray = field(default_factory=lambda: np.zeros(0))       # unix seconds
    history_p: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def best_bid(self) -> float | None:
        return float(self.book_bids[:, 0].max()) if len(self.book_bids) else None

    @property
    def best_ask(self) -> float | None:
        return float(self.book_asks[:, 0].min()) if len(self.book_asks) else None

    @property
    def mid(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        return self.price


def _parse_market(m: dict) -> Market | None:
    if not m.get("enableOrderBook") or m.get("closed"):
        return None
    try:
        tokens = json.loads(m["clobTokenIds"])
        prices = json.loads(m.get("outcomePrices") or "[0.5]")
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    return Market(
        slug=m.get("slug", ""),
        question=m.get("question", ""),
        label=(m.get("groupItemTitle") or m.get("question") or "")[:40],
        token_id=tokens[0],
        price=float(prices[0]),
        volume24h=float(m.get("volume24hr") or 0.0),
    )


def fetch_event(slug: str) -> dict:
    data = _get(f"{GAMMA}/events", {"slug": slug})
    if not data:
        raise ValueError(f"No Polymarket event with slug {slug!r}")
    return data[0]


def fetch_market(slug: str) -> dict:
    data = _get(f"{GAMMA}/markets", {"slug": slug})
    if not data:
        raise ValueError(f"No Polymarket market with slug {slug!r}")
    return data[0]


def top_events(limit: int = 50) -> list[dict]:
    return _get(f"{GAMMA}/events", {"active": "true", "closed": "false", "order": "volume24hr",
                                    "ascending": "false", "limit": limit})


def auto_pick_event(min_live: int = 3) -> str:
    """Highest-volume mutually-exclusive (negRisk) event with >= min_live contested outcomes."""
    for e in top_events():
        if not e.get("negRisk"):
            continue
        live = [mk for mk in (_parse_market(m) for m in e.get("markets", [])) if mk and 0.03 < mk.price < 0.97]
        if len(live) >= min_live:
            return e["slug"]
    raise RuntimeError("No suitable event found; pass --event explicitly")


def fetch_book(token_id: str) -> tuple[np.ndarray, np.ndarray]:
    b = _get(f"{CLOB}/book", {"token_id": token_id})
    def arr(side):
        rows = [(float(o["price"]), float(o["size"])) for o in b.get(side, [])]
        return np.array(rows, dtype=float).reshape(-1, 2)
    return arr("bids"), arr("asks")


def fetch_history(token_id: str, interval: str = "1w", fidelity: int = 10) -> tuple[np.ndarray, np.ndarray]:
    h = _get(f"{CLOB}/prices-history", {"market": token_id, "interval": interval, "fidelity": fidelity})
    pts = h.get("history", [])
    return (np.array([p["t"] for p in pts], dtype=float), np.array([p["p"] for p in pts], dtype=float))


def load_markets(event_slug: str | None = None, market_slugs: list[str] | None = None,
                 max_markets: int = 8, min_price: float = 0.02, history_interval: str = "1w",
                 history_fidelity: int = 10) -> tuple[dict, list[Market]]:
    """Return (meta, markets) with books + price history filled in.

    meta = {title, slug, neg_risk, n_outcomes_total, omitted_mass}
    """
    if market_slugs:
        raw = [fetch_market(s) for s in market_slugs]
        meta = {"title": " / ".join(m.get("question", s)[:40] for m, s in zip(raw, market_slugs)),
                "slug": "custom", "neg_risk": False}
        markets = [mk for mk in (_parse_market(m) for m in raw) if mk]
        omitted = []
    else:
        ev = fetch_event(event_slug or auto_pick_event())
        meta = {"title": ev.get("title", ""), "slug": ev.get("slug", ""), "neg_risk": bool(ev.get("negRisk"))}
        allm = [mk for mk in (_parse_market(m) for m in ev.get("markets", [])) if mk]
        allm.sort(key=lambda m: m.price, reverse=True)
        markets = [m for m in allm if min_price <= m.price <= 1 - min_price]
        if len(markets) < 2:
            markets = allm

    kept = []
    for m in markets:
        try:
            m.book_bids, m.book_asks = fetch_book(m.token_id)
            m.history_t, m.history_p = fetch_history(m.token_id, history_interval, history_fidelity)
        except requests.HTTPError as exc:      # e.g. book not live yet / delisted outcome
            print(f"    skipping {m.label!r}: {exc.response.status_code if exc.response is not None else exc}")
            continue
        if len(m.book_bids) + len(m.book_asks) > 0 and len(m.history_t) > 10:
            kept.append(m)
        if len(kept) == max_markets:
            break
    markets = kept
    if not market_slugs:
        omitted = [m for m in allm if m not in markets]
    meta["n_outcomes_total"] = len(markets) + len(omitted)
    meta["omitted_mass"] = float(sum(m.price for m in omitted)) if meta["neg_risk"] else 0.0
    meta["fetched_at"] = int(time.time())
    return meta, markets
