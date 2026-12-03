"""Stage 0: High-signal primary event feeds (SEC EDGAR 8-K Atom, FDA Press RSS, targeted news) + Yahoo OHLCV."""
from __future__ import annotations

import hashlib
import re
import time
from typing import Any

import feedparser
import pandas as pd
import requests

SEC_HEADERS = {"User-Agent": "OrcaResearch jwolber@rwth-aachen.de"}
YF_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OrcaEventsPaper/1.0)"}

HIGH_IMPACT_8K_ITEMS = {"4.02", "5.02", "1.05", "4.01", "8.01"}

TARGETED_RSS = {
    "tariff_news": (
        "https://news.google.com/rss/search?"
        "q=Trump+(tariff+OR+tariffs)+(China+OR+Europe+OR+Mexico+OR+Canada+OR+auto+OR+reciprocal)+when:2d"
        "&hl=en-US&gl=US&ceid=US:en"
    ),
    "exec_scandal_news": (
        "https://news.google.com/rss/search?"
        "q=(%22CEO+resigns%22+OR+%22CEO+steps+down%22+OR+%22CEO+fired%22+OR+%22CFO+resigns%22"
        "+OR+%22accounting+restatement%22)+stock+when:2d&hl=en-US&gl=US&ceid=US:en"
    ),
    "short_report_news": (
        "https://news.google.com/rss/search?"
        "q=(%22Hindenburg+Research%22+OR+%22Muddy+Waters%22+OR+%22Fuzzy+Panda%22"
        "+OR+%22Spruce+Point%22)+short+when:3d&hl=en-US&gl=US&ceid=US:en"
    ),
}


def make_event_id(source: str, link: str, title: str) -> str:
    raw = f"{source}|{link.strip()}|{title.strip()}".encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:16]


def load_cik_and_name_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Fetch SEC company_tickers.json -> (cik10 -> ticker, clean_company_name -> ticker)."""
    resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    cik_to_ticker: dict[str, str] = {}
    name_to_ticker: dict[str, str] = {}
    for row in data.values():
        cik = str(row["cik_str"]).zfill(10)
        ticker = str(row["ticker"]).upper().strip()
        if not re.fullmatch(r"[A-Z]{1,5}", ticker):
            continue
        if cik not in cik_to_ticker or len(ticker) < len(cik_to_ticker[cik]):
            cik_to_ticker[cik] = ticker
        cname = re.sub(r"[^a-z0-9 ]", " ", str(row.get("title", "")).lower())
        cname = re.sub(r"\b(inc|corp|corporation|co|ltd|plc|llc|holdings|group|the|nv|sa)\b", " ", cname)
        cname = " ".join(cname.split())
        if len(cname) >= 5 and cname not in name_to_ticker:
            name_to_ticker[cname] = ticker
    return cik_to_ticker, name_to_ticker


def _strip_html(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", text or "").split())


def fetch_edgar_live_8k(cik_to_ticker: dict[str, str], count: int = 40) -> list[dict[str, Any]]:
    """Fetch latest SEC EDGAR 8-K Atom entries, expanding high-impact filing index excerpts."""
    url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count={count}&output=atom"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=15)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
    items: list[dict[str, Any]] = []

    for entry in feed.entries[:count]:
        title = _strip_html(getattr(entry, "title", ""))
        summary = _strip_html(getattr(entry, "summary", ""))
        link = str(getattr(entry, "link", "") or "")
        published = str(getattr(entry, "updated", "") or getattr(entry, "published", "") or "")
        cik_match = re.search(r"\((\d{10})\)", title) or re.search(r"CIK=(\d+)", link, re.I)
        cik = str(cik_match.group(1)).zfill(10) if cik_match else ""
        ticker = cik_to_ticker.get(cik)
        sec_items = re.findall(r"Item\s+(\d+\.\d+)", f"{title} {summary}", re.I)

        excerpt = summary[:1500]
        if link and any(it in HIGH_IMPACT_8K_ITEMS for it in sec_items):
            try:
                r_idx = requests.get(link, headers=SEC_HEADERS, timeout=5)
                if r_idx.ok:
                    excerpt = f"{summary} {_strip_html(r_idx.text[:4096])}"[:2500]
                time.sleep(0.12)
            except Exception:
                pass

        items.append(
            {
                "event_id": make_event_id("sec_8k", link, title),
                "source": "sec_8k",
                "title": title,
                "text": f"{title} {excerpt}".strip(),
                "link": link,
                "published_at": published,
                "ticker": ticker,
                "sec_items": sorted(set(sec_items)),
            }
        )
    return items


def fetch_fda_press_rss() -> list[dict[str, Any]]:
    """Fetch FDA Press Releases RSS feed."""
    url = "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml"
    resp = requests.get(url, headers=YF_HEADERS, timeout=15)
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
    out: list[dict[str, Any]] = []
    for entry in feed.entries[:25]:
        title = _strip_html(getattr(entry, "title", ""))
        summary = _strip_html(getattr(entry, "summary", ""))
        link = str(getattr(entry, "link", "") or "")
        published = str(getattr(entry, "published", "") or getattr(entry, "updated", "") or "")
        out.append(
            {
                "event_id": make_event_id("fda_rss", link, title),
                "source": "fda_rss",
                "title": title,
                "text": f"{title} {summary[:1500]}".strip(),
                "link": link,
                "published_at": published,
                "ticker": None,
                "sec_items": [],
            }
        )
    return out


def fetch_targeted_news_rss() -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Fetch targeted Google News RSS feeds for tariffs, exec scandals, and activist shorts."""
    out: list[dict[str, Any]] = []
    status: dict[str, str] = {}
    for src_name, url in TARGETED_RSS.items():
        try:
            resp = requests.get(url, headers=YF_HEADERS, timeout=12)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            cnt = 0
            for entry in feed.entries[:25]:
                title = _strip_html(getattr(entry, "title", ""))
                summary = _strip_html(getattr(entry, "summary", ""))
                link = str(getattr(entry, "link", "") or "")
                published = str(getattr(entry, "published", "") or "")
                out.append(
                    {
                        "event_id": make_event_id(src_name, link, title),
                        "source": src_name,
                        "title": title,
                        "text": f"{title} {summary[:1000]}".strip(),
                        "link": link,
                        "published_at": published,
                        "ticker": None,
                        "sec_items": [],
                    }
                )
                cnt += 1
            status[src_name] = f"ok ({cnt})"
        except Exception as exc:
            status[src_name] = f"err: {type(exc).__name__}"
    return out, status


def resolve_ticker_from_text(text: str, name_to_ticker: dict[str, str]) -> str | None:
    """Resolve an explicit ticker tag like (NASDAQ: NVDA) or company name from headline text."""
    m = re.search(r"\b(?:NASDAQ|NYSE|AMEX)\s*:\s*([A-Z]{1,5})\b", text or "")
    if m:
        return m.group(1)
    m2 = re.search(r"\(([A-Z]{2,5})\)", text or "")
    if m2 and m2.group(1) not in {"CEO", "CFO", "FDA", "SEC", "DOJ", "USA", "USD", "EUR", "ETF"}:
        return m2.group(1)
    clean = " ".join(re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split())
    for cname, ticker in name_to_ticker.items():
        if len(cname) >= 7 and re.search(rf"\b{re.escape(cname)}\b", clean):
            return ticker
    return None


def fetch_yahoo_ohlcv(ticker: str, rng: str = "3mo") -> pd.DataFrame | None:
    """Fetch daily open/close/volume DataFrame from Yahoo Finance chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={rng}&interval=1d"
    for attempt in range(2):
        try:
            resp = requests.get(url, headers=YF_HEADERS, timeout=12)
            if not resp.ok:
                time.sleep(0.8)
                continue
            res = resp.json()["chart"]["result"][0]
            ts = pd.DatetimeIndex(pd.to_datetime(res["timestamp"], unit="s", utc=True)).tz_localize(None).normalize()
            q = res["indicators"]["quote"][0]
            adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
            close = adj if adj else q["close"]
            df = pd.DataFrame({"open": q["open"], "close": close, "volume": q["volume"]}, index=ts).dropna()
            return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return None


def fetch_eur_usd() -> float:
    df = fetch_yahoo_ohlcv("EURUSD=X", rng="1mo")
    if df is not None and not df.empty:
        return float(df["close"].iloc[-1])
    return 1.08


def fetch_all_live_items() -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Gather raw items from SEC 8-K Atom, FDA Press RSS, and targeted news RSS."""
    items: list[dict[str, Any]] = []
    status: dict[str, str] = {}

    cik_map: dict[str, str] = {}
    name_map: dict[str, str] = {}
    try:
        cik_map, name_map = load_cik_and_name_maps()
        status["sec_tickers"] = f"ok ({len(cik_map)})"
    except Exception as exc:
        status["sec_tickers"] = f"err: {type(exc).__name__}"

    try:
        edgar_items = fetch_edgar_live_8k(cik_map, count=40)
        items.extend(edgar_items)
        status["sec_8k"] = f"ok ({len(edgar_items)})"
    except Exception as exc:
        status["sec_8k"] = f"err: {type(exc).__name__}"

    try:
        fda_items = fetch_fda_press_rss()
        items.extend(fda_items)
        status["fda_rss"] = f"ok ({len(fda_items)})"
    except Exception as exc:
        status["fda_rss"] = f"err: {type(exc).__name__}"

    news_items, news_status = fetch_targeted_news_rss()
    items.extend(news_items)
    status.update(news_status)

    if name_map:
        for it in items:
            if not it.get("ticker") and it.get("source") != "tariff_news":
                it["ticker"] = resolve_ticker_from_text(it.get("title", ""), name_map)

    return items, status
