"""Step 6: reference answers from three sources.

  teacher - typed by the teacher when the exam is created (most reliable)
  api     - Wikipedia's public REST / MediaWiki API (free, no key needed)
  scrape  - web search (DuckDuckGo HTML) + BeautifulSoup scraping of the top pages

Text from the API and from scraping is standardised: cleaned, split into
sentences and the sentences most relevant to the question (by BERT similarity)
are kept, in their original order, up to about `max_words` words.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np
import requests

from app.core.semantic import get_encoder, split_sentences

log = logging.getLogger("haes.reference")
HEADERS = {"User-Agent": "HandwrittenAnswerEvaluator/1.0 (academic project; contact: admin@example.edu)"}
TIMEOUT = 12

STOP_Q = re.compile(r"^(what|why|how|explain|define|describe|discuss|write|state|give|list|briefly|short note on|"
                    r"is|are|does|do|the|a|an|in|of|about|meaning of|difference between)\b\s*", re.I)


@dataclass
class Reference:
    text: str
    source: str            # teacher | api | scrape
    url: str = ""
    title: str = ""


def topic_of(question: str) -> str:
    q = re.sub(r"[?.!]", " ", question).strip()
    prev = None
    while prev != q:
        prev, q = q, STOP_Q.sub("", q).strip()
    q = re.sub(r"\b(with (an )?example(s)?|in detail|briefly)\b", "", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip() or question


def clean_text(t: str) -> str:
    t = re.sub(r"\[\d+\]|\[citation needed\]|\([^)]*listen[^)]*\)", "", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def condense(question: str, text: str, max_words: int = 110) -> str:
    """Keep the sentences that best answer the question, in reading order."""
    sents = [s for s in split_sentences(clean_text(text)) if 6 <= len(s.split()) <= 60]
    if not sents:
        return clean_text(text)[: max_words * 7]
    enc = get_encoder()
    q, S = enc.encode([question])[0], enc.encode(sents)
    score = S @ q + 0.05 * (np.arange(len(sents)) < 3)  # small bonus for lead sentences
    chosen, words = [], 0
    for i in np.argsort(-score):
        if score[i] < 0.15 and chosen:
            break
        if any(float(S[i] @ S[j]) > 0.9 for j in chosen):
            continue
        chosen.append(int(i)); words += len(sents[i].split())
        if words >= max_words:
            break
    return " ".join(sents[i] for i in sorted(chosen))


def from_api(question: str) -> Reference | None:
    """Wikipedia: search for the topic, take the article introduction."""
    topic = topic_of(question)
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", headers=HEADERS, timeout=TIMEOUT, params={
            "action": "query", "list": "search", "srsearch": topic, "srlimit": 3, "format": "json"})
        hits = r.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]
        r = requests.get("https://en.wikipedia.org/w/api.php", headers=HEADERS, timeout=TIMEOUT, params={
            "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "titles": title,
            "format": "json", "redirects": 1})
        pages = r.json().get("query", {}).get("pages", {})
        extract = next(iter(pages.values()), {}).get("extract", "")
        if len(extract) < 40:
            return None
        return Reference(condense(question, extract), "api",
                         f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}", title)
    except Exception as e:  # noqa: BLE001
        log.warning("API reference failed: %s", e)
        return None


def _ddg_links(query: str, n: int = 4) -> list[str]:
    from bs4 import BeautifulSoup

    r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=HEADERS, timeout=TIMEOUT)
    soup = BeautifulSoup(r.text, "html.parser")
    links = []
    for a in soup.select("a.result__a"):
        href = a.get("href", "")
        if "uddg=" in href:
            href = unquote(parse_qs(urlparse(href).query).get("uddg", [""])[0])
        if href.startswith("http") and not any(b in href for b in ("youtube.", "duckduckgo.", ".pdf")):
            links.append(href)
        if len(links) >= n:
            break
    return links


def _page_text(url: str) -> tuple[str, str]:
    from bs4 import BeautifulSoup

    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "table"]):
        tag.decompose()
    paras = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "li"])]
    title = soup.title.get_text(strip=True) if soup.title else url
    return " ".join(p for p in paras if len(p.split()) > 8)[:20000], title


def from_scrape(question: str) -> Reference | None:
    query = topic_of(question)
    try:
        links = _ddg_links(query + " explained")
    except Exception as e:  # noqa: BLE001
        log.warning("search failed: %s", e)
        links = []
    links.append(f"https://en.wikipedia.org/wiki/{quote(query.replace(' ', '_'))}")
    texts, used = [], []
    for url in links[:4]:
        try:
            t, title = _page_text(url)
            if len(t) > 200:
                texts.append(t); used.append((url, title))
        except Exception as e:  # noqa: BLE001
            log.info("skip %s: %s", url, e)
        if len(texts) >= 2:
            break
    if not texts:
        return None
    return Reference(condense(question, " ".join(texts)), "scrape", used[0][0], used[0][1])


def get_reference(question: str, teacher_answer: str | None = None, source: str = "auto") -> Reference | None:
    """source: teacher | api | scrape | auto (teacher -> api -> scrape)."""
    if teacher_answer and teacher_answer.strip() and source in ("auto", "teacher"):
        return Reference(teacher_answer.strip(), "teacher")
    order = {"api": [from_api], "scrape": [from_scrape], "auto": [from_api, from_scrape]}.get(source, [])
    for fn in order:
        ref = fn(question)
        if ref and len(ref.text.split()) >= 8:
            return ref
    return None
