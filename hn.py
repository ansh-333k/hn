import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import aiohttp
import nltk
from bs4 import BeautifulSoup
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from openai import AsyncOpenAI

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_MAX_RETRIES = 3
OPENAI_MAX_TOKENS = 250
OPENAI_TEMPERATURE = 0.4
OPENAI_SENTIMENT_MAX_TOKENS = 1500

N_ITEMS = 10
M_COMMENTS = 3
OUTPUT_FILE = "output.txt"

HN_FRONT_PAGE = "https://news.ycombinator.com/"
HN_ITEM_PAGE = "https://news.ycombinator.com/item?id={item_id}"

HTTP_TIMEOUT = aiohttp.ClientTimeout(total=20)
HTTP_MAX_RETRIES = 4
HTTP_RETRY_BACKOFF_BASE = 2.0
MAX_CONCURRENT_HN_REQUESTS = 5
MAX_CONCURRENT_ARTICLE_SCRAPES = 10
MAX_CONCURRENT_OPENAI_CALLS = 5
OPENAI_SENTIMENT_MAX_COMMENTS = 40

SUMMARY_WORD_TARGET = 100
SUMMARY_PROMPT_TEMPLATE = (
    "Summarize the following article in approximately {word_target} words. "
    "Be concise, neutral, and factual.\n\n"
    "Title: {title}\n\n"
    "Article:\n{article_text}"
)

SENTIMENT_PROMPT_TEMPLATE = (
    "Rate the sentiment of each of the following {n} numbered comments on a scale "
    "from -1 (very negative) to 1 (very positive). Respond with ONLY a JSON object "
    "of the form {{\"scores\": [n1, n2, ...]}} containing exactly {n} numbers, in "
    "the same order as the comments.\n\n"
    "Comments:\n{comments_block}"
)

if not OPENAI_API_KEY:
    print("ERROR: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
    sys.exit(1)

try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

NLTK_ANALYZER = SentimentIntensityAnalyzer()


async def fetch_html(session: aiohttp.ClientSession, url: str, semaphore: asyncio.Semaphore) -> Optional[str]:
    async with semaphore:
        for attempt in range(1, HTTP_MAX_RETRIES + 1):
            try:
                async with session.get(url, timeout=HTTP_TIMEOUT) as resp:
                    if resp.status == 429 or resp.status >= 500:
                        retry_after = resp.headers.get("Retry-After")
                        wait = float(retry_after) if retry_after else HTTP_RETRY_BACKOFF_BASE * attempt
                        print(f"GET {url} -> HTTP {resp.status}, retrying in {wait:.1f}s (attempt {attempt}/{HTTP_MAX_RETRIES})")
                        await asyncio.sleep(wait)
                        continue
                    if resp.status != 200:
                        print(f"GET {url} -> HTTP {resp.status}")
                        return None
                    content_type = resp.headers.get("Content-Type", "")
                    if "text" not in content_type:
                        print(f"Skipping non-text content at {url} ({content_type})")
                        return None
                    return await resp.text(errors="ignore")
            except asyncio.TimeoutError:
                print(f"Timeout fetching {url} (attempt {attempt}/{HTTP_MAX_RETRIES})")
            except aiohttp.ClientError as exc:
                print(f"HTTP error fetching {url}: {exc} (attempt {attempt}/{HTTP_MAX_RETRIES})")
            await asyncio.sleep(HTTP_RETRY_BACKOFF_BASE * attempt)
        print(f"Giving up on {url} after {HTTP_MAX_RETRIES} attempts")
        return None


def parse_front_page(html: str, n: int) -> List[dict]:
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.select("tr.athing")[:n]

    items: List[dict] = []
    for rank, row in enumerate(rows, start=1):
        item_id = row.get("id", "")
        title_el = row.select_one("span.titleline > a")
        if not title_el:
            continue
        title = title_el.get_text(strip=True)
        url = title_el.get("href", "")
        if url.startswith("item?id="):
            url = HN_FRONT_PAGE + url

        subtext_row = row.find_next_sibling("tr")
        points, num_comments = None, 0
        if subtext_row:
            score_el = subtext_row.select_one("span.score")
            if score_el:
                digits = re.search(r"\d+", score_el.get_text())
                points = int(digits.group()) if digits else None
            for a in subtext_row.select("a"):
                text = a.get_text(strip=True)
                if "comment" in text:
                    digits = re.search(r"\d+", text)
                    num_comments = int(digits.group()) if digits else 0

        items.append({
            "rank": rank,
            "item_id": item_id,
            "title": title,
            "url": url,
            "points": points,
            "num_comments": num_comments,
            "article_text": None,
            "summary": None,
            "comments": [],
            "top_positive_comments_nltk": [],
            "top_negative_comments_nltk": [],
            "top_positive_comments_openai": [],
            "top_negative_comments_openai": [],
            "error": None,
        })
    return items


def extract_readable_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p) > 40)
    if not text:
        text = soup.get_text(" ", strip=True)
    return text


async def scrape_article(session: aiohttp.ClientSession, item: dict, article_semaphore: asyncio.Semaphore) -> None:
    html = await fetch_html(session, item["url"], article_semaphore)
    if html is None:
        item["error"] = "Failed to fetch article content"
        return
    item["article_text"] = extract_readable_text(html)
    if not item["article_text"].strip():
        item["error"] = "No extractable text content"


def parse_comments(html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    comments = []
    for div in soup.select("div.commtext"):
        text = div.get_text(" ", strip=True)
        if text:
            comments.append(text)
    return comments


async def scrape_comments(session: aiohttp.ClientSession, item: dict, hn_semaphore: asyncio.Semaphore) -> None:
    if not item["item_id"]:
        return
    discussion_url = HN_ITEM_PAGE.format(item_id=item["item_id"])
    html = await fetch_html(session, discussion_url, hn_semaphore)
    item["comments"] = parse_comments(html) if html else []


def rank_comments_nltk(comments: List[str], m: int) -> Tuple[List[str], List[str]]:
    if not comments:
        return [], []
    scored = [(c, NLTK_ANALYZER.polarity_scores(c)["compound"]) for c in comments]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    positive = [c for c, score in scored[:m] if score > 0]
    negative = [c for c, score in sorted(scored, key=lambda p: p[1])[:m] if score < 0]
    return positive, negative


async def rank_comments_openai(client: AsyncOpenAI, item: dict, semaphore: asyncio.Semaphore, m: int) -> None:
    comments = item["comments"][:OPENAI_SENTIMENT_MAX_COMMENTS]
    if not comments:
        return

    n = len(comments)
    comments_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(comments))
    prompt = SENTIMENT_PROMPT_TEMPLATE.format(n=n, comments_block=comments_block)
    max_tokens = min(OPENAI_SENTIMENT_MAX_TOKENS, 200 + n * 12)

    async with semaphore:
        for attempt in range(1, OPENAI_MAX_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content.strip()
                parsed = json.loads(content)
                scores = parsed.get("scores") if isinstance(parsed, dict) else None
                if not isinstance(scores, list) or len(scores) != n:
                    raise ValueError(f"expected {n} scores, got {scores}")

                paired = list(zip(comments, scores))
                paired.sort(key=lambda pair: pair[1], reverse=True)
                item["top_positive_comments_openai"] = [c for c, s in paired[:m] if s > 0]
                item["top_negative_comments_openai"] = [c for c, s in sorted(paired, key=lambda p: p[1])[:m] if s < 0]
                return
            except Exception as exc:
                print(f"OpenAI sentiment call failed for '{item['title']}' (attempt {attempt}/{OPENAI_MAX_RETRIES}): {exc}")
                await asyncio.sleep(2 ** attempt)


async def summarize_item(client: AsyncOpenAI, item: dict, semaphore: asyncio.Semaphore) -> None:
    if not item["article_text"]:
        item["summary"] = "(No content available to summarize.)"
        return

    prompt = SUMMARY_PROMPT_TEMPLATE.format(
        word_target=SUMMARY_WORD_TARGET,
        title=item["title"],
        article_text=item["article_text"],
    )

    async with semaphore:
        for attempt in range(1, OPENAI_MAX_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=OPENAI_MAX_TOKENS,
                    temperature=OPENAI_TEMPERATURE,
                )
                item["summary"] = response.choices[0].message.content.strip()
                return
            except Exception as exc:
                print(f"OpenAI call failed for '{item['title']}' (attempt {attempt}/{OPENAI_MAX_RETRIES}): {exc}")
                await asyncio.sleep(2 ** attempt)

    item["summary"] = "(Summary unavailable: OpenAI API error.)"


async def process_item(
    session: aiohttp.ClientSession,
    client: AsyncOpenAI,
    item: dict,
    hn_sem: asyncio.Semaphore,
    article_sem: asyncio.Semaphore,
    openai_sem: asyncio.Semaphore,
    m: int,
) -> dict:
    await asyncio.gather(
        scrape_article(session, item, article_sem),
        scrape_comments(session, item, hn_sem),
    )

    item["top_positive_comments_nltk"], item["top_negative_comments_nltk"] = rank_comments_nltk(item["comments"], m)

    await asyncio.gather(
        summarize_item(client, item, openai_sem),
        rank_comments_openai(client, item, openai_sem, m),
    )

    print(f"Processed [{item['rank']}] {item['title']}")
    return item


async def run_pipeline(n: int, m: int) -> List[dict]:
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    hn_sem = asyncio.Semaphore(MAX_CONCURRENT_HN_REQUESTS)
    article_sem = asyncio.Semaphore(MAX_CONCURRENT_ARTICLE_SCRAPES)
    openai_sem = asyncio.Semaphore(MAX_CONCURRENT_OPENAI_CALLS)

    async with aiohttp.ClientSession() as session:
        front_page_html = await fetch_html(session, HN_FRONT_PAGE, hn_sem)
        if front_page_html is None:
            raise RuntimeError("Could not fetch Hacker News front page.")

        items = parse_front_page(front_page_html, n)
        if not items:
            raise RuntimeError("No items parsed from the front page.")

        tasks = [process_item(session, client, item, hn_sem, article_sem, openai_sem, m) for item in items]
        results = await asyncio.gather(*tasks)

    return sorted(results, key=lambda it: it["rank"])


def format_report(items: List[dict], m: int) -> str:
    lines = [
        "HACKER NEWS DIGEST",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Items: {len(items)}",
        "=" * 78,
        "",
    ]

    for item in items:
        lines.append(f"[{item['rank']}] {item['title']}")
        lines.append(f"URL: {item['url']}")
        lines.append(f"Points: {item['points'] or 'N/A'} | Comments: {item['num_comments']}")
        lines.append("-" * 78)
        lines.append("SUMMARY:")
        lines.append(item["summary"] or "(no summary)")
        lines.append("")

        lines.append(f"TOP {m} POSITIVE COMMENTS (NLTK VADER):")
        if item["top_positive_comments_nltk"]:
            for i, c in enumerate(item["top_positive_comments_nltk"], start=1):
                lines.append(f"  {i}. {c}")
        else:
            lines.append("  (none found)")
        lines.append("")

        lines.append(f"TOP {m} NEGATIVE COMMENTS (NLTK VADER):")
        if item["top_negative_comments_nltk"]:
            for i, c in enumerate(item["top_negative_comments_nltk"], start=1):
                lines.append(f"  {i}. {c}")
        else:
            lines.append("  (none found)")
        lines.append("")

        lines.append(f"TOP {m} POSITIVE COMMENTS (OpenAI):")
        if item["top_positive_comments_openai"]:
            for i, c in enumerate(item["top_positive_comments_openai"], start=1):
                lines.append(f"  {i}. {c}")
        else:
            lines.append("  (none found)")
        lines.append("")

        lines.append(f"TOP {m} NEGATIVE COMMENTS (OpenAI):")
        if item["top_negative_comments_openai"]:
            for i, c in enumerate(item["top_negative_comments_openai"], start=1):
                lines.append(f"  {i}. {c}")
        else:
            lines.append("  (none found)")

        if item["error"]:
            lines.append(f"\n[warning] {item['error']}")

        lines.append("")
        lines.append("=" * 78)
        lines.append("")

    return "\n".join(lines)


items = asyncio.run(run_pipeline(N_ITEMS, M_COMMENTS))
report = format_report(items, M_COMMENTS)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(report)

print(f"Report written to {OUTPUT_FILE}")
