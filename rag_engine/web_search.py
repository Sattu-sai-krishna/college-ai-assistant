"""
rag_engine/web_search.py — Web search fallback using Google Custom Search API
or free DuckDuckGo search when the RAG engine doesn't have enough information.

Provides clickable links and structured results for the frontend.
"""
import os
import re
import json
import urllib.request
import urllib.parse
import urllib.error
from typing import Optional


def _search_ddg_html(query: str, num_results: int = 5) -> list[dict]:
    """
    Search DuckDuckGo HTML Lite engine for live web search results.
    """
    try:
        import requests
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://html.duckduckgo.com/",
        }
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers=headers,
            timeout=7,
        )
        if resp.status_code == 200:
            import re
            from urllib.parse import unquote
            results = []
            links = re.findall(r'<a class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
            snippets = re.findall(r'<a class="result__snippet"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
            for i, (raw_href, raw_title) in enumerate(links[:num_results]):
                clean_title = re.sub(r'<[^>]+>', '', raw_title).strip()
                if "uddg=" in raw_href:
                    actual_url = unquote(raw_href.split("uddg=")[1].split("&")[0])
                else:
                    actual_url = raw_href
                snippet = ""
                if i < len(snippets):
                    snippet = re.sub(r'<[^>]+>', '', snippets[i]).strip()
                if actual_url.startswith("http") and "duckduckgo.com" not in actual_url:
                    results.append({"title": clean_title, "url": actual_url, "snippet": snippet})
            return results
    except Exception as e:
        print(f"[WARN] DDG HTML search failed: {e}")
    return []


# ─────────────────────────────────────────────────────────────────
# DuckDuckGo Instant Answer API (free, no key needed)
# ─────────────────────────────────────────────────────────────────
_DDG_API = "https://api.duckduckgo.com/"


def _search_ddg(query: str, num_results: int = 5) -> list[dict]:
    """
    Search DuckDuckGo using HTML lite first, then Instant Answer API.
    """
    html_results = _search_ddg_html(query, num_results)
    if html_results:
        return html_results

    try:
        params = urllib.parse.urlencode({
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
        })
        url = f"{_DDG_API}?{params}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "CollegeAIAssistant/2.0"
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            content = resp.read().decode("utf-8").strip()
            if not content or not content.startswith("{"):
                return []
            data = json.loads(content)

        results = []

        # Abstract (main result)
        if data.get("AbstractText") and data.get("AbstractURL"):
            results.append({
                "title": data.get("AbstractSource", "Result"),
                "url": data["AbstractURL"],
                "snippet": data["AbstractText"][:300],
            })

        # Related topics
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and topic.get("FirstURL"):
                results.append({
                    "title": topic.get("Text", "")[:80],
                    "url": topic["FirstURL"],
                    "snippet": topic.get("Text", "")[:200],
                })

        return results[:num_results]

    except Exception as e:
        print(f"[WARN] DuckDuckGo search failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────────
# Google Search via scraping (fallback, no API key)
# ─────────────────────────────────────────────────────────────────
def _search_google_scrape(query: str, num_results: int = 5) -> list[dict]:
    """
    Lightweight Google search by scraping the search results page.
    Returns list of {title, url, snippet}.
    """
    try:
        encoded = urllib.parse.quote_plus(query)
        url = f"https://www.google.com/search?q={encoded}&num={num_results}"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        })
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        results = []
        # Simple regex to extract links and titles from Google results
        # Look for <a href="/url?q=..."> patterns
        pattern = r'<a[^>]+href="/url\?q=([^&"]+)[^"]*"[^>]*>(.*?)</a>'
        matches = re.findall(pattern, html, re.DOTALL)

        for link, title_html in matches[:num_results]:
            link = urllib.parse.unquote(link)
            # Clean HTML from title
            title = re.sub(r"<[^>]+>", "", title_html).strip()
            if title and link.startswith("http") and "google.com" not in link:
                results.append({
                    "title": title[:100],
                    "url": link,
                    "snippet": "",
                })

        return results[:num_results]

    except Exception as e:
        print(f"[WARN] Google scrape search failed: {e}")
        return []


# ─────────────────────────────────────────────────────────────────
# TEC-specific search (always includes official sources)
# ─────────────────────────────────────────────────────────────────
_TEC_LINKS = {
    "website": {
        "title": "🌐 TEC Official Website",
        "url": "http://www.thangavelu.edu.in",
        "snippet": "Visit the official Thangavelu Engineering College website for the latest updates.",
    },
    "email_admin": {
        "title": "📧 Email (Admin)",
        "url": "mailto:admin@thangavelu.edu.in",
        "snippet": "Contact the college administration: admin@thangavelu.edu.in",
    },
    "email_admission": {
        "title": "📧 Email (Admissions)",
        "url": "mailto:admission@thangavelu.edu.in",
        "snippet": "For admission queries: admission@thangavelu.edu.in",
    },
    "phone": {
        "title": "📞 Phone",
        "url": "tel:+914429521952",
        "snippet": "Call: 044-2952 1952 | +91 98411 14834",
    },
    "careers360": {
        "title": "📊 TEC on Careers360",
        "url": "https://www.careers360.com/colleges/thangavelu-engineering-college-chennai",
        "snippet": "View reviews, rankings and placement data on Careers360.",
    },
    "collegedunia": {
        "title": "📊 TEC on CollegeDunia",
        "url": "https://collegedunia.com/college/27507-thangavelu-engineering-college-tec-chennai",
        "snippet": "Fees, admissions and more on CollegeDunia.",
    },
    "maps": {
        "title": "📍 Location on Google Maps",
        "url": "https://www.google.com/maps/place/Thangavelu+Engineering+College",
        "snippet": "View TEC location: Karapakkam, OMR, Chennai - 600097",
    },
}


def get_tec_quick_links(question: str) -> list[dict]:
    """
    Return relevant TEC quick links based on the question.
    """
    q = question.lower()
    links = []

    # Always include official website
    links.append(_TEC_LINKS["website"])

    # Context-specific links
    if any(kw in q for kw in ["admission", "apply", "join", "enroll", "entrance"]):
        links.append(_TEC_LINKS["email_admission"])
    if any(kw in q for kw in ["contact", "phone", "call", "reach", "office"]):
        links.append(_TEC_LINKS["phone"])
        links.append(_TEC_LINKS["email_admin"])
    if any(kw in q for kw in ["email", "mail"]):
        links.append(_TEC_LINKS["email_admin"])
        links.append(_TEC_LINKS["email_admission"])
    if any(kw in q for kw in ["location", "map", "direction", "route", "address", "where"]):
        links.append(_TEC_LINKS["maps"])
    if any(kw in q for kw in ["review", "ranking", "rating", "placement", "package"]):
        links.append(_TEC_LINKS["careers360"])
        links.append(_TEC_LINKS["collegedunia"])
    if any(kw in q for kw in ["fee", "fees", "cost", "tuition"]):
        links.append(_TEC_LINKS["collegedunia"])

    # Deduplicate
    seen = set()
    unique = []
    for link in links:
        if link["url"] not in seen:
            seen.add(link["url"])
            unique.append(link)

    return unique


# ─────────────────────────────────────────────────────────────────
# Main search function
# ─────────────────────────────────────────────────────────────────
def web_search(query: str, include_tec_links: bool = True) -> dict:
    """
    Search the web for information when the RAG engine doesn't have enough data.

    Returns:
        {
            "search_results": [{title, url, snippet}, ...],
            "tec_links": [{title, url, snippet}, ...],
            "search_summary": "formatted markdown summary"
        }
    """
    # Add TEC context to query for better results
    tec_query = f"Thangavelu Engineering College Chennai {query}"

    # Try DuckDuckGo first, then Google scrape as fallback
    results = _search_ddg(tec_query)
    if not results:
        results = _search_google_scrape(tec_query)

    # Get TEC-specific links
    tec_links = get_tec_quick_links(query) if include_tec_links else []

    # Build markdown summary
    summary = _format_search_results(results, tec_links)

    return {
        "search_results": results,
        "tec_links": tec_links,
        "search_summary": summary,
    }


def _format_search_results(results: list[dict], tec_links: list[dict]) -> str:
    """Format search results as markdown for the LLM response."""
    parts = []

    if results:
        parts.append("🔍 **Web Search Results:**\n")
        for i, r in enumerate(results[:5], 1):
            title = r.get("title", "Link")
            url = r.get("url", "")
            snippet = r.get("snippet", "")
            parts.append(f"{i}. [{title}]({url})")
            if snippet:
                parts.append(f"   {snippet[:150]}")
            parts.append("")

    if tec_links:
        parts.append("\n📌 **Quick Links:**\n")
        for link in tec_links:
            title = link.get("title", "Link")
            url = link.get("url", "")
            snippet = link.get("snippet", "")
            parts.append(f"- [{title}]({url})")
            if snippet:
                parts.append(f"  {snippet}")

    return "\n".join(parts)


def format_links_for_response(tec_links: list[dict], search_results: list[dict] = None) -> str:
    """
    Format links as a clean footer to append to AI responses.
    """
    parts = []

    if tec_links:
        parts.append("\n\n---\n📌 **Useful Links:**")
        for link in tec_links[:4]:
            title = link.get("title", "Link")
            url = link.get("url", "")
            if url.startswith("mailto:"):
                email = url.replace("mailto:", "")
                parts.append(f"- {title}: [{email}]({url})")
            elif url.startswith("tel:"):
                phone = link.get("snippet", url.replace("tel:", ""))
                parts.append(f"- {title}: {phone}")
            else:
                parts.append(f"- [{title}]({url})")

    if search_results:
        parts.append("\n🔍 **More Information:**")
        for r in search_results[:3]:
            title = r.get("title", "Link")[:60]
            url = r.get("url", "")
            parts.append(f"- [{title}]({url})")

    return "\n".join(parts)
