import os
import time
from pathlib import Path
from typing import Any

from langchain_tavily import TavilySearch

_CACHE_TTL_SECONDS = 900
_CACHE: dict[str, tuple[float, list[dict[str, Any]], bool]] = {}
_EXCLUDED_DOMAINS = [
    "reddit.com",
    "quora.com",
    "pinterest.com",
    "facebook.com",
    "youtube.com",
    "instagram.com",
]


def _load_project_environment() -> None:
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.is_file():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line or stripped_line.startswith("#") or "=" not in stripped_line:
            continue
        key, value = stripped_line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_project_environment()


def _offline_fallback() -> list[dict[str, Any]]:
    return [
        {
            "title": "Supplier lead-time planning",
            "content": (
                "Industrial component lead times can vary with production capacity "
                "and component availability; confirm current stock and promised "
                "delivery dates with shortlisted suppliers."
            ),
            "source": "offline_fallback",
        },
        {
            "title": "Pricing and landed-cost planning",
            "content": (
                "Freight costs, customs duties, and tariff changes can affect the "
                "landed cost of industrial components; request itemized shipping "
                "and country-of-origin details in supplier quotes."
            ),
            "source": "offline_fallback",
        },
    ]


def _build_query(item_name: str, delivery_location: str | None) -> str:
    parts = [item_name.strip(), "supply chain pricing tariffs"]
    if delivery_location and delivery_location.strip():
        parts.append(delivery_location.strip())
    query = " ".join(part for part in parts if part)
    return query[:149].rstrip()


def _filter_results(
    results: list[dict[str, Any]],
    min_score: float,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for result in results:
        try:
            score = float(result.get("score", 0.0))
        except (TypeError, ValueError):
            continue
        if score >= min_score:
            filtered.append(result)
    return filtered


def fetch_macro_intel(
    item_name: str,
    delivery_location: str | None = None,
    min_score: float = 0.5,
) -> list[dict]:
    query = _build_query(item_name, delivery_location)
    normalized_query = " ".join(query.casefold().split())
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    now = time.monotonic()

    cached = _CACHE.get(normalized_query)
    if cached is not None:
        cached_at, cached_results, was_fallback = cached
        if now - cached_at < _CACHE_TTL_SECONDS and (not was_fallback or not api_key):
            if was_fallback:
                return [dict(result) for result in cached_results]
            return _filter_results(cached_results, min_score)

    if not api_key:
        fallback = _offline_fallback()
        _CACHE[normalized_query] = (now, fallback, True)
        return [dict(result) for result in fallback]

    try:
        search = TavilySearch(
            topic="news",
            time_range="month",
            max_results=3,
            search_depth="basic",
            include_raw_content=False,
            include_images=False,
            include_answer=False,
            exclude_domains=_EXCLUDED_DOMAINS,
        )
        response = search.invoke({"query": query})
        if response.get("error") is not None:
            raise RuntimeError("Tavily returned an API error.")
        raw_results = response.get("results", [])
        if not isinstance(raw_results, list):
            raise TypeError("Tavily response results must be a list.")
        results = [
            {**result, "source": result.get("source", "tavily")}
            for result in raw_results
            if isinstance(result, dict)
        ]
    except Exception:
        fallback = _offline_fallback()
        _CACHE[normalized_query] = (now, fallback, True)
        return [dict(result) for result in fallback]

    _CACHE[normalized_query] = (now, results, False)
    return _filter_results(results, min_score)
