"""Firecrawl-backed web search tool."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"


class WebSearchTool:
    """Search the web through Firecrawl's Search API."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        max_results: int = 5,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY")
        self.api_url = api_url or os.getenv(
            "FIRECRAWL_API_URL", DEFAULT_FIRECRAWL_SEARCH_URL
        )
        self.max_results = max(1, min(max_results, 100))
        self.timeout = timeout

    async def search(
        self,
        query: str,
        num: int = 5,
        cx: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search Firecrawl and return normalized title/link/snippet records.

        ``cx`` remains accepted for compatibility with the former Google-based
        implementation, but is intentionally ignored by Firecrawl.
        """
        del cx
        if not query.strip():
            return []
        if not self.api_key:
            logger.warning("FIRECRAWL_API_KEY is not configured")
            return []

        result_count = max(1, min(num, self.max_results))
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {"query": query.strip(), "limit": result_count}

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.api_url, json=payload, headers=headers)
                response.raise_for_status()
                return self._parse_response(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Firecrawl search failed: %s", exc)
            return []

    def _parse_response(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """Normalize both current v2 and legacy Firecrawl search responses."""
        raw_data = data.get("data", [])
        if isinstance(raw_data, dict):
            raw_results = raw_data.get("web", [])
        else:
            # v0/v1 returned the result list directly in ``data``.
            raw_results = raw_data
        if not isinstance(raw_results, list):
            return []

        results: list[dict[str, Any]] = []
        for item in raw_results[: self.max_results]:
            if not isinstance(item, dict):
                continue
            metadata = item.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            title = item.get("title") or metadata.get("title") or ""
            link = item.get("url") or metadata.get("sourceURL") or ""
            snippet = (
                item.get("description")
                or item.get("snippet")
                or metadata.get("description")
                or item.get("markdown")
                or item.get("content")
                or ""
            )
            results.append(
                {
                    "title": str(title),
                    "link": str(link),
                    "snippet": str(snippet)[:1000],
                }
            )
        return results

    def __repr__(self) -> str:
        return "WebSearchTool(engine='firecrawl')"


async def web_search_tool(query: str, num: int = 5, cx: str | None = None) -> list[dict[str, Any]]:
    """使用 Firecrawl 搜索网页并返回标题、链接和摘要。"""
    return await WebSearchTool().search(query, num=num, cx=cx)
