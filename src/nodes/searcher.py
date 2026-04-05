"""Searcher node – executes queries via the Tavily Search API."""

import logging
import time

from tavily import TavilyClient

from src.config import TAVILY_API_KEY, SEARCH_RESULTS_PER_QUERY
from src.retry import with_retry
from src.state import AgentState, SearchResult

logger = logging.getLogger(__name__)

_client = TavilyClient(api_key=TAVILY_API_KEY)


def searcher_node(state: AgentState) -> dict:
    """Run each query through Tavily and collect results."""
    all_results: list[SearchResult] = list(state.search_results)
    seen_urls = {r.url for r in all_results}
    new_completed = list(state.completed_queries)

    @with_retry(max_retries=2, base_delay=1.0)
    def _search_single(query: str):
        return _client.search(
            query=query,
            search_depth="advanced",
            max_results=SEARCH_RESULTS_PER_QUERY,
        )

    for query in state.search_queries:
        logger.info("Searching: %s", query)
        try:
            response = _search_single(query)
            for item in response.get("results", []):
                url = item.get("url", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                all_results.append(SearchResult(
                    query=query,
                    title=item.get("title", ""),
                    url=url,
                    content=item.get("content", ""),
                    score=item.get("score", 0.0),
                ))
        except Exception:
            logger.exception("Search failed for query: %s", query)

        new_completed.append(query)
        time.sleep(0.5)  # rate-limit courtesy

    logger.info("Searcher collected %d total results (%d new)",
                len(all_results), len(all_results) - len(state.search_results))

    return {
        "search_results": all_results,
        "completed_queries": new_completed,
        "search_queries": [],  # consumed
    }
