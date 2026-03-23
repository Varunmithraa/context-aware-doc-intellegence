"""
Simple in-memory LRU-style cache for repeated queries.

Design decision: We use an OrderedDict to evict the oldest entry when capacity
is reached. Cache key = (query, doc_id, top_k) to be safe across documents.
For production, replace this with Redis.
"""

from collections import OrderedDict
from typing import Any, Optional
from app.utils.logger import logger

# Maximum number of cached responses
CACHE_MAX_SIZE = 100


class QueryCache:
    def __init__(self, max_size: int = CACHE_MAX_SIZE):
        self._cache: OrderedDict = OrderedDict()
        self._max_size = max_size

    def _make_key(self, query: str, doc_id: str, top_k: int) -> str:
        return f"{doc_id}::{top_k}::{query.strip().lower()}"

    def get(self, query: str, doc_id: str, top_k: int) -> Optional[Any]:
        key = self._make_key(query, doc_id, top_k)
        if key in self._cache:
            # Move to end to mark as recently used
            self._cache.move_to_end(key)
            logger.info(f"Cache HIT for query: '{query[:50]}...'")
            return self._cache[key]
        return None

    def set(self, query: str, doc_id: str, top_k: int, value: Any) -> None:
        key = self._make_key(query, doc_id, top_k)
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self._max_size:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
            logger.info("Cache evicted oldest entry (capacity reached)")

    def clear(self) -> None:
        self._cache.clear()
        logger.info("Cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


# Global cache instance shared across requests
query_cache = QueryCache()
