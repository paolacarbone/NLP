"""A tiny time-limited cache sitting in front of Google Sheets.

Why this exists: a Sheets API read takes roughly half a second to two seconds,
and Google rate-limits reads (about 60 per minute per user). The papers table
would need one read per page load, and the paper detail page needs three. Without
caching the app feels broken and hits the rate limit during review sessions.

Rule: reads go through the cache; every write invalidates the tab it wrote to,
so a user never sees their own edit go missing.
"""

import time
from typing import Any, Callable

from .config import settings

_store: dict[str, tuple[float, Any]] = {}


def get_or_load(key: str, loader: Callable[[], Any], ttl: int | None = None) -> Any:
    """Return the cached value for `key`, calling `loader()` only if stale."""
    ttl = settings.cache_ttl_seconds if ttl is None else ttl
    hit = _store.get(key)
    if hit is not None:
        stored_at, value = hit
        if time.monotonic() - stored_at < ttl:
            return value
    value = loader()
    _store[key] = (time.monotonic(), value)
    return value


def invalidate(key: str) -> None:
    """Drop one entry, e.g. after writing to that tab."""
    _store.pop(key, None)


def invalidate_all() -> None:
    _store.clear()


def stats() -> dict[str, float]:
    """Ages in seconds of everything currently cached (for debugging)."""
    now = time.monotonic()
    return {k: round(now - t, 1) for k, (t, _) in _store.items()}
