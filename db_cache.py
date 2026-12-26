"""SQLite TTL-based key-value cache manager supporting JSON and pandas DataFrames."""

from __future__ import annotations

import io
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from config import CACHE_DB_PATH, TTL_DAILY_DATA


class SQLiteCacheManager:
    """Thread-safe local SQLite cache storing serialized DataFrames and JSON values with TTLs."""

    def __init__(self, db_path: Path | str = CACHE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    cache_key   TEXT PRIMARY KEY,
                    data_type   TEXT NOT NULL,
                    payload     TEXT NOT NULL,
                    created_at  REAL NOT NULL,
                    ttl_seconds INTEGER NOT NULL,
                    expires_at  REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kv_cache_expires_at ON kv_cache (expires_at)"
            )
            conn.commit()

    @staticmethod
    def _serialize_dataframe(df: pd.DataFrame) -> str:
        """Serialize a DataFrame (preserving index name, datetime index flag, and data) to JSON."""
        is_dt_index = isinstance(df.index, pd.DatetimeIndex)
        envelope = {
            "index_name": df.index.name,
            "is_datetime_index": is_dt_index,
            "datetime_cols": [
                str(col)
                for col in df.columns
                if pd.api.types.is_datetime64_any_dtype(df[col])
            ],
            "split_json": df.to_json(orient="split", date_format="iso", date_unit="ms"),
        }
        return json.dumps(envelope, ensure_ascii=False)

    @staticmethod
    def _deserialize_dataframe(payload: str) -> pd.DataFrame:
        """Restore a DataFrame from its JSON envelope."""
        envelope = json.loads(payload)
        df = pd.read_json(
            io.StringIO(envelope["split_json"]),
            orient="split",
            convert_dates=False,
        )
        if envelope.get("is_datetime_index"):
            df.index = pd.to_datetime(df.index, errors="coerce")
        df.index.name = envelope.get("index_name")
        for col in envelope.get("datetime_cols", []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def set(self, key: str, value: Any, ttl_seconds: int = TTL_DAILY_DATA) -> None:
        """Store a pandas DataFrame or JSON-serializable object with a TTL."""
        now = time.time()
        ttl = max(int(ttl_seconds), 1)
        expires_at = now + ttl

        if isinstance(value, pd.DataFrame):
            data_type = "dataframe"
            payload = self._serialize_dataframe(value)
        else:
            data_type = "json"
            payload = json.dumps(value, ensure_ascii=False, default=str)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_cache (cache_key, data_type, payload, created_at, ttl_seconds, expires_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    data_type   = excluded.data_type,
                    payload     = excluded.payload,
                    created_at  = excluded.created_at,
                    ttl_seconds = excluded.ttl_seconds,
                    expires_at  = excluded.expires_at
                """,
                (key, data_type, payload, now, ttl, expires_at),
            )
            conn.commit()

    def get(
        self,
        key: str,
        max_age_seconds: int | None = None,
        allow_stale: bool = False,
    ) -> Any | None:
        """Fetch a cached item if present and not expired (unless allow_stale=True)."""
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_type, payload, created_at, expires_at
                FROM kv_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()

        if row is None:
            return None

        data_type, payload, created_at, expires_at = row
        if not allow_stale:
            if max_age_seconds is not None:
                if (now - float(created_at)) > max_age_seconds:
                    return None
            elif now > float(expires_at):
                return None

        if data_type == "dataframe":
            return self._deserialize_dataframe(payload)
        return json.loads(payload)

    def get_metadata(self, key: str) -> dict[str, Any] | None:
        """Inspect timestamps and expiration status of a cache entry without deserializing it."""
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT data_type, created_at, ttl_seconds, expires_at, LENGTH(payload)
                FROM kv_cache
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()

        if row is None:
            return None

        data_type, created_at, ttl_seconds, expires_at, size_bytes = row
        return {
            "key": key,
            "data_type": data_type,
            "created_at": created_at,
            "created_at_iso": datetime.fromtimestamp(created_at, tz=timezone.utc).isoformat(),
            "ttl_seconds": ttl_seconds,
            "expires_at": expires_at,
            "age_seconds": round(now - created_at, 2),
            "is_expired": now > expires_at,
            "size_bytes": size_bytes,
        }

    def delete(self, key: str) -> bool:
        """Delete a single cache entry by key."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM kv_cache WHERE cache_key = ?", (key,))
            conn.commit()
            return cursor.rowcount > 0

    def clear_prefix(self, prefix: str) -> int:
        """Delete all cache entries whose key starts with `prefix`."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM kv_cache WHERE cache_key LIKE ?",
                (f"{prefix}%",),
            )
            conn.commit()
            return cursor.rowcount

    def clear_expired(self) -> int:
        """Purge all expired cache entries."""
        now = time.time()
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM kv_cache WHERE expires_at < ?", (now,))
            conn.commit()
            return cursor.rowcount

    def clear_prefixes(self, prefixes: tuple[str, ...] | list[str]) -> int:
        """Delete all cached entries whose key starts with any of `prefixes` (used for Smart Refresh)."""
        clean_prefixes = [str(p) for p in prefixes if p]
        if not clean_prefixes:
            return 0
        deleted_total = 0
        with self._lock, self._connect() as conn:
            for pref in clean_prefixes:
                escaped = pref.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                cursor = conn.execute(
                    "DELETE FROM kv_cache WHERE cache_key LIKE ? ESCAPE '\\'",
                    (f"{escaped}%",),
                )
                deleted_total += max(0, int(cursor.rowcount or 0))
            conn.commit()
        return deleted_total

    def clear_daily(self) -> int:
        """Purge 12-hour daily cache prefixes while preserving 7-day financials and 24-hour AI reports."""
        return self.clear_prefixes(DAILY_CACHE_PREFIXES)

    def clear_all(self) -> int:
        """Force-reset the entire cache database (for sidebar '[🔄 데이터 강제 새로고침]')."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM kv_cache")
            deleted = cursor.rowcount
            conn.commit()
        with self._lock, self._connect() as conn:
            conn.execute("VACUUM")
        return deleted

    def stats(self) -> dict[str, Any]:
        """Return summary statistics of cached items."""
        now = time.time()
        with self._lock, self._connect() as conn:
            total, active, total_bytes = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN expires_at >= ? THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(LENGTH(payload)), 0)
                FROM kv_cache
                """,
                (now,),
            ).fetchone()
        return {
            "db_path": str(self.db_path),
            "total_entries": int(total or 0),
            "active_entries": int(active or 0),
            "expired_entries": int((total or 0) - (active or 0)),
            "total_bytes": int(total_bytes or 0),
        }


DAILY_CACHE_PREFIXES: tuple[str, ...] = (
    "macro:",
    "universe:",
    "prices:",
    "fx:",
    "earnings:",
    "estimates:",
    "news:",
)

default_cache = SQLiteCacheManager()


def get_cache(
    key: str,
    max_age_seconds: int | None = None,
    allow_stale: bool = False,
) -> Any | None:
    return default_cache.get(key, max_age_seconds=max_age_seconds, allow_stale=allow_stale)


def set_cache(key: str, value: Any, ttl_seconds: int = TTL_DAILY_DATA) -> None:
    default_cache.set(key, value, ttl_seconds=ttl_seconds)


def delete_cache(key: str) -> bool:
    return default_cache.delete(key)


def clear_all_cache() -> int:
    return default_cache.clear_all()


def clear_daily_caches() -> int:
    return default_cache.clear_daily()


def clear_expired_cache() -> int:
    return default_cache.clear_expired()
