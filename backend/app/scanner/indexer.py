"""Read-only recursive model scanner with diffusers-shard grouping and SQLite cache."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.config import _is_within
from app.registry.detector import inspect_model, inspect_sharded_safetensors
from app.schemas.architecture import ModelInspectionResult

CACHE_SCHEMA_VERSION = "4"

MODEL_EXTENSIONS: frozenset[str] = frozenset(
    {".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin"}
)
_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.safetensors$",
    re.IGNORECASE,
)


@dataclass
class ScanStats:
    """Counters describing the most recent scanner run."""

    cache_hits: int = 0
    cache_misses: int = 0
    sharded_groups: int = 0
    total_models: int = 0


class ModelIndexer:
    """Read-only scanner caching header-only inspection records in SQLite."""

    def __init__(self, model_roots: list[Path], cache_path: Path) -> None:
        self.model_roots = [Path(r).expanduser().resolve() for r in model_roots]
        self.cache_path = Path(cache_path).expanduser().resolve()

        for root in self.model_roots:
            if _is_within(self.cache_path, root):
                raise ValueError(
                    f"Scanner SQLite cache must not reside inside read-only model root {root}: "
                    f"{self.cache_path}"
                )

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.last_stats = ScanStats()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.cache_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_cache (
                    abs_path TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    file_size INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (abs_path, mtime_ns, file_size)
                )
                """
            )
            row = conn.execute(
                "SELECT value FROM cache_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is None or str(row["value"]) != CACHE_SCHEMA_VERSION:
                conn.execute("DELETE FROM model_cache")
                conn.execute(
                    "INSERT OR REPLACE INTO cache_meta (key, value) VALUES ('schema_version', ?)",
                    (CACHE_SCHEMA_VERSION,),
                )
            conn.commit()

    def _get_cached(
        self,
        conn: sqlite3.Connection,
        abs_path: str,
        mtime_ns: int,
        file_size: int,
    ) -> ModelInspectionResult | None:
        row = conn.execute(
            """
            SELECT payload_json FROM model_cache
            WHERE abs_path = ? AND mtime_ns = ? AND file_size = ?
            """,
            (abs_path, mtime_ns, file_size),
        ).fetchone()
        if row is None:
            return None
        return ModelInspectionResult.model_validate_json(str(row["payload_json"]))

    def _put_cached(
        self,
        conn: sqlite3.Connection,
        abs_path: str,
        mtime_ns: int,
        file_size: int,
        result: ModelInspectionResult,
    ) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO model_cache (abs_path, mtime_ns, file_size, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (abs_path, mtime_ns, file_size, result.model_dump_json()),
        )

    def scan(self) -> list[ModelInspectionResult]:
        """Recursively scan configured `model_roots` without ever writing to them."""
        stats = ScanStats()
        single_files: list[Path] = []
        shard_groups: dict[tuple[Path, str, str], list[Path]] = {}

        for root in self.model_roots:
            if not root.exists() or not root.is_dir():
                continue
            for entry in sorted(root.rglob("*")):
                if not entry.is_file():
                    continue
                if entry.suffix.lower() not in MODEL_EXTENSIONS:
                    continue
                match = _SHARD_RE.match(entry.name)
                if match is not None:
                    group_key = (
                        entry.parent.resolve(),
                        match.group("prefix").lower(),
                        match.group("total"),
                    )
                    shard_groups.setdefault(group_key, []).append(entry.resolve())
                else:
                    single_files.append(entry.resolve())

        results: list[ModelInspectionResult] = []
        active_keys: set[tuple[str, int, int]] = set()
        with self._connect() as conn:
            for file_path in single_files:
                st = file_path.stat()
                abs_key = str(file_path)
                active_keys.add((abs_key, st.st_mtime_ns, st.st_size))
                cached = self._get_cached(conn, abs_key, st.st_mtime_ns, st.st_size)
                if cached is not None:
                    stats.cache_hits += 1
                    results.append(cached)
                    continue
                stats.cache_misses += 1
                inspected = inspect_model(file_path)
                self._put_cached(conn, abs_key, st.st_mtime_ns, st.st_size, inspected)
                results.append(inspected)

            for _group_key, shards in sorted(shard_groups.items()):
                ordered = sorted(shards, key=lambda p: p.name)
                primary = ordered[0]
                total_size = 0
                max_mtime = 0
                for shard in ordered:
                    st = shard.stat()
                    total_size += st.st_size
                    max_mtime = max(max_mtime, st.st_mtime_ns)
                stats.sharded_groups += 1
                abs_key = str(primary)
                active_keys.add((abs_key, max_mtime, total_size))
                cached = self._get_cached(conn, abs_key, max_mtime, total_size)
                if cached is not None and cached.shard_paths == [str(p) for p in ordered]:
                    stats.cache_hits += 1
                    results.append(cached)
                    continue
                stats.cache_misses += 1
                inspected = inspect_sharded_safetensors(ordered)
                self._put_cached(conn, abs_key, max_mtime, total_size, inspected)
                results.append(inspected)

            existing_rows = conn.execute(
                "SELECT abs_path, mtime_ns, file_size FROM model_cache"
            ).fetchall()
            stale = [
                (str(r["abs_path"]), int(r["mtime_ns"]), int(r["file_size"]))
                for r in existing_rows
                if (str(r["abs_path"]), int(r["mtime_ns"]), int(r["file_size"]))
                not in active_keys
            ]
            if stale:
                conn.executemany(
                    "DELETE FROM model_cache WHERE abs_path = ? AND mtime_ns = ? AND file_size = ?",
                    stale,
                )

            conn.commit()

        stats.total_models = len(results)
        self.last_stats = stats
        results.sort(key=lambda item: item.path.lower())
        return results


def scan_model_roots(
    model_roots: list[Path],
    cache_path: Path,
) -> tuple[list[ModelInspectionResult], ScanStats]:
    """Convenience wrapper running `ModelIndexer.scan()` and returning `(results, stats)`."""
    indexer = ModelIndexer(model_roots=model_roots, cache_path=cache_path)
    items = indexer.scan()
    return items, indexer.last_stats
