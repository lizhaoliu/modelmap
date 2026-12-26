"""Disk cache for extracted graphs, keyed by (model_id, revision).

Each entry is the gzipped JSON document (served as-is with Content-Encoding:
gzip) plus a tiny sidecar summary used by the gallery without decompressing.

Entries outlive the process — and, on a mounted volume or bucket, the
machine — so each one also records what produced it and when. `staleness`
turns that into "this deserves another extraction": a fallback view cached
under an older transformers (which may know the architecture by now), or
anything older than the TTL ("main" moves). Callers keep serving the stale
copy while they re-extract; a stale map beats an error page.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from modelmap.schema import SCHEMA_VERSION


def cache_dir() -> Path:
    root = os.environ.get("MODELMAP_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")), "modelmap"
    )
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_dir() -> Path | None:
    """MODELMAP_CACHE_SEED: a read-only directory consulted when the cache
    itself misses. It is what lets MODELMAP_CACHE point at a volume or bucket
    that outlives the image without losing the gallery baked *into* the image:
    reads fall through to the seed, writes (and refreshes) only ever land in
    the cache, where they shadow it."""
    root = os.environ.get("MODELMAP_CACHE_SEED")
    if not root:
        return None
    p = Path(root)
    try:
        return p if p.is_dir() and p.resolve() != cache_dir().resolve() else None
    except OSError:
        return None


def _find(p: Path) -> Path:
    """Where an entry's file is read from: its place in the cache, else the
    same name in the seed (the cache path itself when neither has it)."""
    if p.exists():
        return p
    seed = seed_dir()
    if seed is not None and (seed / p.name).exists():
        return seed / p.name
    return p


def entries() -> list[Path]:
    """Every cached document, once: the cache's own, plus the seed's that the
    cache has not replaced."""
    found = {p.name: p for p in cache_dir().glob("*.json.gz")}
    seed = seed_dir()
    if seed is not None:
        for p in seed.glob("*.json.gz"):
            found.setdefault(p.name, p)
    return [found[name] for name in sorted(found)]


def _stem(model_id: str, revision: str) -> str:
    # string, not Path.with_suffix: dots in model ids ("Qwen3.8-27B") and the
    # hash itself would otherwise be mistaken for suffixes and dropped
    # the schema version is part of the key so an extractor upgrade re-extracts
    key = hashlib.sha1(f"{model_id}@{revision}#v{SCHEMA_VERSION}".encode()).hexdigest()[:16]
    return f"{model_id.replace('/', '--')}.{key}"


def _path(model_id: str, revision: str) -> Path:
    return cache_dir() / f"{_stem(model_id, revision)}.json.gz"


def _meta_path(model_id: str, revision: str) -> Path:
    return cache_dir() / f"{_stem(model_id, revision)}.meta.json"


def has(model_id: str, revision: str) -> bool:
    return _find(_path(model_id, revision)).exists()


def get_bytes(model_id: str, revision: str) -> bytes | None:
    """Raw gzip bytes of the cached document (the wire format)."""
    p = _find(_path(model_id, revision))
    try:
        return p.read_bytes()
    except OSError:
        return None


def get(model_id: str, revision: str) -> dict[str, Any] | None:
    raw = get_bytes(model_id, revision)
    if raw is None:
        return None
    try:
        # entries written before 0.8.2 may hold a bare Infinity (schema.finite)
        return json.loads(gzip.decompress(raw), parse_constant=str)
    except (OSError, json.JSONDecodeError):
        return None


def encode(doc: dict[str, Any]) -> bytes:
    return gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0)


@functools.lru_cache(maxsize=1)
def extractor_stamp() -> dict[str, str]:
    """What an extraction in this environment is made of. Read from package
    metadata, not imports — the server's parent process stays torch-free."""
    from importlib.metadata import PackageNotFoundError, version

    from modelmap import __version__

    out = {"modelmap": __version__}
    try:
        out["transformers"] = version("transformers")
    except PackageNotFoundError:
        pass
    return out


def summarize(doc: dict[str, Any], *, cached_at: float | None = None, stamp: bool = True) -> dict[str, Any]:
    out = {
        "model_id": doc.get("model_id"),
        "revision": doc.get("revision"),
        "architecture": doc.get("architecture"),
        "params_total": doc.get("params_total"),
        "fidelity": doc.get("fidelity"),
        "nodes": len(doc.get("nodes") or []),
        "trace_steps": len(doc.get("trace") or []),
        "cached_at": time.time() if cached_at is None else cached_at,
    }
    if stamp:
        out["extractor"] = extractor_stamp()
    return out


def put(model_id: str, revision: str, doc: dict[str, Any]) -> bytes:
    """Store the document; returns the gzip bytes so the caller can serve them."""
    raw = encode(doc)
    _atomic_write(_path(model_id, revision), raw)
    _atomic_write(_meta_path(model_id, revision), json.dumps(summarize(doc)).encode())
    return raw


# ------------------------------------------------------------------ freshness

# a fallback view is a statement about *today's* extractor and *today's* repo
# (day-one uploads grow a config.json; transformers learns the architecture):
# look again within a day, however long full maps are trusted for
DEGRADED_TTL_S = 24 * 3600
_FIDELITY_RANK = {"weights": 0, "structural": 1, "full": 2}


def default_ttl_s() -> float:
    """MODELMAP_CACHE_TTL_DAYS (default 30; 0 = entries never age out)."""
    try:
        return max(0.0, float(os.environ.get("MODELMAP_CACHE_TTL_DAYS", 30))) * 86400
    except ValueError:
        return 30 * 86400.0


def staleness(model_id: str, revision: str, ttl_s: float | None = None) -> str | None:
    """Why a cached entry deserves a re-extraction; None while it is fresh
    (or absent — a miss is the caller's ordinary path, not staleness)."""
    s = summary(model_id, revision)
    if s is None:
        return None
    ttl = default_ttl_s() if ttl_s is None else ttl_s
    age = time.time() - float(s.get("cached_at") or 0)
    if s.get("fidelity") != "full":
        was = s.get("extractor") or {}
        if was != extractor_stamp():
            return (
                f"a {s.get('fidelity')} view from transformers {was.get('transformers', '?')}"
                f" / modelmap {was.get('modelmap', '?')}; this is {extractor_stamp().get('transformers', '?')}"
                f" / {extractor_stamp().get('modelmap', '?')}"
            )
        if ttl and age > min(ttl, DEGRADED_TTL_S):
            return f"a {s.get('fidelity')} view cached {age / 3600:.0f} h ago"
    if ttl and age > ttl:
        return f"cached {age / 86400:.0f} days ago"
    return None


def is_downgrade(model_id: str, revision: str, doc: dict[str, Any]) -> bool:
    """True when `doc` maps the model worse than the cached copy does — a
    refresh that hit a bad moment (a half-updated repo, a Hub hiccup) must
    not replace a full map with a fallback view."""
    s = summary(model_id, revision)
    if s is None:
        return False
    return _FIDELITY_RANK.get(str(doc.get("fidelity")), 0) < _FIDELITY_RANK.get(str(s.get("fidelity")), 0)


def touch(model_id: str, revision: str) -> None:
    """Restart an entry's clock without replacing it (a refresh that kept
    the cached copy): the next look is a full TTL away, not the next request."""
    s = summary(model_id, revision)
    if s is None:
        return
    s["cached_at"] = time.time()
    s["extractor"] = extractor_stamp()
    try:
        _atomic_write(_meta_path(model_id, revision), json.dumps(s).encode())
    except OSError:
        pass


def _atomic_write(p: Path, data: bytes) -> None:
    # unique temp name per writer, then rename: concurrent writers can't
    # clobber each other's temp file, and readers never see a partial file
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(p)


def summary(model_id: str, revision: str) -> dict[str, Any] | None:
    """Sidecar summary; rebuilt from the document for entries written before sidecars."""
    mp = _meta_path(model_id, revision)
    # a document in the cache is described by the cache's sidecar only: the
    # seed may hold an older extraction of the same model
    src = mp if _path(model_id, revision).exists() else _find(mp)
    try:
        return json.loads(src.read_text())
    except (OSError, json.JSONDecodeError):
        pass
    doc = get(model_id, revision)
    if doc is None:
        return None
    # an entry older than sidecars: when it was written is the file's mtime,
    # and what wrote it is unknown — claim neither "now" nor "this extractor"
    try:
        written = _find(_path(model_id, revision)).stat().st_mtime
    except OSError:
        written = time.time()
    s = summarize(doc, cached_at=written, stamp=False)
    try:
        mp.write_text(json.dumps(s))
    except OSError:
        pass
    return s


def count() -> int:
    return len(entries())
