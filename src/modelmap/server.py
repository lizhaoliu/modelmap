"""FastAPI service: graph API + static SPA (design doc §04, hardened per §10/§05).

Request path for /api/graph:
  cache hit  → pre-gzipped bytes straight from disk (ETag / 304 aware)
  cache miss → rate-limit check → in-flight de-dup (N visitors, one extraction)
             → back-pressure (429 when the queue is full)
             → worker process with hard timeout + resource limits → cache → serve

The public API (design doc §16; OpenAPI at /docs):
  GET /api/graph/{id}            the graph document (gzip)
  GET /api/summary/{id}          headline numbers + cost estimates (small JSON)
  GET /api/export/{id}?format=   csv | md | json | dot renderings
  GET /api/plan/{id}?gpus=…      serving placement estimate (§17)
  GET /api/compare?a=&b=         module-by-module diff (json | md)
  GET /api/gallery, /api/search  landing data, Hub search
  GET /og/…png                   social preview cards (§25); index.html gets
                                 per-URL og:/twitter: tags so links unfurl
All GET, CORS-enabled for any origin; ids accept owner/name[:variant].
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import multiprocessing
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse

from modelmap import __version__, cache
from modelmap.analytics import (
    Assumptions, GPU_SPECS, PlanRequest, TrainRequest, WHATIF_DTYPES,
    estimate_throughput, plan_serving, plan_training, summarize,
)
from modelmap.gallery import CLASSICS, trending, trending_ids
from modelmap.hubio import (
    HubRateLimited, explicit_tokens_only, fail_fast_once, hub_rate_limit, is_auth_error, is_rate_limited, rate_limited_url,
)
from modelmap.ids import is_local, normalize_model_id, parse_model_id, valid_hub_id
from modelmap.ratelimit import RateLimiter
from modelmap.schema import SCHEMA_VERSION
from modelmap.settings import settings

# A hosted server answers strangers: a Hub login that happens to live on its
# machine must not answer for them — MODELMAP_HF_TOKEN is how a deployment is
# given a token, on purpose. Local mode (loopback: the machine's owner, who
# may also open local paths) keeps the login, as the CLI does. Done at import
# so no code path, and no worker spawned later, runs without it.
if not settings.allow_local:
    explicit_tokens_only()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- worker pool

_pool: concurrent.futures.ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()


def _make_pool() -> concurrent.futures.ProcessPoolExecutor:
    # spawn, not fork: forking the running uvicorn process (with live event-loop
    # threads) can deadlock the child nondeterministically
    return concurrent.futures.ProcessPoolExecutor(
        max_workers=settings.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(settings.worker_mem_mb,),
        # recycle workers periodically: glibc arenas keep a big extraction's
        # high-water RSS forever (memory telemetry shows ~35% peak of 2 GiB
        # under a full trending sweep, so 16 is hygiene, not survival)
        max_tasks_per_child=16,
    )


def _get_pool() -> concurrent.futures.ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = _make_pool()
        return _pool


def _reset_pool() -> None:
    # a timed-out worker can't be killed through the executor API; abandon the
    # pool (the stuck process dies on its own or at exit) and start fresh
    with _pool_lock:
        _reset_pool_locked()


def _reset_pool_locked() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
    _pool = _make_pool()


def _die_with_parent() -> None:
    """A SIGKILLed server must not leave 350 MB workers behind.

    Not PR_SET_PDEATHSIG, which this used to be: that signal fires when the
    *thread* that forked the worker exits, not the process — and the pool
    spawns a worker from whichever request thread happens to call submit().
    Those are AnyIO worker threads, retired after 10 s idle, so every quiet
    spell SIGKILLed a warm worker: the next request paid a cold start, and one
    that raced the kill was answered "exceeded the worker's memory limit".
    Instead, a daemon thread waits on the pipe multiprocessing already holds
    open to the parent *process*; it reads EOF only when that process is gone,
    however it went."""
    import os

    parent = multiprocessing.parent_process()
    if parent is None:  # not a pool worker
        return

    def watch() -> None:
        try:
            parent.join()
        except Exception:
            return  # can't tell: staying alive is the safe mistake
        os._exit(1)

    threading.Thread(target=watch, name="modelmap-parent-watch", daemon=True).start()


def _worker_init(mem_mb: int) -> None:
    """Sandbox-lite for extraction processes: quiet, single-threaded, and
    hard-capped on address space so a hostile repo can at worst kill its own
    worker; runaway *time* is bounded by the wall-clock timeout + pool reset
    (RLIMIT_CPU would be a per-process lifetime cap, wrong for a pool worker).
    Platform-level isolation is documented in DEPLOY.md."""
    import os

    import faulthandler
    import sys

    faulthandler.enable(file=sys.stderr)  # a native crash names its line in the logs
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # the only files fetched here are small JSON; through Xet each would cost
    # an extra API call for a storage token
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # a Hub 429 must not be slept out in here: huggingface_hub honours the
    # Hub's Retry-After (45–281 s seen in production) and this request's whole
    # wall-clock budget is MODELMAP_TIMEOUT — fail fast, let the parent answer
    # 503 + Retry-After
    try:
        from modelmap.hubio import fail_fast_on_hub_429

        fail_fast_on_hub_429()
    except Exception as e:  # an older huggingface_hub without client factories
        log.warning("Hub fail-fast hook not installed: %s", e)
    _die_with_parent()
    try:
        import resource

        cap = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (ImportError, ValueError, OSError) as e:  # non-POSIX or disallowed
        log.warning("worker rlimits not applied: %s", e)


def _extract_job(
    model_id: str, revision: str, token: str | None,
    allow_local: bool = False, trust_remote_code: bool = False,
) -> dict:
    import os
    import sys

    from modelmap.extract import extract_graph
    from modelmap.settings import settings as worker_settings  # spawn: fresh read of the env

    # bracket every task in the logs: a start without an end is where a
    # silently-killed worker was when it died
    print(f"[worker {os.getpid()}] start {model_id}", file=sys.stderr, flush=True)
    try:
        doc = extract_graph(
            model_id, revision=revision, token=token or worker_settings.hf_token,
            allow_local=allow_local, trust_remote_code=trust_remote_code,
        ).to_json_dict()
    except BaseException as e:
        # a Hub 429 anywhere down the cause chain must reach the parent as the
        # top-level message: transformers wraps hub errors in a plain OSError,
        # and pickling drops __cause__ on the way across
        if is_rate_limited(e) and not isinstance(e, HubRateLimited):
            wait = hub_rate_limit(e)
            raise HubRateLimited(
                f"429 Too Many Requests: the Hub is rate-limiting {rate_limited_url(e) or 'this server'}"
                + (f"; retry after {wait} seconds" if wait else "")
            ) from None
        # exceptions reach the parent by pickling; one that can't round-trip
        # (httpx errors dragging live sockets, exotic __init__ signatures)
        # kills the worker mid-sendback and masquerades as a memory death.
        # Flatten those to a plain error; picklable ones pass through intact.
        import pickle

        try:
            pickle.loads(pickle.dumps(e))
        except Exception:
            raise RuntimeError(f"{type(e).__name__}: {e}") from None
        raise
    print(f"[worker {os.getpid()}] done {model_id}", file=sys.stderr, flush=True)
    return doc


# ------------------------------------------------------- de-dup / back-pressure

_inflight: dict[str, concurrent.futures.Future] = {}
_inflight_lock = threading.Lock()
_limiter = RateLimiter(settings.rate_per_min, settings.rate_burst)


def _client_key(request: Request) -> str:
    if settings.trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _submit_shared(key: str, model_id: str, revision: str, token: str | None):
    """One extraction per key: concurrent requests share the same future.
    Returns (future, is_owner)."""
    with _inflight_lock:
        fut = _inflight.get(key)
        if fut is not None:
            return fut, False
        if len(_inflight) >= settings.max_inflight:
            raise HTTPException(
                429,
                "the extractor is busy; try again in a few seconds",
                headers={"Retry-After": "5"},
            )
        try:
            fut = _get_pool().submit(
                _extract_job, model_id, revision, token, settings.allow_local, settings.trust_remote_code
            )
        except concurrent.futures.process.BrokenProcessPool:
            # a worker died (memory cap, native fault): rebuild once and retry
            log.warning("extraction pool was broken; rebuilding")
            _reset_pool()
            fut = _get_pool().submit(
                _extract_job, model_id, revision, token, settings.allow_local, settings.trust_remote_code
            )
        _inflight[key] = fut
        return fut, True


def _release(key: str) -> None:
    with _inflight_lock:
        _inflight.pop(key, None)


# a 404 as an HTTP status — "404 Client Error" (huggingface_hub), "'404 Not
# Found'" (httpx), "HTTP 404" — not three digits that happen to sit in a
# message. Every Hub error quotes a request id of some sixty random hex
# digits, so a bare `"404" in msg` sent roughly one gated repo in seventy to
# "not found on the Hub"; a model called gpt-404 got it every time.
_HTTP_404 = re.compile(r"\b404 (?:client error|not found)\b|\bhttp(?: error)?:? 404\b|\bstatus(?: code)?[ :=]+404\b", re.I)
# a worker error that could not be pickled arrives flattened to
# RuntimeError("<OriginalType>: message") — the type is then in the message
_FLATTENED_NOT_FOUND = re.compile(r"^\w*NotFound\w*:")


def _says_not_found(name: str, msg: str) -> bool:
    """Did extraction fail because the repo (or what was asked of it) is not there?"""
    return bool(
        "NotFound" in name
        or _FLATTENED_NOT_FOUND.match(msg)
        or "not a valid model identifier" in msg
        or "repository not found" in msg.lower()
        or _HTTP_404.search(msg)
    )


def _await(fut: concurrent.futures.Future, patient: bool):
    """The extraction's result. A request waits MODELMAP_TIMEOUT and no longer.

    Work nobody is waiting on (`patient`) has no deadline at all: on a
    serverless host the CPU is throttled between requests, so a background
    extraction can sit frozen for minutes with nothing wrong with it — a
    wall-clock timeout would call that worker dead and throw away the one
    warm process the next visitor needs. It gives up only when the pool it
    runs in has been abandoned (a request's own timeout reset it)."""
    if not patient:
        return fut.result(timeout=settings.extraction_timeout_s)
    pool = _pool
    while True:
        try:
            return fut.result(timeout=30)
        except concurrent.futures.TimeoutError:
            if _pool is not pool:
                raise


def _run_extraction(
    model_id: str, revision: str, token: str | None, *, refreshing: bool = False, patient: bool = False
) -> bytes:
    """Blocking: returns the gzip wire bytes, or raises HTTPException with a
    friendly status. The request that owns the extraction is the only one
    that writes the cache; de-duplicated followers just encode the result.
    `refreshing` marks a re-extraction of a stale entry nobody asked to
    replace: it never trades a better cached map for a worse one. `patient`
    marks one that runs behind the request path (see `_await`)."""
    key = f"{model_id}@{revision}"
    if token is not None:  # same token + repo still shares one extraction
        key += "#" + hashlib.sha1(token.encode()).hexdigest()[:12]
    fut, owner = _submit_shared(key, model_id, revision, token)
    try:
        doc = _await(fut, patient)
        # local checkpoints change under us: never cached on disk
        if owner and token is None and not is_local(model_id):
            if refreshing and cache.is_downgrade(model_id, revision, doc):
                log.warning(
                    "refresh of %s came back as a %s view; keeping the cached map", model_id, doc.get("fidelity")
                )
                cache.touch(model_id, revision)
                return cache.get_bytes(model_id, revision) or cache.encode(doc)
            return cache.put(model_id, revision, doc)
        return cache.encode(doc)
    except concurrent.futures.TimeoutError:
        if owner and not patient:  # a patient wait ends because the pool is already gone
            _reset_pool()
        raise HTTPException(504, f"extraction exceeded {settings.extraction_timeout_s}s")
    except HTTPException:
        raise
    except Exception as e:
        name = type(e).__name__
        if "Connect" in name or "Timeout" in name:
            raise HTTPException(
                502,
                f"the Hugging Face Hub was unreachable while extracting '{model_id}' "
                "— usually transient; try again",
            )
        if "BrokenProcessPool" in name or "MemoryError" in name:
            # the child usually dies without a traceback; leave the parent's
            # view in the logs so a recurrence isn't archaeology
            log.warning("worker lost extracting %s: %r", model_id, e)
            if owner:
                _reset_pool()
            raise HTTPException(
                422, f"extraction of '{model_id}' exceeded the worker's memory limit"
            )
        msg = str(e)
        low = msg.lower()
        if is_rate_limited(e):
            wait = hub_rate_limit(e) or 60
            # the Hub counts API calls and file requests apart: which quota ran
            # out decides what would help
            log.warning("rate-limited extracting %s: %s", model_id, " ".join(msg.split())[:300])
            raise HTTPException(
                503,
                f"the Hugging Face Hub is rate-limiting this server's requests right now (shared IP); "
                f"try again in about {wait} s — or add your HF token (top bar → token), which carries its own quota",
                headers={"Retry-After": str(wait)},
            )
        # which of the answers below a failure got is the first question when
        # one looks wrong — say it once, here, rather than reconstruct it
        log.info("extraction of %s failed: %s: %s", model_id, name, " ".join(msg.split())[:300])
        if _says_not_found(name, msg):
            # the Hub answers 401 "Repository Not Found" for unknown *and* private repos alike
            raise HTTPException(
                404,
                f"'{model_id}' was not found on the Hugging Face Hub — if it is private, add your HF token (top bar → token)",
            )
        if "gated" in low or ("401" in msg and "token" in low) or is_auth_error(e):
            raise HTTPException(
                403,
                f"'{model_id}' is a gated repo — accept its terms on huggingface.co and add "
                "your HF token (top bar → token) to view it",
            )
        if name in ("LocalPathError", "GGUFError"):
            raise HTTPException(422, msg)
        if f"'{model_id}'" in msg:  # our ladder already names the repo; don't say it twice
            raise HTTPException(422, msg)
        raise HTTPException(422, f"could not extract '{model_id}': {name}: {msg}")
    finally:
        if owner:
            _release(key)


# ------------------------------------------------- stale-while-revalidate

# One refresh at a time, off the request path: a visitor to a stale entry gets
# the cached map immediately, and the pool is never more than one worker deep
# in work nobody is waiting for.
_refresh_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="refresh")
_refresh_tried: dict[str, float] = {}
_refresh_lock = threading.Lock()
REFRESH_BACKOFF_S = 900.0  # a refresh that failed (Hub 429, timeout) is not retried on every request


def _refresh_stale(model_id: str, revision: str, why: str) -> None:
    """Queue a background re-extraction of a stale cache entry, at most once
    per REFRESH_BACKOFF_S per entry. Never raises; the cached copy stays in
    place until a refresh succeeds."""
    key = f"{model_id}@{revision}"
    now = time.time()
    with _refresh_lock:
        if now - _refresh_tried.get(key, 0.0) < REFRESH_BACKOFF_S:
            return
        if len(_refresh_tried) > 4096:  # bounded: forget the oldest attempts
            for k in sorted(_refresh_tried, key=_refresh_tried.get)[:2048]:  # type: ignore[arg-type]
                del _refresh_tried[k]
        _refresh_tried[key] = now

    def job() -> None:
        t0 = time.time()
        try:
            _run_extraction(model_id, revision, None, refreshing=True, patient=True)
            log.info("refreshed %s (%s) in %.1fs", model_id, why, time.time() - t0)
        except Exception as e:  # HTTPException included: nobody is waiting on this
            log.info("refresh of %s failed, cached copy stays: %s", model_id, getattr(e, "detail", e))

    try:
        _refresh_pool.submit(job)
    except RuntimeError:  # interpreter shutting down
        pass


# ------------------------------------------------------------------ warming


def warm(model_ids: list[str]) -> None:
    """Extract (and cache) each id in turn; skips ones cached and fresh. Runs
    inside the server process on a thread, or from `modelmap warm`."""
    for mid in model_ids:
        stale = cache.has(mid, "main") and cache.staleness(mid, "main") is not None
        if cache.has(mid, "main") and not stale:
            continue
        t0 = time.time()
        try:
            _run_extraction(mid, "main", None, refreshing=stale)
            log.info("warmed %s (%.1fs)", mid, time.time() - t0)
        except Exception as e:  # keep going; a bad entry shouldn't stop warming
            log.warning("warm failed for %s: %s", mid, e)


# ---------------------------------------------------------------------- app


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if settings.warm_on_start:
        threading.Thread(
            target=lambda: warm([g["id"] for g in CLASSICS] + trending_ids()), name="warm", daemon=True
        ).start()
    yield
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="modelmap",
    version=__version__,
    lifespan=_lifespan,
    description=(
        "Architecture graphs, cost estimates and diffs for Hugging Face models — "
        "no weights downloaded. Read-only; every endpoint is GET and CORS-open."
    ),
)
# the API is a public read-only data source: any origin may call it (§16)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["X-HF-Token", "If-None-Match"], expose_headers=["ETag", "Content-Disposition"], max_age=86400,
)


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    # the SPA may be framed anywhere (?embed=1 in model cards, blogs, docs);
    # API responses are data and never need framing
    if request.url.path.startswith("/api/"):
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return resp


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "cache_entries": cache.count(),
        # which transformers this deployment maps with: the one number that
        # decides whether a brand-new architecture gets a full map
        "extractor": cache.extractor_stamp(),
        "workers": settings.workers,
        "inflight": len(_inflight),
        "allow_local": settings.allow_local,
        "trust_remote_code": settings.trust_remote_code,
    }


def _check_id(model_id: str) -> str:
    model_id = model_id.strip("/")
    try:
        src = parse_model_id(model_id, allow_local=settings.allow_local)
    except ValueError as e:  # LocalPathError is a ValueError
        raise HTTPException(400 if "must look like" in str(e) else 403 if "not enabled" in str(e) else 404, str(e))
    # the canonical spelling: pasted URLs, ollama-style ids and typographic
    # dashes all collapse onto one cache entry / document id
    return src.model_id


def _weights_ok(weights: str | None) -> str | None:
    if weights in (None, "", "stored"):
        return None
    if weights not in WHATIF_DTYPES:
        raise HTTPException(400, f"weights must be one of stored, {', '.join(WHATIF_DTYPES)}")
    return weights


def _assumptions(T: int | None, B: int | None, dtype: str | None, weights: str | None = None) -> Assumptions:
    a = Assumptions()
    if T is not None:
        a.T = max(1, min(T, 1 << 22))
    if B is not None:
        a.B = max(1, min(B, 65536))
    if dtype:
        if dtype not in WHATIF_DTYPES:
            raise HTTPException(400, f"dtype must be one of {', '.join(WHATIF_DTYPES)}")
        a.dtype = dtype
    a.weights = _weights_ok(weights)
    return a


def _graph_response(raw: bytes, request: Request, cacheable: bool) -> Response:
    etag = '"' + hashlib.sha1(raw).hexdigest()[:20] + '"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    headers = {"ETag": etag, "Vary": "Accept-Encoding"}
    if cacheable:
        headers["Cache-Control"] = f"public, max-age={settings.cache_max_age_s}"
    else:
        headers["Cache-Control"] = "private, no-store"
    if "gzip" in request.headers.get("accept-encoding", ""):
        headers["Content-Encoding"] = "gzip"
        return Response(raw, media_type="application/json", headers=headers)
    import gzip

    return Response(gzip.decompress(raw), media_type="application/json", headers=headers)


@app.get("/api/graph/{model_id:path}")
def graph(
    model_id: str,
    request: Request,
    revision: str = "main",
    refresh: bool = False,
    x_hf_token: str | None = Header(default=None),
):
    model_id = _check_id(model_id)
    raw, cacheable = _graph_bytes(model_id, revision, refresh, x_hf_token, request)
    return _graph_response(raw, request, cacheable=cacheable)


def _graph_bytes(model_id: str, revision: str, refresh: bool, token: str | None, request: Request) -> tuple[bytes, bool]:
    """Cached gzip document or a fresh extraction; (bytes, cacheable)."""
    # tokened (possibly private) repos bypass the shared cache in both directions
    if token is None and not refresh and not is_local(model_id):
        raw = cache.get_bytes(model_id, revision)
        if raw is not None:
            # stale-while-revalidate: this visitor gets the cached map now, the
            # next one gets whatever a background re-extraction made of it
            why = cache.staleness(model_id, revision)
            if why is not None:
                _refresh_stale(model_id, revision, why)
            return raw, True
    ok, retry = _limiter.allow(_client_key(request))
    if not ok:
        raise HTTPException(
            429, "too many extractions from this client; slow down",
            headers={"Retry-After": str(int(retry) + 1)},
        )
    return _run_extraction(model_id, revision, token), token is None and not is_local(model_id)


def _load_doc(model_id: str, revision: str, token: str | None, request: Request) -> dict:
    import gzip
    import json

    raw, _ = _graph_bytes(model_id, revision, False, token, request)
    return json.loads(gzip.decompress(raw))


@app.get("/api/summary/{model_id:path}")
def summary(
    model_id: str,
    request: Request,
    revision: str = "main",
    T: int | None = Query(default=None, description="sequence length for the cost estimates"),
    B: int | None = Query(default=None, description="batch size"),
    dtype: str | None = Query(default=None, description="activation / what-if dtype: bf16 f16 f32 f8 int8 int4"),
    weights: str | None = Query(default=None, description="serve weights quantized to: int4 int8 f8 bf16 … (default: as stored)"),
    x_hf_token: str | None = Header(default=None),
):
    """Headline numbers for a model: params, active params, stacks, config
    essentials, and compute / memory / KV-cache estimates at T, B, dtype."""
    model_id = _check_id(model_id)
    doc = _load_doc(model_id, revision, x_hf_token, request)
    out = summarize(doc, _assumptions(T, B, dtype, weights))
    out["urls"] = {
        "explore": f"/m/{model_id}",
        "graph": f"/api/graph/{model_id}",
        "export_csv": f"/api/export/{model_id}?format=csv",
        "export_md": f"/api/export/{model_id}?format=md",
    }
    return out


@app.get("/api/export/{model_id:path}")
def export_model(
    model_id: str,
    request: Request,
    format: str = Query(default="csv", pattern="^(csv|md|markdown|json|dot)$"),
    revision: str = "main",
    T: int | None = None,
    B: int | None = None,
    dtype: str | None = None,
    weights: str | None = None,
    leaves_only: bool = Query(default=False, description="csv: drop container rows"),
    depth: int = Query(default=3, ge=1, le=8, description="dot: cluster depth"),
    download: bool = Query(default=False, description="send as an attachment"),
    x_hf_token: str | None = Header(default=None),
):
    """The model rendered for other tools: a per-module CSV (params, shapes,
    dtype, cost columns), a Markdown summary, the raw JSON document, or a
    Graphviz DOT file."""
    from modelmap.export import render

    model_id = _check_id(model_id)
    doc = _load_doc(model_id, revision, x_hf_token, request)
    text, media = render(doc, format, _assumptions(T, B, dtype, weights), leaves_only=leaves_only, depth=depth, pretty=True)
    ext = {"csv": "csv", "md": "md", "markdown": "md", "json": "json", "dot": "dot"}[format]
    fname = model_id.replace("/", "--").replace(":", "_") + f".{ext}"
    headers = {"Content-Disposition": f"{'attachment' if download else 'inline'}; filename=\"{fname}\""}
    if x_hf_token is None and not is_local(model_id):
        headers["Cache-Control"] = f"public, max-age={settings.cache_max_age_s}"
    return PlainTextResponse(text, media_type=media + "; charset=utf-8", headers=headers)


@app.get("/api/plan/{model_id:path}")
def plan(
    model_id: str,
    request: Request,
    revision: str = "main",
    gpus: int = Query(default=1, ge=1, le=4096),
    gpu_memory_gb: float = Query(default=80, ge=0, le=100000),
    tp: int = Query(default=1, ge=1, le=4096, description="tensor-parallel degree"),
    pp: int = Query(default=1, ge=1, le=4096, description="pipeline-parallel degree"),
    T: int = Query(default=4096, ge=1, le=1 << 22),
    B: int = Query(default=1, ge=1, le=65536),
    dtype: str = Query(default="bf16"),
    weights: str | None = Query(default=None, description="serve weights quantized to: int4 int8 f8 … (default: as stored)"),
    headroom: float = Query(default=0.1, ge=0, le=0.9),
    gpu: str | None = Query(default=None, description="GPU preset name (adds a roofline throughput estimate)"),
    x_hf_token: str | None = Header(default=None),
):
    """Serving placement estimate: per-GPU weights / KV / activation bytes for
    a TP × PP layout, which layers land on which stage, whether it fits, and
    the KV-limited maximum context at this batch (design doc §17)."""
    model_id = _check_id(model_id)
    if dtype not in WHATIF_DTYPES:
        raise HTTPException(400, f"dtype must be one of {', '.join(WHATIF_DTYPES)}")
    w = _weights_ok(weights)
    doc = _load_doc(model_id, revision, x_hf_token, request)
    req = PlanRequest(gpus=gpus, gpu_memory_gb=gpu_memory_gb, tp=tp, pp=pp, T=T, B=B, dtype=dtype, weights=w, headroom=headroom)
    out = plan_serving(doc, req).to_dict()
    if gpu:
        tput = estimate_throughput(doc, gpu, tp=tp, T=T, B=B, dtype=dtype, weights=w)
        if tput is None:
            raise HTTPException(400, f"unknown GPU preset '{gpu}'; one of: {', '.join(GPU_SPECS)}")
        out["throughput"] = tput.to_dict()
    return out


@app.get("/api/train/{model_id:path}")
def train(
    model_id: str,
    request: Request,
    revision: str = "main",
    method: str = Query(default="lora", pattern="^(full|lora|qlora)$"),
    optimizer: str = Query(default="adamw", pattern="^(adamw|adamw8bit)$"),
    lora_rank: int = Query(default=16, ge=1, le=1024),
    lora_targets: str = Query(default="attn-mlp", pattern="^(attention|attn-mlp|all-linear)$"),
    gpus: int = Query(default=1, ge=1, le=4096),
    gpu_memory_gb: float = Query(default=80, ge=0, le=100000),
    sharding: str = Query(default="none", pattern="^(none|zero2|zero3)$"),
    T: int = Query(default=2048, ge=1, le=1 << 22),
    B: int = Query(default=1, ge=1, le=65536),
    grad_checkpoint: bool = True,
    flash_attention: bool = True,
    headroom: float = Query(default=0.1, ge=0, le=0.9),
    gpu: str | None = Query(default=None, description="GPU preset name for a speed estimate"),
    x_hf_token: str | None = Header(default=None),
):
    """Fine-tuning memory estimate (design doc §22): full / LoRA / QLoRA,
    optimizer states, activations with/without checkpointing, ZeRO sharding —
    per-GPU bytes, whether it fits, and the largest micro-batch that does."""
    model_id = _check_id(model_id)
    if gpu and gpu not in GPU_SPECS:
        raise HTTPException(400, f"unknown GPU preset '{gpu}'; one of: {', '.join(GPU_SPECS)}")
    doc = _load_doc(model_id, revision, x_hf_token, request)
    req = TrainRequest(
        method=method, optimizer=optimizer, lora_rank=lora_rank, lora_targets=lora_targets,
        gpus=gpus, gpu_memory_gb=gpu_memory_gb, sharding=sharding, T=T, B=B,
        grad_checkpoint=grad_checkpoint, flash_attention=flash_attention, headroom=headroom, gpu=gpu,
    )
    return plan_training(doc, req).to_dict()


@app.get("/api/compare")
def compare_models(
    request: Request,
    a: str = Query(description="model id A"),
    b: str = Query(description="model id B"),
    format: str = Query(default="json", pattern="^(json|md|markdown)$"),
    changed_only: bool = Query(default=True, description="json: omit identical pairs"),
    x_hf_token: str | None = Header(default=None),
):
    """Align two module trees (by path, then role) and list what changed,
    was added, or removed — plus the config diff and `insights`: derived,
    quantified takeaways ("GQA 8/32 vs 4/28 → KV cache per token 2.6× larger")."""
    from modelmap.compare import align, diff_markdown

    a, b = _check_id(a), _check_id(b)
    da = _load_doc(a, "main", x_hf_token, request)
    db = _load_doc(b, "main", x_hf_token, request)
    from modelmap.insights import insights

    al = align(da, db)
    if format != "json":
        return PlainTextResponse(diff_markdown(da, db, al), media_type="text/markdown; charset=utf-8")
    return {"a": a, "b": b, "insights": insights(da, db), **al.to_dict(changed_only=changed_only)}


def _with_cache(entries: list[dict]) -> list[dict]:
    out = []
    for g in entries:
        s = cache.summary(g["id"], "main") if cache.has(g["id"], "main") else None
        out.append({**g, "cached": s is not None, "summary": s})
    return out


@app.get("/api/models")
def models_catalog():
    """The architecture zoo (design doc §23): one row of structural facts per
    cached graph — params, active params, layers/hidden/heads, KV bytes,
    derived tags (moe, mla, gqa, vlm, …) and family."""
    from modelmap.zoo import catalog

    return {"models": catalog()}


@app.get("/api/families")
def families():
    """Curated family pages: title, blurb, ordered lineage members (each with
    its catalog entry when cached)."""
    from modelmap.zoo import families_payload

    return {"families": families_payload()}


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap(request: Request):
    from modelmap.zoo import FAMILIES, catalog

    base = settings.public_url or "https://modelmap.cc"
    urls = [f"{base}/", f"{base}/models"] + [f"{base}/arch/{f['key']}" for f in FAMILIES] + [
        f"{base}/m/{e['model_id']}" for e in catalog() if e.get("model_id") and not str(e["model_id"]).startswith("local:")
    ]
    body = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\">\n"
    body += "".join(f"  <url><loc>{u}</loc></url>\n" for u in urls)
    body += "</urlset>\n"
    return Response(body, media_type="application/xml")


@app.get("/api/gallery")
def gallery():
    fail_fast_once()
    """Trending on the Hub right now (ungated transformers repos, deduped,
    refreshed hourly) plus the classics; each with its cache status."""
    return {"trending": _with_cache(trending()), "classics": _with_cache(CLASSICS)}


# search proxy cache: repeat queries (every visitor types "qwen") stop costing
# Hub API calls, and a rate-limited Hub degrades to stale results, not a 500
_search_cache: dict[tuple[str, int], tuple[float, list]] = {}
_search_lock = threading.Lock()
_search_paused_until = 0.0
_SEARCH_TTL_S = 300
_SEARCH_CACHE_MAX = 4096


@app.get("/api/search")
def search(
    request: Request, q: str = Query(min_length=1), limit: int = Query(default=10, le=50)
):
    ok, retry = _limiter.allow(_client_key(request))
    if not ok:
        raise HTTPException(429, "slow down", headers={"Retry-After": str(int(retry) + 1)})
    key = (q.strip().lower(), limit)
    now = time.time()
    with _search_lock:
        hit = _search_cache.get(key)
    if hit and now - hit[0] < _SEARCH_TTL_S:
        return hit[1]

    def busy(wait: float) -> list:
        if hit is not None:  # stale beats nothing
            return hit[1]
        raise HTTPException(
            503, "the Hugging Face Hub is rate-limiting search right now; try again shortly",
            headers={"Retry-After": str(int(wait) + 1)},
        )

    global _search_paused_until
    if now < _search_paused_until:  # the Hub said how long to stay away
        return busy(_search_paused_until - now)
    from huggingface_hub import HfApi

    # Someone is typing: an answer now, whatever it is. huggingface_hub sleeps
    # out a 429 inside the call, which kept one search in six waiting for more
    # than a minute.
    fail_fast_once()
    try:
        models = list(HfApi(token=settings.hf_token).list_models(search=q, limit=limit, sort="downloads"))
    except Exception as e:
        if is_rate_limited(e):
            wait = hub_rate_limit(e) or 30
            _search_paused_until = now + wait
            return busy(wait)
        if hit is not None:
            return hit[1]
        raise HTTPException(502, "Hub search is unavailable right now; try again shortly")
    out = [
        {"id": m.id, "downloads": m.downloads, "likes": m.likes, "pipeline_tag": m.pipeline_tag}
        for m in models
    ]
    with _search_lock:
        if len(_search_cache) >= _SEARCH_CACHE_MAX:  # bound memory: shed the oldest half
            for k in sorted(_search_cache, key=lambda k: _search_cache[k][0])[: _SEARCH_CACHE_MAX // 2]:
                del _search_cache[k]
        _search_cache[key] = (now, out)
    return out


# ---------------------------------------------------------------- social cards (§25)

_OG_HEADERS = {"Cache-Control": f"public, max-age={24 * 3600}"}


def _og_cached(key: str, render) -> bytes:
    """Render once per content hash; PNGs live next to the graph cache."""
    d = cache.cache_dir() / "og"
    p = d / f"{key}.png"
    try:
        return p.read_bytes()
    except OSError:
        pass
    png = render()
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(png)
        tmp.replace(p)
    except OSError as e:  # read-only disk: serve without caching
        log.warning("og cache write failed: %s", e)
    return png


def _png(png: bytes, cacheable: bool = True) -> Response:
    return Response(png, media_type="image/png", headers=_OG_HEADERS if cacheable else {"Cache-Control": "no-store"})


@app.get("/og/default.png", include_in_schema=False)
def og_default():
    from modelmap.og import render_default_card

    return _png(_og_cached(f"default-v{__version__}", render_default_card))


@app.get("/og/m/{model_id:path}.png", include_in_schema=False)
def og_model(model_id: str):
    """The model's card — from the cache only: a crawler won't wait for an
    extraction, so an unmapped model unfurls into the generic card (uncached,
    so the real one replaces it once somebody has opened the page)."""
    from modelmap.og import render_default_card, render_model_card

    model_id = model_id.strip("/")
    raw = cache.get_bytes(model_id, "main") if not is_local(model_id) else None
    if raw is None:
        return _png(_og_cached(f"default-v{__version__}", render_default_card), cacheable=False)
    key = f"m-v{__version__}-" + hashlib.sha1(raw).hexdigest()[:20]
    return _png(_og_cached(key, lambda: render_model_card(cache.get(model_id, "main"))))


@app.get("/og/arch/{key}.png", include_in_schema=False)
def og_family(key: str):
    from modelmap.og import render_default_card, render_family_card
    from modelmap.zoo import FAMILIES, catalog

    fam = next((f for f in FAMILIES if f["key"] == key), None)
    if fam is None:
        return _png(_og_cached(f"default-v{__version__}", render_default_card), cacheable=False)
    entries = {e["model_id"]: e for e in catalog()}
    sig = hashlib.sha1(repr([(m, (entries.get(m) or {}).get("params_total")) for m in fam["members"]]).encode()).hexdigest()[:16]
    return _png(_og_cached(f"arch-{key}-v{__version__}-{sig}", lambda: render_family_card(fam, entries)))


@app.get("/og/compare.png", include_in_schema=False)
def og_compare(a: str = Query(), b: str = Query()):
    from modelmap.og import render_compare_card, render_default_card

    a, b = a.strip("/"), b.strip("/")
    ra = cache.get_bytes(a, "main") if not is_local(a) else None
    rb = cache.get_bytes(b, "main") if not is_local(b) else None
    if ra is None or rb is None:
        return _png(_og_cached(f"default-v{__version__}", render_default_card), cacheable=False)
    key = f"cmp-v{__version__}-" + hashlib.sha1(ra + rb).hexdigest()[:20]
    return _png(_og_cached(key, lambda: render_compare_card(cache.get(a, "main"), cache.get(b, "main"))))


@app.get("/badge/{model_id:path}.svg", include_in_schema=False)
def badge(model_id: str):
    """README badge: [ modelmap | 8.19B · GQA 4× · 36 layers ] — links to the map."""
    from modelmap.og import badge_svg, badge_value

    model_id = model_id.strip("/")
    svg = badge_svg("modelmap", badge_value(model_id) if not is_local(model_id) else "view architecture")
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=3600"})


_GZIP_TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".json": "application/json"}
_gzipped: dict[Path, tuple[float, bytes]] = {}


def _static_file(p: Path, request: Request, headers: dict[str, str]) -> Response:
    """A file of the SPA build. Text goes out gzipped — nothing in front of the
    app does it (Cloud Run doesn't), and the layout worker alone is 1.4 MB.
    Compressed once per build and kept: the whole set is ~0.6 MB."""
    media = _GZIP_TYPES.get(p.suffix)
    if media is None:
        return FileResponse(p, headers=headers)
    headers = {**headers, "Vary": "Accept-Encoding"}
    if "gzip" not in request.headers.get("accept-encoding", ""):
        return FileResponse(p, headers=headers)
    mtime = p.stat().st_mtime
    hit = _gzipped.get(p)
    if hit is None or hit[0] != mtime:
        import gzip

        hit = _gzipped[p] = (mtime, gzip.compress(p.read_bytes(), 9))
    return Response(hit[1], media_type=media, headers={**headers, "Content-Encoding": "gzip"})


# first path segments that are ours, or that on huggingface.co are not an owner
_NOT_OWNERS = frozenset(
    "m models arch compare api og badge assets fonts docs redoc "
    "datasets spaces papers collections blog learn posts tasks organizations settings".split()
)


def _hub_path(path: str) -> str | None:
    """The model a Hub-shaped path names: swap the host in a model page's URL
    ("/Qwen/Qwen3-8B/tree/main") and you are on its map."""
    owner, _, name = path.strip("/").partition("/")
    if not name or owner.lower() in _NOT_OWNERS or not valid_hub_id(path):
        return None
    return normalize_model_id(path)


_web = Path(__file__).parent / "web"
if (_web / "index.html").exists():  # SPA build output (web/ → npm run build)
    _index_src: dict[str, object] = {"mtime": 0.0, "html": ""}

    def _index_html() -> str:
        # re-read when the build changes (dev: `npm run build` under a running server)
        p = _web / "index.html"
        mtime = p.stat().st_mtime
        if mtime != _index_src["mtime"]:
            _index_src["html"] = p.read_text(encoding="utf-8")
            _index_src["mtime"] = mtime
        return _index_src["html"]  # type: ignore[return-value]

    def _index(request: Request) -> Response:
        """index.html with this URL's og:/twitter: tags — crawlers don't run
        JS, so the unfurl (title, description, card image) is decided here."""
        from modelmap.og import inject_meta, meta_for

        site = settings.public_url or "https://modelmap.cc"
        html = inject_meta(_index_html(), meta_for(request.url.path, dict(request.query_params), site=site))
        return Response(html, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

    # catch-all so client routes like /m/Qwen/Qwen3-8B survive a refresh;
    # /api/* routes are declared above and win
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str, request: Request):
        candidate = (_web / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(_web):
            if candidate.name == "index.html":
                return _index(request)
            # Vite hashes asset filenames → immutable; fonts are stable too
            headers = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if path.startswith(("assets/", "fonts/"))
                else {"Cache-Control": "no-cache"}
            )
            return _static_file(candidate, request, headers)
        if model_id := _hub_path(path):
            query = f"?{request.url.query}" if request.url.query else ""
            return RedirectResponse(f"/m/{quote(model_id, safe='/:')}{query}")
        return _index(request)

else:  # installed from git: the build is not in the repository

    @app.get("/", include_in_schema=False)
    def no_spa():
        return PlainTextResponse(
            "modelmap's API is running (see /docs), but this install carries no web UI: it was not built.\n"
            "From a checkout: cd web && npm install && npm run build — or use the Docker image.\n"
        )
