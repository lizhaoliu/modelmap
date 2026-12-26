"""Retry wrapper for Hub metadata calls, and the Hub-429 fail-fast hook.

Header sweeps make dozens-to-hundreds of ranged requests; an occasional
connection gets refused or times out mid-burst. Retry transport-level
failures with exponential backoff — never HTTP-level errors (404/403/gated
are real answers, not flakiness).

A Hub 429 is its own case. huggingface_hub honours the Hub's `Retry-After`
by sleeping it out inside the call — 45–281 s observed in production on a
shared egress IP — which inside a pool worker means the server's wall-clock
budget expires first and a visitor gets a 504 for a two-second model.
`fail_fast_on_hub_429` turns that into an immediate `HubRateLimited` so the
server can answer 503 + Retry-After honestly, and `with_retries` still
absorbs the short waits in place.
"""

from __future__ import annotations

import functools
import logging
import re
import threading
import time
from typing import Any, Callable, Mapping, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


def hub_httpx():
    """The httpx-compatible module huggingface_hub's client is built from:
    `httpx2` since huggingface_hub 2.x, `httpx` before. Their APIs match but
    their classes do not mix — a transport, response or exception from one is
    a stranger to the other — so anything that touches the Hub's own client
    (the fail-fast hook, its tests) must come from this module."""
    try:
        import httpx2

        return httpx2
    except ImportError:
        import httpx

        return httpx


def _transport_errors() -> tuple[type[BaseException], ...]:
    errs: list[type[BaseException]] = [ConnectionError, TimeoutError]
    # both generations: the Hub's client raises httpx2's errors, our own GGUF
    # range reader (gguf.py) still raises httpx's
    for name in ("httpx", "httpx2"):
        try:
            errs.append(__import__(name).TransportError)
        except ImportError:
            pass
    try:
        import requests

        errs.append(requests.exceptions.ConnectionError)
        errs.append(requests.exceptions.Timeout)
    except ImportError:
        pass
    return tuple(errs)


def is_auth_error(e: BaseException | None) -> bool:
    """True when an exception (or anything in its cause chain) is the Hub
    refusing access: a gated repo awaiting license acceptance, or a request
    that needs a token. These must surface to the caller with their original
    message — the fallback ladder degrading them into "no safetensors headers"
    hides the one thing the user can actually fix."""
    for cur in _chain(e):
        if type(cur).__name__ == "GatedRepoError":
            return True
        low = str(cur).lower()
        if "gated" in low or ("401" in low and "huggingface.co" in low):
            return True
    return False


def _chain(e: BaseException | None):
    seen: set[int] = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


# ------------------------------------------------------------------ Hub 429s

MAX_RATE_LIMIT_WAIT_S = 20.0

_RETRY_AFTER_RE = re.compile(r"retry after (\d+)")


def explicit_tokens_only() -> None:
    """Stop huggingface_hub from sending this machine's own Hub login.

    Every Hub call made without a token falls back to `HF_TOKEN` or the file
    `hf auth login` wrote. On a laptop that is the point. On a server that
    answers strangers it means the operator's gated and private repos are
    mapped for — and cached for — every visitor, by a token nobody chose to
    give the server. This turns the fallback off for this process and,
    through the environment, for the workers it spawns; a token passed
    explicitly (MODELMAP_HF_TOKEN, a request's X-HF-Token) is unaffected."""
    import os
    import sys

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # read when huggingface_hub is first imported
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:  # already imported: the flag is looked up on the module at call time
        constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True


class HubRateLimited(RuntimeError):
    """The Hub answered 429 and we are not waiting it out in place.

    Raised from the shared client's response hook (`fail_fast_on_hub_429`)
    and by the GGUF fetcher, and re-raised at the top of a worker's exception
    chain by the server. Deliberately a plain single-message exception: it
    crosses the worker boundary by pickling, which keeps `args` and drops
    `__cause__`, so everything the parent needs is in the message —
    "429 Too Many Requests … retry after N seconds"."""


def _looks_rate_limited(msg: str) -> bool:
    low = msg.lower()
    # huggingface_hub says "rate limit"; a raw httpx 429 says "Too Many Requests"
    return "429" in msg and ("rate limit" in low or "rate-limit" in low or "too many requests" in low)


def is_rate_limited(e: BaseException | None) -> bool:
    """True when `e`, or anything in its cause chain, is a Hub 429. Walks
    the chain because transformers wraps hub errors in a plain OSError."""
    return any(_looks_rate_limited(str(cur)) for cur in _chain(e))


def hub_rate_limit(e: BaseException | None) -> int | None:
    """Seconds the Hub asked us to wait, read off the first rate-limit message
    in the cause chain; None when unknown or when `e` is not a 429 at all."""
    for cur in _chain(e):
        msg = str(cur)
        if _looks_rate_limited(msg):
            m = _RETRY_AFTER_RE.search(msg.lower())
            return int(m.group(1)) if m else None
    return None


def rate_limited_url(e: BaseException | None) -> str | None:
    """"GET https://…" of the request the Hub refused, when the chain tells."""
    for cur in _chain(e):
        m = re.search(r"rate-limiting ((?:GET|HEAD|POST) \S+?)(?:;|$|\s)", str(cur))
        if m:
            return m.group(1)
    return None


def retry_after_seconds(headers: Mapping[str, str]) -> int | None:
    """How long a 429 asks us to wait: `Retry-After` in its delay-seconds
    form, else the IETF `ratelimit` header's reset; None when neither is
    usable (an HTTP-date Retry-After is not parsed)."""
    for k, v in headers.items():
        if k.lower() == "retry-after" and v.strip().isdigit():
            return int(v.strip())
    try:
        from huggingface_hub.utils import parse_ratelimit_headers

        info = parse_ratelimit_headers(headers)
    except Exception:  # older hub, or a header it can't parse
        return None
    reset = getattr(info, "reset_in_seconds", None)
    return int(reset) if reset is not None else None


def _fail_fast_on_429(response) -> None:
    """Response hook on the Hub's client: a 429 becomes `HubRateLimited`
    before huggingface_hub's backoff can sleep on it. Raising here makes the
    client close the response, and the exception carries no socket — it
    pickles."""
    if response.status_code != 429:
        return
    wait = retry_after_seconds(response.headers)
    req = response.request
    msg = f"429 Too Many Requests: the Hub is rate-limiting {req.method} {req.url}"
    if wait is not None:
        msg += f"; retry after {wait} seconds"
    raise HubRateLimited(msg)


def _hub_client():
    """huggingface_hub's own default client (request-id + offline hooks,
    redirects, no timeout) with the fail-fast response hook added."""
    try:
        from huggingface_hub.utils._http import default_client_factory

        client = default_client_factory()
    except ImportError:  # the factory moved: rebuild the essentials
        log.warning("huggingface_hub.default_client_factory not found; using a bare client")
        client = hub_httpx().Client(follow_redirects=True, timeout=None)
    hooks = dict(client.event_hooks)
    hooks["response"] = [*hooks.get("response", []), _fail_fast_on_429]
    client.event_hooks = hooks
    return client


def fail_fast_on_hub_429() -> None:
    """Make every huggingface_hub call in this process raise `HubRateLimited`
    the moment the Hub answers 429, instead of sleeping out its Retry-After
    inside the call. The server installs this in each extraction worker; a
    CLI user who would rather wait keeps huggingface_hub's default."""
    from huggingface_hub.utils import set_client_factory

    set_client_factory(_hub_client)


def _rate_limit_wait(e: BaseException) -> float | None:
    """Seconds the Hub asks us to wait on a 429, when that wait is short enough
    to absorb inside the request; None for anything else."""
    if not is_rate_limited(e):
        return None
    wait = hub_rate_limit(e)
    wait = float(wait) if wait is not None else 5.0
    return wait if wait <= MAX_RATE_LIMIT_WAIT_S else None


@functools.lru_cache(maxsize=1)
def fail_fast_once() -> None:
    """`fail_fast_on_hub_429` for the server's own process, on its first Hub
    call: importing huggingface_hub at startup would slow every cold start,
    and installing the hook again would drop the open connections."""
    fail_fast_on_hub_429()


# ------------------------------------------------- asking the Hub for less
#
# The Hub counts requests per five minutes in classes: 500 API calls and 3,000
# file requests for an anonymous IP, which a hosted server shares with
# strangers. So a file request is preferred to an API call wherever it says
# the same, and what one API call answered is not asked again.

_COMMIT = re.compile(r"[0-9a-f]{40}")
_INFO_TTL_S = 120.0
_infos: dict[tuple, tuple[float, Any]] = {}
_infos_lock = threading.Lock()


def repo_info(repo: str, revision: str = "main", token: str | None = None):
    """The Hub's record of a repo: files with sizes, tags, commit. One API
    call, kept for the length of an extraction, which needs it up to four times."""
    from huggingface_hub import HfApi

    key = (repo, revision, token)
    with _infos_lock:
        hit = _infos.get(key)
    if hit and time.monotonic() - hit[0] < _INFO_TTL_S:
        return hit[1]
    info = with_retries(lambda: HfApi(token=token).model_info(repo, revision=revision, files_metadata=True))
    with _infos_lock:
        while len(_infos) >= 8:
            _infos.pop(next(iter(_infos)))
        _infos[key] = (time.monotonic(), info)
        if getattr(info, "sha", None):  # the same record under the name the rest of the extraction uses
            _infos[(repo, info.sha, token)] = _infos[key]
    return info


def repo_files(repo: str, revision: str = "main", token: str | None = None) -> list[str]:
    return [s.rfilename for s in repo_info(repo, revision, token).siblings or []]


def commit_of(repo: str, revision: str = "main", token: str | None = None) -> str:
    """The commit `revision` points to, read off a file request: every answer
    about a file names it, "no such file" included. transformers asks the API
    for it on each load unless it is given one. Best effort: whatever goes
    wrong here, the load itself will say it better."""
    if _COMMIT.fullmatch(revision):
        return revision
    with _infos_lock:
        hit = _infos.get((repo, revision, token))
    if hit and getattr(hit[1], "sha", None):
        return hit[1].sha
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        try:
            sha = get_hf_file_metadata(hf_hub_url(repo, "config.json", revision=revision), token=token).commit_hash
        except Exception as e:
            sha = getattr(getattr(e, "response", None), "headers", {}).get("x-repo-commit")
        return sha if sha and _COMMIT.fullmatch(sha) else revision
    except Exception:
        return revision


def with_retries(fn: Callable[[], T], attempts: int = 3, base_delay: float = 0.5) -> T:
    retryable = _transport_errors()
    last: BaseException | None = None
    for i in range(attempts):
        try:
            return fn()
        except retryable as e:  # noqa: PERF203
            last = e
            if i < attempts - 1:
                delay = base_delay * (2**i)
                log.warning("transient hub error (%s); retrying in %.1fs", type(e).__name__, delay)
                time.sleep(delay)
        except Exception as e:
            # a short Hub rate-limit window is worth waiting out once; longer
            # ones surface to the caller (the server turns them into a 503)
            wait = _rate_limit_wait(e)
            if wait is None or i >= attempts - 1:
                raise
            last = e
            log.warning("hub rate limit; waiting %.0fs", wait)
            time.sleep(wait + 0.5)
    assert last is not None
    raise last
