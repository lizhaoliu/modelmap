import pytest

from modelmap.hubio import with_retries


def test_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setattr("modelmap.hubio.time.sleep", lambda _: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("refused")
        return "ok"

    assert with_retries(flaky) == "ok"
    assert len(calls) == 3


def test_gives_up_after_attempts(monkeypatch):
    monkeypatch.setattr("modelmap.hubio.time.sleep", lambda _: None)

    def always_down():
        raise ConnectionError("refused")

    with pytest.raises(ConnectionError):
        with_retries(always_down, attempts=3)


def test_non_transport_errors_raise_immediately():
    calls = []

    def not_found():
        calls.append(1)
        raise ValueError("404 is an answer, not flakiness")

    with pytest.raises(ValueError):
        with_retries(not_found)
    assert len(calls) == 1


def test_short_hub_rate_limits_are_waited_out(monkeypatch):
    from modelmap import hubio

    monkeypatch.setattr(hubio.time, "sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("429 Too Many Requests: rate limit. Retry after 3 seconds")
        return "ok"

    assert hubio.with_retries(fn) == "ok" and len(calls) == 2
    # long waits are not absorbed: the server reports them instead
    def long_wait():
        raise RuntimeError("429 Too Many Requests: rate limit. Retry after 86 seconds")

    import pytest
    with pytest.raises(RuntimeError):
        hubio.with_retries(long_wait)


# ---------------------------------------------------------------- is_auth_error


def test_auth_error_by_exception_type():
    from modelmap.hubio import is_auth_error

    GatedRepoError = type("GatedRepoError", (Exception,), {})
    assert is_auth_error(GatedRepoError("403 Client Error"))


def test_auth_error_through_the_cause_chain():
    """transformers wraps the hub's GatedRepoError in a plain OSError; the
    detector must walk __cause__/__context__ to find it."""
    from modelmap.hubio import is_auth_error

    GatedRepoError = type("GatedRepoError", (Exception,), {})
    try:
        try:
            raise GatedRepoError("401 Client Error")
        except GatedRepoError as inner:
            raise OSError("could not load config") from inner
    except OSError as e:
        assert is_auth_error(e)


def test_auth_error_by_message():
    from modelmap.hubio import is_auth_error

    assert is_auth_error(OSError("You are trying to access a gated repo."))
    assert is_auth_error(OSError("401 Client Error for url https://huggingface.co/x/y"))
    assert not is_auth_error(OSError("404 Repository Not Found"))
    assert not is_auth_error(ValueError("model type `breeze` is unknown"))
    assert not is_auth_error(None)


# ------------------------------------------------------------ Hub 429 fail-fast


def _hub_saying_429(retry_after: str | None = "281", ratelimit: str | None = None):
    """A canned Hub: every request is a 429 with the given headers."""
    from modelmap.hubio import hub_httpx

    httpx = hub_httpx()  # the Hub client's own module (httpx2 on hub 2.x)

    def handler(request):
        headers = {}
        if retry_after is not None:
            headers["Retry-After"] = retry_after
        if ratelimit is not None:
            headers["ratelimit"] = ratelimit
        return httpx.Response(429, headers=headers, json={"error": "you have reached your 'api' rate limit"})

    return httpx.MockTransport(handler)


def _client_over(transport):
    from modelmap import hubio

    client = hubio._hub_client()
    client._transport = transport  # the production client, a canned Hub behind it
    return client


def test_retry_after_seconds_reads_both_header_styles():
    from modelmap.hubio import retry_after_seconds

    assert retry_after_seconds({"Retry-After": "90"}) == 90
    assert retry_after_seconds({"retry-after": " 7 "}) == 7
    # IETF ratelimit header: the window resets in 55 s
    assert retry_after_seconds({"ratelimit": '"api";r=0;t=55'}) == 55
    # an HTTP-date Retry-After is not parsed; nothing usable → unknown
    assert retry_after_seconds({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}) is None
    assert retry_after_seconds({}) is None


def test_rate_limit_detection_walks_the_cause_chain():
    from modelmap.hubio import HubRateLimited, hub_rate_limit, is_rate_limited

    try:
        try:
            raise HubRateLimited("429 Too Many Requests: the Hub is rate-limiting HEAD x; retry after 281 seconds")
        except HubRateLimited as inner:
            raise OSError("We couldn't connect to 'https://huggingface.co'") from inner
    except OSError as e:
        assert is_rate_limited(e) and hub_rate_limit(e) == 281
    assert not is_rate_limited(OSError("404 Repository Not Found"))
    assert not is_rate_limited(None)
    # a 429 with no usable wait is still a 429 — the wait is just unknown
    e = RuntimeError("429 Too Many Requests: you have reached your 'api' rate limit.")
    assert is_rate_limited(e) and hub_rate_limit(e) is None


def test_fail_fast_hook_raises_a_picklable_error_carrying_the_wait():
    import pickle

    from modelmap import hubio

    client = _client_over(_hub_saying_429("281"))
    try:
        with pytest.raises(hubio.HubRateLimited) as ei:
            client.head("https://huggingface.co/o/r/resolve/main/config.json")
    finally:
        client.close()
    e = ei.value
    assert "429" in str(e) and "retry after 281 seconds" in str(e)
    # the boundary it has to cross: pickled back to the parent, message intact
    back = pickle.loads(pickle.dumps(e))
    assert isinstance(back, hubio.HubRateLimited) and str(back) == str(e)
    assert hubio.is_rate_limited(back) and hubio.hub_rate_limit(back) == 281
    # too long to absorb in place: with_retries surfaces it (the server's 503)
    assert hubio._rate_limit_wait(back) is None
    # a short window is still waited out in place
    client = _client_over(_hub_saying_429(retry_after=None, ratelimit='"api";r=0;t=3'))
    try:
        with pytest.raises(hubio.HubRateLimited) as ei:
            client.get("https://huggingface.co/api/models/o/r")
    finally:
        client.close()
    assert hubio._rate_limit_wait(ei.value) == 3.0


def test_hub_backoff_does_not_sleep_on_429(monkeypatch):
    """The whole point: huggingface_hub's http_backoff sleeps the Hub's
    Retry-After (minutes, at times) before retrying. With the hook installed
    the call fails in one round trip and never sleeps."""
    import huggingface_hub.utils._http as hf_http
    from huggingface_hub.utils import close_session, http_backoff, set_client_factory

    from modelmap import hubio

    def no_sleep(s):
        raise AssertionError(f"slept {s}s inside a Hub call")

    monkeypatch.setattr(hf_http.time, "sleep", no_sleep)
    set_client_factory(lambda: _client_over(_hub_saying_429("281")))
    try:
        with pytest.raises(hubio.HubRateLimited, match="retry after 281"):
            http_backoff("HEAD", "https://huggingface.co/o/r/resolve/main/config.json")
    finally:
        set_client_factory(hf_http.default_client_factory)
        close_session()


def test_fail_fast_survives_transformers_config_loading(monkeypatch, tmp_path):
    """End to end through the path production hit: AutoConfig → cached_file →
    hf_hub_download → HEAD config.json → 429. transformers wraps hub errors
    in a plain OSError; the 429 and its wait must stay findable."""
    pytest.importorskip("transformers")
    import huggingface_hub.utils._http as hf_http
    from huggingface_hub.utils import close_session, set_client_factory

    from modelmap import hubio

    def no_sleep(s):
        raise AssertionError(f"slept {s}s inside a Hub call")

    monkeypatch.setattr(hf_http.time, "sleep", no_sleep)
    set_client_factory(lambda: _client_over(_hub_saying_429("281")))
    try:
        from transformers import AutoConfig

        with pytest.raises(Exception) as ei:
            AutoConfig.from_pretrained("modelmap-tests/never-cached", cache_dir=str(tmp_path))
    finally:
        set_client_factory(hf_http.default_client_factory)
        close_session()
    assert hubio.is_rate_limited(ei.value), repr(ei.value)
    assert hubio.hub_rate_limit(ei.value) == 281


# ------------------------------------------------ whose token answers a visitor


def _hub_headers_in_a_fresh_server(tmp_path, code_before="", **env):
    """What a just-imported modelmap.server would send the Hub, measured in
    its own interpreter (the switch is process-wide, and import-time)."""
    import os
    import subprocess
    import sys

    code = code_before + (
        "import os, modelmap.server\n"
        "from huggingface_hub.utils import build_hf_headers\n"
        "print(build_hf_headers().get('authorization'))\n"
        "print(build_hf_headers(token='hf_explicit').get('authorization'))\n"
        "print(os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN'))\n"
    )
    e = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "MODELMAP_ALLOW_LOCAL", "MODELMAP_HF_TOKEN")}
    e.update(HF_TOKEN="hf_ambient", MODELMAP_CACHE=str(tmp_path), **env)
    out = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-600:]
    return out.stdout.strip().splitlines()[-3:]


def test_a_hosted_server_does_not_answer_with_the_machines_own_hub_login(tmp_path):
    """settings.hf_token is "deliberately not read from HF_TOKEN" — but
    huggingface_hub reads HF_TOKEN (and a saved `hf auth login`) by itself
    for every call made without a token. A local server on this branch mapped
    a gated repo that production, with no login, correctly called gated: on a
    public host that is the operator's gated and private repos, mapped and
    cached for every visitor."""
    # hosted (not loopback): the ambient login is not sent, an explicit token still is,
    # and the environment says so to every worker spawned later
    assert _hub_headers_in_a_fresh_server(tmp_path) == ["None", "Bearer hf_explicit", "1"]
    # …whichever of the two was imported first
    assert _hub_headers_in_a_fresh_server(tmp_path, code_before="import huggingface_hub.constants\n")[0] == "None"
    # local mode — loopback, the machine's owner: the login works, as it does for the CLI
    assert _hub_headers_in_a_fresh_server(tmp_path, MODELMAP_ALLOW_LOCAL="1") == ["Bearer hf_ambient", "Bearer hf_explicit", "None"]
