"""Server behavior: cache wire format, de-dup, back-pressure, rate limit, validation."""

import concurrent.futures
import gzip
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import modelmap.server as server
from modelmap import cache


def _doc(model_id: str) -> dict:
    return {
        "schema_version": 1, "model_id": model_id, "revision": "main", "fidelity": "full",
        "architecture": "T", "params_total": 42, "config": {}, "nodes": [], "repeats": [],
        "edges": [], "trace": [], "notes": [],
    }


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))
    calls = []
    lock = threading.Lock()

    def fake_extract(model_id, revision, token, allow_local=False, trust_remote_code=False):
        with lock:
            calls.append(model_id)
        time.sleep(0.15)  # long enough for concurrent requests to pile up
        return _doc(model_id)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    monkeypatch.setattr(server, "_extract_job", fake_extract)
    monkeypatch.setattr(server, "_get_pool", lambda: pool)
    monkeypatch.setattr(server, "_reset_pool", lambda: None)
    monkeypatch.setattr(server, "_limiter", server.RateLimiter(per_min=600, burst=100))
    server._inflight.clear()
    with TestClient(server.app) as c:
        c.calls = calls
        yield c
    pool.shutdown(wait=False)


def test_bad_model_id_rejected(client):
    assert client.get("/api/graph/bad id/x").status_code == 400
    assert client.get("/api/graph/:::").status_code == 400
    assert client.get("/api/graph/gpt2").status_code == 200  # legacy top-level ids are valid


def test_pasted_shapes_normalize_onto_one_cache_entry(client):
    """URLs, ollama-style ids and typographic dashes are what people actually
    paste; they must resolve — and land on the canonical id's cache entry."""
    assert client.get("/api/graph/https://huggingface.co/o/name/tree/main").status_code == 200
    assert client.get("/api/graph/hf.co/o/name").status_code == 200
    assert client.get("/api/graph/o/na‑me").status_code == 200  # non-breaking hyphen
    assert client.calls.count("o/name") == 1  # both URL spellings, one extraction
    assert "o/na-me" in client.calls


def test_extract_then_serve_pregzipped_with_etag(client):
    r = client.get("/api/graph/o/m", headers={"accept-encoding": "identity"})
    assert r.status_code == 200
    assert json.loads(r.content)["model_id"] == "o/m"
    assert cache.has("o/m", "main")
    etag = r.headers["etag"]
    assert r.headers["cache-control"].startswith("public")

    r2 = client.get("/api/graph/o/m", headers={"if-none-match": etag})
    assert r2.status_code == 304

    # cached path: raw gzip bytes, served with Content-Encoding when accepted
    raw = cache.get_bytes("o/m", "main")
    assert raw[:2] == b"\x1f\x8b"
    assert json.loads(gzip.decompress(raw))["model_id"] == "o/m"
    assert client.calls == ["o/m"]  # second request never re-extracted


def test_concurrent_requests_share_one_extraction(client):
    def hit():
        return client.get("/api/graph/dedup/x").status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        codes = list(ex.map(lambda _: hit(), range(6)))
    assert codes == [200] * 6
    assert client.calls.count("dedup/x") == 1


def test_backpressure_returns_429(client, monkeypatch):
    monkeypatch.setattr(server.settings, "max_inflight", 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(lambda i=i: client.get(f"/api/graph/bp/m{i}").status_code) for i in range(3)]
        codes = sorted(f.result() for f in futs)
    assert codes[0] == 200 and 429 in codes


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(server, "_limiter", server.RateLimiter(per_min=60, burst=2))
    assert client.get("/api/graph/rl/a").status_code == 200
    assert client.get("/api/graph/rl/b").status_code == 200
    r = client.get("/api/graph/rl/c")
    assert r.status_code == 429 and "retry-after" in r.headers
    # cached models are never rate limited
    assert client.get("/api/graph/rl/a").status_code == 200


def test_tokened_requests_bypass_cache_and_are_private(client):
    r = client.get("/api/graph/priv/m", headers={"x-hf-token": "hf_secret"})
    assert r.status_code == 200
    assert r.headers["cache-control"] == "private, no-store"
    assert not cache.has("priv/m", "main")


def test_gallery_and_health(client, monkeypatch):
    import modelmap.server as srv
    monkeypatch.setattr(srv, "trending", lambda: [{"id": "t/one", "pipeline_tag": "text-generation", "architecture": "X"}])
    g = client.get("/api/gallery").json()
    assert set(g) == {"trending", "classics"}
    assert {"id", "blurb", "cached", "summary"} <= set(g["classics"][0])
    assert g["trending"][0]["id"] == "t/one" and g["trending"][0]["cached"] is False
    h = client.get("/api/health").json()
    assert h["ok"] and "cache_entries" in h and "inflight" in h


def test_cache_paths_keep_model_and_revision(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))
    cache.put("Qwen/Qwen3.8-27B", "main", _doc("Qwen/Qwen3.8-27B"))
    cache.put("Qwen/Qwen3.8-27B", "v2", _doc("Qwen/Qwen3.8-27B"))
    files = sorted(p.name for p in tmp_path.glob("*.json.gz"))
    assert len(files) == 2 and all(f.startswith("Qwen--Qwen3.8-27B.") for f in files)
    assert cache.has("Qwen/Qwen3.8-27B", "v2") and not cache.has("Qwen/Qwen3.8-27B", "other")


def test_broken_pool_is_rebuilt_on_submit(client, monkeypatch):
    """A worker that died (memory cap, native fault) must not 500 every later request."""
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def submit(self, *a, **k):
            raise BrokenProcessPool("child died")

    good = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    state = {"pool": Broken(), "resets": 0}
    monkeypatch.setattr(server, "_get_pool", lambda: state["pool"])

    def reset():
        state["resets"] += 1
        state["pool"] = good

    monkeypatch.setattr(server, "_reset_pool", reset)
    assert client.get("/api/graph/broken/pool").status_code == 200
    assert state["resets"] == 1
    good.shutdown(wait=False)


# ---------------------------------------------------------------- public API (§16)

FIX = __import__("pathlib").Path(__file__).parent.parent / "web" / "tests" / "fixtures"


def _fixture(name: str) -> dict:
    return json.loads(gzip.decompress((FIX / f"{name}.graph.json.gz").read_bytes()))


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Client whose extractor serves the real qwen fixtures for two ids."""
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))
    docs = {"Qwen/Qwen3-8B": _fixture("qwen3-8b"), "Qwen/Qwen2.5-7B": _fixture("qwen2.5-7b")}

    def fake_extract(model_id, revision, token, allow_local=False, trust_remote_code=False):
        if model_id in docs:
            return docs[model_id]
        if model_id.startswith("local:"):
            if not allow_local:
                raise ValueError("local paths are not enabled on this server")
            return _doc(model_id)
        return _doc(model_id)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    monkeypatch.setattr(server, "_extract_job", fake_extract)
    monkeypatch.setattr(server, "_get_pool", lambda: pool)
    monkeypatch.setattr(server, "_reset_pool", lambda: None)
    monkeypatch.setattr(server, "_limiter", server.RateLimiter(per_min=600, burst=100))
    server._inflight.clear()
    with TestClient(server.app) as c:
        yield c
    pool.shutdown(wait=False)


def test_summary_endpoint(api):
    r = api.get("/api/summary/Qwen/Qwen3-8B?T=8192")
    assert r.status_code == 200
    s = r.json()
    assert s["layers"] == 36 and s["params_total"] == 8190735360
    assert s["cost"]["kv_bytes_at_T"] == 36 * 2 * 8 * 128 * 2 * 8192
    assert s["urls"]["explore"] == "/m/Qwen/Qwen3-8B"
    assert api.get("/api/summary/Qwen/Qwen3-8B?dtype=q4").status_code == 400
    # CORS: any origin may read
    r = api.get("/api/summary/Qwen/Qwen3-8B", headers={"Origin": "https://example.org"})
    assert r.headers.get("access-control-allow-origin") == "*"


def test_export_endpoint_formats(api):
    r = api.get("/api/export/Qwen/Qwen3-8B?format=csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert r.text.splitlines()[0].startswith("module,kind,class") and "q_proj" in r.text
    r = api.get("/api/export/Qwen/Qwen3-8B?format=md&T=1024&download=1")
    assert r.status_code == 200 and r.text.startswith("# Qwen/Qwen3-8B")
    assert "attachment" in r.headers["content-disposition"] and "Qwen--Qwen3-8B.md" in r.headers["content-disposition"]
    r = api.get("/api/export/Qwen/Qwen3-8B?format=dot")
    assert r.text.startswith("digraph")
    r = api.get("/api/export/Qwen/Qwen3-8B?format=json")
    assert r.json()["model_id"] == "Qwen/Qwen3-8B"
    assert api.get("/api/export/Qwen/Qwen3-8B?format=xlsx").status_code == 422


def test_plan_endpoint(api):
    r = api.get("/api/plan/Qwen/Qwen3-8B?gpus=2&gpu_memory_gb=24&tp=1&pp=2&T=4096")
    assert r.status_code == 200
    p = r.json()
    assert p["fits"] is True and len(p["stages"]) == 2
    assert p["stages"][0]["layers"][0] == 0 and p["stages"][1]["layers"][1] == 35
    assert p["max_context_tokens"] > 4096
    assert api.get("/api/plan/Qwen/Qwen3-8B?dtype=nope").status_code == 400


def test_compare_endpoint(api):
    r = api.get("/api/compare?a=Qwen/Qwen2.5-7B&b=Qwen/Qwen3-8B")
    assert r.status_code == 200
    d = r.json()
    assert d["counts"]["removed"] == 0 and d["counts"]["added"] > 0
    assert any(c["field"] == "num_hidden_layers" and c["b"] == "36" for c in d["config_diff"])
    assert all(p["status"] != "same" for p in d["pairs"])
    # takeaways (§27): derived sentences ride along with the alignment
    topics = {i["topic"]: i["text"] for i in d["insights"]}
    assert "2.6× larger" in topics["attention"] and topics["qk_norm"].startswith("B adds per-head RMSNorm")
    r = api.get("/api/compare?a=Qwen/Qwen2.5-7B&b=Qwen/Qwen3-8B&format=md")
    assert r.headers["content-type"].startswith("text/markdown") and "q_norm" in r.text
    assert "## Takeaways" in r.text and "KV cache per token 144 KB vs 56.0 KB" in r.text
    assert api.get("/api/compare?a=bad id&b=x").status_code == 400


def test_variant_ids_and_local_ids(api, monkeypatch):
    # owner/name:variant is a valid id (GGUF quant selector)
    assert api.get("/api/graph/Qwen/Qwen3-8B-GGUF:Q8_0").status_code == 200
    # local paths are refused unless enabled (403, not a Hub lookup)
    assert api.get("/api/graph/local:/tmp/x").status_code == 403
    monkeypatch.setattr(server.settings, "allow_local", True)
    import os, tempfile
    d = tempfile.mkdtemp()
    r = api.get(f"/api/graph/local:{d}")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "private, no-store"  # local docs are never cached
    assert api.get("/api/graph/local:/definitely/not/here").status_code == 404


def test_frame_policy_and_spa(api):
    # API responses refuse framing; the SPA (if built) may be embedded anywhere
    assert api.get("/api/health").headers.get("x-frame-options") == "SAMEORIGIN"
    r = api.get("/m/Qwen/Qwen3-8B?embed=1")
    if r.status_code == 200 and "text/html" in r.headers.get("content-type", ""):
        assert "x-frame-options" not in r.headers


def test_hub_rate_limit_maps_to_503_with_retry_after(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))

    def angry(model_id, revision, token, allow_local=False, trust_remote_code=False):
        raise RuntimeError("HfHubHTTPError: 429 Too Many Requests: you have reached your 'api' rate limit.\nRetry after 86 seconds (0/500 requests remaining)")

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(server, "_extract_job", angry)
    monkeypatch.setattr(server, "_get_pool", lambda: pool)
    monkeypatch.setattr(server, "_reset_pool", lambda: None)
    monkeypatch.setattr(server, "_limiter", server.RateLimiter(per_min=600, burst=100))
    server._inflight.clear()
    with TestClient(server.app) as c:
        r = c.get("/api/graph/some/model")
    assert r.status_code == 503 and r.headers["retry-after"] == "86" and "token" in r.json()["detail"]
    pool.shutdown(wait=False)


def test_train_endpoint_and_plan_throughput(api):
    r = api.get("/api/train/Qwen/Qwen3-8B?method=qlora&lora_rank=16&gpus=1&gpu_memory_gb=24&T=2048")
    assert r.status_code == 200
    d = r.json()
    assert d["fits"] is True and round(d["trainable_params"] / 1e6, 1) == 43.6
    assert d["max_microbatch"] >= 8
    r = api.get("/api/train/Qwen/Qwen3-8B?method=full&gpus=1&gpu_memory_gb=24&T=2048")
    assert r.json()["fits"] is False
    assert api.get("/api/train/Qwen/Qwen3-8B?method=galore").status_code == 422
    assert api.get("/api/train/Qwen/Qwen3-8B?gpu=GTX+9999").status_code == 400
    # serve plan with a named GPU adds throughput
    r = api.get("/api/plan/Qwen/Qwen3-8B?gpus=1&gpu_memory_gb=80&gpu=A100+80GB&T=4096")
    t = r.json()["throughput"]
    assert 65 < t["decode_tok_per_sec_b1"] < 80 and t["gpu"] == "A100 80GB"
    assert api.get("/api/plan/Qwen/Qwen3-8B?gpu=nope").status_code == 400


def test_og_cards_and_meta_tags(api):
    # cards come from the cache only (a crawler won't wait for an extraction)
    r = api.get("/og/m/Qwen/Qwen3-8B.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.headers["cache-control"] == "no-store"
    api.get("/api/graph/Qwen/Qwen3-8B")  # now cached
    r2 = api.get("/og/m/Qwen/Qwen3-8B.png")
    assert r2.status_code == 200 and "max-age" in r2.headers["cache-control"] and r2.content != r.content
    assert r2.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert api.get("/og/m/Qwen/Qwen3-8B.png").content == r2.content  # disk-cached render
    assert api.get("/og/default.png").status_code == 200
    assert api.get("/og/arch/qwen.png").status_code == 200
    api.get("/api/graph/Qwen/Qwen2.5-7B")
    assert api.get("/og/compare.png?a=Qwen/Qwen2.5-7B&b=Qwen/Qwen3-8B").headers["content-type"] == "image/png"
    # the SPA shell carries the page's tags (only when the web build is present)
    r = api.get("/m/Qwen/Qwen3-8B?lens=kv")
    if "text/html" in r.headers.get("content-type", ""):
        assert '<meta property="og:image" content="https://modelmap.cc/og/m/Qwen/Qwen3-8B.png" />' in r.text
        assert "<title>Qwen/Qwen3-8B — architecture map</title>" in r.text
        assert "8.19B params" in r.text  # cached summary feeds the description
        assert '<link rel="canonical" href="https://modelmap.cc/m/Qwen/Qwen3-8B" />' in r.text
        assert "<title>modelmap</title>" in api.get("/").text


# ------------------------------------------------------------- search proxy (M19)


def test_search_caches_and_serves_stale_on_hub_429(client, monkeypatch):
    from huggingface_hub import HfApi

    hits = [SimpleNamespace(id="Qwen/Qwen3-8B", downloads=1, likes=2, pipeline_tag="text-generation")]
    calls = []

    def fake_list_models(self, **kw):
        calls.append(kw)
        return iter(hits)

    server._search_cache.clear()
    monkeypatch.setattr(HfApi, "list_models", fake_list_models)
    r = client.get("/api/search?q=qwen")
    assert r.status_code == 200 and r.json()[0]["id"] == "Qwen/Qwen3-8B"
    r = client.get("/api/search?q=QWEN")  # case-insensitive cache hit
    assert r.status_code == 200
    assert len(calls) == 1

    # the Hub starts rate-limiting: cached queries keep working (stale), and
    # uncached ones get a friendly 503 with Retry-After, never a raw 500
    def rate_limited(self, **kw):
        raise RuntimeError("429 Client Error: Too Many Requests for url https://huggingface.co/api/models")

    monkeypatch.setattr(HfApi, "list_models", rate_limited)
    monkeypatch.setattr("modelmap.hubio.time.sleep", lambda s: pytest.fail("someone is typing: never wait"))
    monkeypatch.setattr(server, "_search_paused_until", 0.0)
    server._search_cache[("qwen", 10)] = (0.0, [{"id": "stale"}])  # expired entry
    r = client.get("/api/search?q=qwen")
    assert r.status_code == 200 and r.json() == [{"id": "stale"}]
    server._search_cache.clear()
    r = client.get("/api/search?q=nocache")
    assert r.status_code == 503
    assert "rate-limiting" in r.json()["detail"]
    assert r.headers.get("retry-after")
    # and the Hub is left alone until it said we may come back
    monkeypatch.setattr(HfApi, "list_models", lambda self, **kw: pytest.fail("asked again too soon"))
    assert client.get("/api/search?q=another").status_code == 503
    monkeypatch.setattr(server, "_search_paused_until", 0.0)
    monkeypatch.setattr(HfApi, "list_models", fake_list_models)
    assert client.get("/api/search?q=another").status_code == 200


_GATED_401 = (
    "401 Client Error. (Request ID: Root=1-6b144e9e-22a6d4265830{mid}6011386f;4334df28-a0ec-4aaa-9784-0242d2e24a3f)\n\n"
    "Cannot access gated repo for url https://huggingface.co/o/{repo}/resolve/main/model.safetensors.\n"
    "Access to model o/{repo} is restricted. You must have access to it and be authenticated to access it. Please log in."
)


def test_a_404_inside_a_request_id_or_a_model_name_is_not_a_missing_repo(client, monkeypatch):
    """`"404" in msg` decided "not found on the Hub". Every Hub error quotes a
    request id of random hex, so now and then a gated repo was answered with
    "not found — if it is private, add your token": the wrong fix, for a repo
    whose page is one click away. A model with 404 in its name got it always."""
    def gated(mid, repo):
        def job(model_id, revision, token, allow_local=False, trust_remote_code=False):
            raise RuntimeError("GatedRepoError: " + _GATED_401.format(mid=mid, repo=repo))
        return job

    monkeypatch.setattr(server, "_extract_job", gated("404d", "gated-a"))  # 404 in the request id
    r = client.get("/api/graph/o/gated-a")
    assert r.status_code == 403 and "gated repo" in r.json()["detail"]
    monkeypatch.setattr(server, "_extract_job", gated("42dd", "gpt-404"))  # 404 in the model's name
    r = client.get("/api/graph/o/gpt-404")
    assert r.status_code == 403 and "gated repo" in r.json()["detail"]

    # the real ones still are: by type, by a type flattened into the message, by status
    assert server._says_not_found("RepositoryNotFoundError", "401 Client Error. Repository Not Found for url …")
    assert server._says_not_found("RuntimeError", "EntryNotFoundError: 404 Client Error. (Request ID: Root=1-aa) Entry Not Found for url …")
    assert server._says_not_found("RuntimeError", "Client error '404 Not Found' for url 'https://huggingface.co/o/x/resolve/main/m.gguf'")
    assert server._says_not_found("OSError", "o/x is not a local folder and is not a valid model identifier listed on 'https://huggingface.co/models'")
    assert server._says_not_found("HTTPError", "HTTP Error 404: Not Found")
    assert not server._says_not_found("RuntimeError", "could not extract 'o/gpt-404': 1404 tensors, 40404 parameters")


def test_bare_401_maps_to_the_gated_message(client, monkeypatch):
    """A gated file read can surface as a plain httpx 401 with no 'gated' or
    'token' in the text; it must still get the actionable 403."""
    def gated_extract(model_id, revision, token, allow_local=False, trust_remote_code=False):
        raise RuntimeError("Client error '401 Unauthorized' for url 'https://huggingface.co/o/gated-gguf/resolve/main/model.gguf'")

    monkeypatch.setattr(server, "_extract_job", gated_extract)
    r = client.get("/api/graph/o/gated-gguf")
    assert r.status_code == 403
    assert "accept its terms" in r.json()["detail"]


def test_unpicklable_worker_exceptions_are_flattened(monkeypatch):
    """An exception that can't pickle must not kill the worker: _extract_job
    flattens it to a plain RuntimeError carrying the original type name."""
    import modelmap.extract as extract_mod

    class Unpicklable(Exception):
        def __init__(self, msg, sock):
            super().__init__(msg)
            self.sock = sock  # e.g. a live SSL stream

    def boom(*a, **k):
        raise Unpicklable("401 gated thing", sock=threading.Lock())

    monkeypatch.setattr(extract_mod, "extract_graph", boom)
    with pytest.raises(RuntimeError, match="Unpicklable: 401 gated thing"):
        server._extract_job("o/m", "main", None)
    # a picklable exception passes through with its type intact
    def clean(*a, **k):
        raise ValueError("plain and picklable")

    monkeypatch.setattr(extract_mod, "extract_graph", clean)
    with pytest.raises(ValueError, match="plain and picklable"):
        server._extract_job("o/m", "main", None)


def test_worker_flattens_a_wrapped_hub_429_for_the_parent(monkeypatch):
    """transformers wraps the 429 in an OSError and pickling drops __cause__:
    the worker must re-raise with the 429 wording (and wait) on top, or the
    parent sees a generic failure and answers 422 instead of 503."""
    import pickle

    def wrapped_429(*a, **k):
        try:
            raise server.HubRateLimited(
                "429 Too Many Requests: the Hub is rate-limiting HEAD https://huggingface.co/o/r/resolve/main/config.json; retry after 281 seconds"
            )
        except server.HubRateLimited as inner:
            raise OSError("We couldn't connect to 'https://huggingface.co' to load the files") from inner

    monkeypatch.setattr("modelmap.extract.extract_graph", wrapped_429)
    with pytest.raises(server.HubRateLimited) as ei:
        server._extract_job("o/r", "main", None)
    back = pickle.loads(pickle.dumps(ei.value))  # the boundary it has to cross
    assert "429" in str(back) and "retry after 281" in str(back)
    assert server.hub_rate_limit(back) == 281


def test_fail_fast_hub_429_maps_to_503_with_its_wait(monkeypatch, tmp_path):
    """The hook's own error, as a worker raises it, becomes the 503 the canary
    and the UI already understand — in milliseconds, not after MODELMAP_TIMEOUT."""
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))

    def limited(model_id, revision, token, allow_local=False, trust_remote_code=False):
        raise server.HubRateLimited(
            "429 Too Many Requests: the Hub is rate-limiting HEAD https://huggingface.co/o/r/resolve/main/config.json; retry after 281 seconds"
        )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(server, "_extract_job", limited)
    monkeypatch.setattr(server, "_get_pool", lambda: pool)
    monkeypatch.setattr(server, "_reset_pool", lambda: None)
    monkeypatch.setattr(server, "_limiter", server.RateLimiter(per_min=600, burst=100))
    server._inflight.clear()
    with TestClient(server.app) as c:
        t0 = time.time()
        r = c.get("/api/summary/o/r")
    assert r.status_code == 503 and r.headers["retry-after"] == "281"
    assert "rate-limiting" in r.json()["detail"] and "281 s" in r.json()["detail"]
    assert time.time() - t0 < 5
    pool.shutdown(wait=False)


# ------------------------------------------------- cache freshness / refresh


def _age(model_id: str, **changes) -> None:
    """Rewrite a cached entry's sidecar (as if it had been written long ago,
    or by another extractor)."""
    mp = cache._meta_path(model_id, "main")
    meta = json.loads(mp.read_text())
    meta.update(changes)
    mp.write_text(json.dumps(meta))


def test_staleness_rules(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))
    monkeypatch.delenv("MODELMAP_CACHE_TTL_DAYS", raising=False)
    assert cache.staleness("o/absent", "main") is None  # a miss is not staleness

    cache.put("o/full", "main", _doc("o/full"))
    assert cache.staleness("o/full", "main") is None
    # a full map survives an extractor upgrade…
    _age("o/full", extractor={"modelmap": "0.1.0", "transformers": "5.0.0"})
    assert cache.staleness("o/full", "main") is None
    # …but not the TTL ("main" moves)
    _age("o/full", cached_at=time.time() - 31 * 86400)
    assert "days ago" in cache.staleness("o/full", "main")
    monkeypatch.setenv("MODELMAP_CACHE_TTL_DAYS", "0")  # 0 = never age out
    assert cache.staleness("o/full", "main") is None
    monkeypatch.delenv("MODELMAP_CACHE_TTL_DAYS")

    # a fallback view is retried as soon as the extractor changes, and daily
    cache.put("o/weights", "main", {**_doc("o/weights"), "fidelity": "weights"})
    assert cache.staleness("o/weights", "main") is None
    _age("o/weights", cached_at=time.time() - 25 * 3600)
    assert "weights view cached" in cache.staleness("o/weights", "main")
    _age("o/weights", cached_at=time.time(), extractor={"modelmap": "0.6.0", "transformers": "5.16.1"})
    assert "5.16.1" in cache.staleness("o/weights", "main")

    # an entry from before sidecars carried a stamp: unknown extractor, file mtime as its age
    cache._meta_path("o/weights", "main").unlink()
    assert cache.staleness("o/weights", "main") is not None
    assert "extractor" not in cache.summary("o/weights", "main")


def test_stale_entry_is_served_at_once_and_refreshed_behind(client):
    """Stale-while-revalidate: the visitor gets the cached map immediately;
    a background extraction replaces it for the next one."""
    cache.put("o/new-arch", "main", {**_doc("o/new-arch"), "fidelity": "weights"})
    _age("o/new-arch", extractor={"modelmap": "0.6.0", "transformers": "5.16.1"})
    server._refresh_tried.clear()

    r = client.get("/api/graph/o/new-arch", headers={"accept-encoding": "identity"})
    assert r.status_code == 200 and json.loads(r.content)["fidelity"] == "weights"
    for _ in range(100):  # the refresh lands off the request path
        if cache.summary("o/new-arch", "main")["fidelity"] == "full":
            break
        time.sleep(0.05)
    assert cache.summary("o/new-arch", "main")["fidelity"] == "full"
    assert client.calls.count("o/new-arch") == 1
    r = client.get("/api/graph/o/new-arch", headers={"accept-encoding": "identity"})
    assert json.loads(r.content)["fidelity"] == "full"
    assert client.calls.count("o/new-arch") == 1  # fresh now: no further extraction


def test_refresh_never_downgrades_and_backs_off(client, monkeypatch):
    """A refresh that comes back worse (a repo mid-upload, a Hub hiccup) keeps
    the cached full map and restarts its clock; a failed refresh is not
    retried on every request."""
    cache.put("o/solid", "main", _doc("o/solid"))
    _age("o/solid", cached_at=time.time() - 40 * 86400)
    before = cache.get_bytes("o/solid", "main")
    server._refresh_tried.clear()

    def worse(model_id, revision, token, allow_local=False, trust_remote_code=False):
        client.calls.append(model_id)
        return {**_doc(model_id), "fidelity": "weights"}

    monkeypatch.setattr(server, "_extract_job", worse)
    assert client.get("/api/graph/o/solid").status_code == 200
    for _ in range(100):
        if cache.staleness("o/solid", "main") is None:
            break
        time.sleep(0.05)
    assert cache.staleness("o/solid", "main") is None  # clock restarted…
    assert cache.get_bytes("o/solid", "main") == before  # …document untouched
    assert cache.summary("o/solid", "main")["fidelity"] == "full"

    # a refresh that fails outright: one attempt, then back-off
    cache.put("o/flaky", "main", _doc("o/flaky"))
    _age("o/flaky", cached_at=time.time() - 40 * 86400)

    def boom(model_id, revision, token, allow_local=False, trust_remote_code=False):
        client.calls.append(model_id)
        raise RuntimeError("429 Too Many Requests: rate limit. Retry after 200 seconds")

    monkeypatch.setattr(server, "_extract_job", boom)
    for _ in range(3):
        assert client.get("/api/graph/o/flaky").status_code == 200  # stale copy, every time
    for _ in range(60):
        if client.calls.count("o/flaky"):
            break
        time.sleep(0.05)
    time.sleep(0.2)
    assert client.calls.count("o/flaky") == 1
    # an explicit ?refresh=1 is the user asking: it does replace, and does fail loudly
    assert client.get("/api/graph/o/flaky?refresh=1").status_code == 503


def test_a_slow_refresh_is_not_a_dead_worker(client, monkeypatch):
    """Behind the request path there is no deadline: a serverless host
    throttles the CPU between requests, so a refresh can take minutes of wall
    clock with nothing wrong — it must neither be abandoned nor cost the pool."""
    resets = []
    monkeypatch.setattr(server, "_reset_pool", lambda: resets.append(1))
    monkeypatch.setattr(server.settings, "extraction_timeout_s", 0.05)

    def slow(model_id, revision, token, allow_local=False, trust_remote_code=False):
        client.calls.append(model_id)
        time.sleep(0.4)  # eight "timeouts" long
        return _doc(model_id)

    monkeypatch.setattr(server, "_extract_job", slow)
    cache.put("o/frozen", "main", {**_doc("o/frozen"), "fidelity": "weights"})
    _age("o/frozen", extractor={"modelmap": "0.6.0", "transformers": "5.16.1"})
    server._refresh_tried.clear()

    assert client.get("/api/graph/o/frozen").status_code == 200  # the stale copy, at once
    for _ in range(100):
        if cache.summary("o/frozen", "main")["fidelity"] == "full":
            break
        time.sleep(0.05)
    assert cache.summary("o/frozen", "main")["fidelity"] == "full"
    assert resets == []
    # a visitor's own extraction keeps its deadline — and its pool reset
    assert client.get("/api/graph/o/uncached").status_code == 504
    assert resets == [1]


# ------------------------------------------------- worker lifetime (pool hygiene)


def _gone(pid: int) -> bool:
    """True once the process has exited (reaped, or a zombie awaiting its reaper)."""
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return False


def test_a_worker_outlives_the_thread_that_spawned_it():
    """The pool spawns a worker from whichever request thread calls submit(),
    and those threads are retired after a few idle seconds. PR_SET_PDEATHSIG
    is tied to that *thread*: it SIGKILLed a warm worker at every quiet spell
    and broke the pool under the next request."""
    import os

    pool = server._make_pool()
    try:
        seen: list[int] = []
        t = threading.Thread(target=lambda: seen.append(pool.submit(os.getpid).result(timeout=120)))
        t.start()
        t.join()
        time.sleep(0.5)  # a death signal would have landed by now
        assert not _gone(seen[0])
        assert pool.submit(os.getpid).result(timeout=120) == seen[0]  # same warm worker, pool intact
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def test_workers_die_with_the_server_process():
    """…and the reason that signal was there still holds: a SIGKILLed server
    must not leave its extraction workers behind."""
    import os
    import signal
    import subprocess
    import sys

    code = (
        "import os, sys, time\n"
        "import modelmap.server as server\n"
        "if __name__ == '__main__':\n"
        "    pool = server._make_pool()\n"
        "    print(pool.submit(os.getpid).result(timeout=120), flush=True)\n"
        "    time.sleep(120)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        worker = int(parent.stdout.readline())
        assert not _gone(worker)
        parent.send_signal(signal.SIGKILL)
        parent.wait(timeout=10)
        deadline = time.time() + 10
        while not _gone(worker) and time.time() < deadline:
            time.sleep(0.1)
        assert _gone(worker)
    finally:
        if parent.poll() is None:
            parent.kill()
        try:
            os.kill(worker, signal.SIGKILL)
        except (ProcessLookupError, NameError):
            pass


# ------------------------------------------------------- seed tier (baked gallery)


def test_seed_dir_is_read_through_and_never_written(monkeypatch, tmp_path):
    """MODELMAP_CACHE on a volume that outlives the image, the image's baked
    gallery as MODELMAP_CACHE_SEED: reads fall through, writes shadow."""
    seed, live = tmp_path / "baked", tmp_path / "volume"
    monkeypatch.setenv("MODELMAP_CACHE", str(seed))
    cache.put("org/baked", "main", {**_doc("org/baked"), "fidelity": "weights"})
    cache.put("org/both", "main", {**_doc("org/both"), "fidelity": "weights"})
    baked = sorted(p.name for p in seed.iterdir())

    monkeypatch.setenv("MODELMAP_CACHE", str(live))
    assert not cache.has("org/baked", "main")  # no seed configured: a plain miss
    monkeypatch.setenv("MODELMAP_CACHE_SEED", str(seed))
    assert cache.has("org/baked", "main")
    assert cache.get("org/baked", "main")["model_id"] == "org/baked"
    assert cache.summary("org/baked", "main")["fidelity"] == "weights"
    assert cache.count() == 2 and not cache.has("org/absent", "main")

    # a refresh lands in the cache and shadows the seed's copy — sidecar included
    cache.put("org/both", "main", {**_doc("org/both"), "fidelity": "full"})
    assert cache.summary("org/both", "main")["fidelity"] == "full"
    assert cache.get("org/both", "main")["fidelity"] == "full"
    assert cache.count() == 2  # still one entry per model
    assert [p.parent.name for p in cache.entries()] == ["baked", "volume"]

    # restarting a seeded entry's clock writes beside the cache, not into the seed
    cache.touch("org/baked", "main")
    assert cache.staleness("org/baked", "main") is None
    assert sorted(p.name for p in seed.iterdir()) == baked
    assert all(json.loads(p.read_text())["fidelity"] == "weights" for p in seed.glob("*.meta.json"))

    # pointing the seed at the cache itself is a no-op, not a double count
    monkeypatch.setenv("MODELMAP_CACHE_SEED", str(live))
    assert cache.seed_dir() is None


# ------------------------------------------------------- the SPA's files and paths


def test_a_hub_shaped_path_names_a_model():
    hub = server._hub_path
    assert hub("Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert hub("Qwen/Qwen3-8B/tree/main") == "Qwen/Qwen3-8B"
    assert hub("Qwen/Qwen3-8B/blob/main/config.json") == "Qwen/Qwen3-8B"
    assert hub("unsloth/X-GGUF:Q4_K_M") == "unsloth/X-GGUF:Q4_K_M"
    for path in ("", "models", "gpt2", "m/Qwen/Qwen3-8B", "arch/qwen", "compare/a/b...c/d", "datasets/o/n",
                 "spaces/o/n", "assets/gone.js", "api/nope", "bad id/x"):
        assert hub(path) is None, path


def test_text_assets_go_out_gzipped_once_per_build(tmp_path):
    import gzip
    import os

    from fastapi import FastAPI, Request

    js, font = tmp_path / "a.js", tmp_path / "f.woff2"
    js.write_text("let x = 1;\n" * 500)
    font.write_bytes(b"wOF2" + bytes(100))
    app = FastAPI()

    @app.get("/{name}")
    def one(name: str, request: Request):
        return server._static_file(tmp_path / name, request, {"Cache-Control": "public"})

    with TestClient(app) as c:
        r = c.get("/a.js", headers={"Accept-Encoding": "gzip"})
        assert r.headers["content-encoding"] == "gzip" and r.headers["vary"] == "Accept-Encoding"
        assert r.headers["content-type"].startswith("text/javascript") and r.headers["cache-control"] == "public"
        assert r.text == js.read_text() and int(r.headers["content-length"]) < 200
        plain = c.get("/a.js", headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in plain.headers and plain.text == js.read_text()
        assert "content-encoding" not in c.get("/f.woff2", headers={"Accept-Encoding": "gzip"}).headers
        js.write_text("let y = 2;\n")  # a new build under a running server
        os.utime(js, (1, 1))
        assert c.get("/a.js", headers={"Accept-Encoding": "gzip"}).text == "let y = 2;\n"


@pytest.mark.skipif(not (server._web / "index.html").exists(), reason="the SPA is not built")
def test_swapping_the_host_opens_the_map(client):
    r = client.get("/Qwen/Qwen3-8B/tree/main?embed=1", follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (307, "/m/Qwen/Qwen3-8B?embed=1")
    assert client.get("/m/Qwen/Qwen3-8B", follow_redirects=False).status_code == 200
    assert client.get("/evil.example//x", follow_redirects=False).headers.get("location", "/m/").startswith("/m/")
