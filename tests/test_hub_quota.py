"""Asking the Hub for less (design doc §35): file requests before API calls,
nothing asked twice, and no visitor left waiting out a limit."""

import json
import time
from types import SimpleNamespace

import pytest

from modelmap import extract, gallery, hubio, weights_view
from modelmap.ids import Source

SHA = "b968826d9c46dd6066d109eabc6255188de91218"


@pytest.fixture(autouse=True)
def nothing_remembered():
    hubio._infos.clear()
    yield
    hubio._infos.clear()


@pytest.fixture
def hub(monkeypatch):
    """A canned Hub behind the production client; `asked` lists what it got."""
    import huggingface_hub.utils._http as hf_http
    from huggingface_hub.utils import close_session, set_client_factory

    httpx = hubio.hub_httpx()
    state = SimpleNamespace(asked=[], answer=lambda request: httpx.Response(404), Response=httpx.Response)

    def handler(request):
        if request.url.path == "/api/agent-harnesses":  # huggingface_hub's own, once a day per machine
            return httpx.Response(404)
        state.asked.append(f"{request.method} {request.url.path}")
        return state.answer(request)

    def client():
        c = hubio._hub_client()
        c._transport = httpx.MockTransport(handler)
        return c

    monkeypatch.setattr(hf_http.time, "sleep", lambda s: pytest.fail(f"slept {s}s inside a Hub call"))
    set_client_factory(client)
    yield state
    set_client_factory(hf_http.default_client_factory)
    close_session()


def test_the_commit_is_read_off_a_file_request(hub):
    headers = {"x-repo-commit": SHA, "etag": '"e"', "content-length": "3"}
    hub.answer = lambda r: hub.Response(200, headers=headers)
    assert hubio.commit_of("o/m") == SHA
    # a repo without a config.json says it too
    hub.answer = lambda r: hub.Response(404, headers={"x-repo-commit": SHA, "x-error-code": "EntryNotFound"})
    assert hubio.commit_of("o/gguf") == SHA
    assert hub.asked == ["HEAD /o/m/resolve/main/config.json", "HEAD /o/gguf/resolve/main/config.json"]
    assert hubio.commit_of("o/m", SHA) == SHA and len(hub.asked) == 2  # nothing to ask


@pytest.mark.parametrize("status", [401, 404, 429, 500])
def test_an_unknown_commit_leaves_the_revision_as_asked(hub, status):
    hub.answer = lambda r: hub.Response(status)
    assert hubio.commit_of("o/m", "refs/pr/1") == "refs/pr/1"


def test_one_api_call_answers_files_sizes_tags_and_commit(hub):
    record = {"id": "o/m", "sha": SHA, "tags": ["base_model:quantized:o/base"],
              "siblings": [{"rfilename": "a.safetensors", "size": 5}, {"rfilename": "b.safetensors", "size": 9}]}
    hub.answer = lambda r: hub.Response(200, content=json.dumps(record).encode(), headers={"content-type": "application/json"})
    src = Source("o/m", "o/m")
    files = extract._list_files(src, "main", None)
    assert files == ["a.safetensors", "b.safetensors"]
    assert hubio.commit_of("o/m") == SHA
    assert extract._made_from(src, SHA, None) == "o/base"  # the same record under its commit
    assert weights_view.file_sets(src, files, SHA, None) == [["b.safetensors"], ["a.safetensors"]]
    assert len(hub.asked) == 1
    # another token may see another repo; an old record is not an answer
    hubio.repo_info("o/m", token="hf_x")
    assert len(hub.asked) == 2
    for k, (_, v) in list(hubio._infos.items()):
        hubio._infos[k] = (time.monotonic() - hubio._INFO_TTL_S - 1, v)
    hubio.repo_info("o/m")
    assert len(hub.asked) == 3


def test_a_model_too_new_for_transformers_needs_no_listing(monkeypatch):
    """The listing is refused (429) but the weights' index, a file, is not:
    the map comes from the index. DeepSeek-V4.1-Flash was turned away 33 times."""
    limit = hubio.HubRateLimited("429 Too Many Requests: the Hub is rate-limiting GET https://huggingface.co/api/models/o/m; retry after 90 seconds")

    def refuse(*a, **k):
        raise limit

    monkeypatch.setattr(extract, "commit_of", lambda repo, rev, token: rev)
    monkeypatch.setattr(extract.AutoConfig, "from_pretrained", lambda *a, **k: (_ for _ in ()).throw(ValueError("unknown model type")))
    monkeypatch.setattr(extract, "repo_files", refuse)
    monkeypatch.setattr(weights_view, "repo_files", refuse)
    index = SimpleNamespace(files_metadata={"model.safetensors": SimpleNamespace(
        tensors={"model.layers.0.w.weight": SimpleNamespace(shape=[4, 4], dtype="BF16")})})
    monkeypatch.setattr(weights_view, "get_safetensors_metadata", lambda *a, **k: index)
    g = extract.extract_graph("o/m")
    assert g.fidelity == "weights" and g.params_total == 16 and g.revision == "main"
    # and with no index either, the visitor hears about the limit, not about the config
    monkeypatch.setattr(weights_view, "get_safetensors_metadata", lambda *a, **k: (_ for _ in ()).throw(ValueError("no index")))
    with pytest.raises(hubio.HubRateLimited):
        extract.extract_graph("o/m")


def test_the_refused_request_is_named():
    try:
        try:
            raise hubio.HubRateLimited("429 Too Many Requests: the Hub is rate-limiting HEAD https://huggingface.co/o/m/resolve/main/config.json; retry after 9 seconds")
        except hubio.HubRateLimited as inner:
            raise OSError("We couldn't connect") from inner
    except OSError as e:
        assert hubio.rate_limited_url(e) == "HEAD https://huggingface.co/o/m/resolve/main/config.json"
    assert hubio.rate_limited_url(ValueError("x")) is None


def test_the_landing_page_does_not_ask_a_limited_hub_on_every_visit(monkeypatch):
    calls = []

    def fetch():
        calls.append(1)
        raise hubio.HubRateLimited("429 Too Many Requests: the Hub is rate-limiting GET https://huggingface.co/api/models; retry after 200 seconds")

    monkeypatch.setattr(gallery, "_fetch", fetch)
    monkeypatch.setattr(gallery, "_cache", {"ts": 0.0, "items": [{"id": "last"}], "retry_at": 0.0})
    assert [gallery.trending() for _ in range(3)] == [[{"id": "last"}]] * 3 and len(calls) == 1
    assert gallery._cache["retry_at"] > time.time() + 150
    monkeypatch.setattr(gallery, "_fetch", lambda: [{"id": "new"}])
    gallery._cache["retry_at"] = 0.0
    assert gallery.trending() == [{"id": "new"}]
