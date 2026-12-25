"""GGUF header parsing, variant grouping, name mapping — on a synthetic file (no network)."""
import struct

import pytest

from modelmap import gguf


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv_str(k, v):
    return _s(k) + struct.pack("<I", 8) + _s(v)


def _kv_u32(k, v):
    return _s(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def _kv_f32(k, v):
    return _s(k) + struct.pack("<I", 6) + struct.pack("<f", v)


def _kv_str_array(k, items):
    return _s(k) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(items)) + b"".join(_s(i) for i in items)


def _tensor(name, dims, ggml_type, offset=0):
    return _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<I", ggml_type) + struct.pack("<Q", offset)


def build_gguf(vocab=100, hidden=64, layers=2, ffn=128, heads=4, kv_heads=2, tied=False) -> bytes:
    kv = [
        _kv_str("general.architecture", "qwen3"), _kv_str("general.name", "Tiny"), _kv_u32("general.file_type", 15),
        _kv_u32("qwen3.block_count", layers), _kv_u32("qwen3.context_length", 4096), _kv_u32("qwen3.embedding_length", hidden),
        _kv_u32("qwen3.feed_forward_length", ffn), _kv_u32("qwen3.attention.head_count", heads),
        _kv_u32("qwen3.attention.head_count_kv", kv_heads), _kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
        _kv_u32("qwen3.attention.key_length", hidden // heads), _kv_u32("qwen3.attention.value_length", hidden // heads),
        _kv_str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)]),
    ]
    tensors = [_tensor("token_embd.weight", [hidden, vocab], 12), _tensor("output_norm.weight", [hidden], 0)]
    if not tied:
        tensors.append(_tensor("output.weight", [hidden, vocab], 14))
    for i in range(layers):
        tensors += [
            _tensor(f"blk.{i}.attn_q.weight", [hidden, hidden], 12), _tensor(f"blk.{i}.attn_k.weight", [hidden, hidden // 2], 12),
            _tensor(f"blk.{i}.attn_v.weight", [hidden, hidden // 2], 14), _tensor(f"blk.{i}.attn_output.weight", [hidden, hidden], 12),
            _tensor(f"blk.{i}.ffn_gate.weight", [hidden, ffn], 12), _tensor(f"blk.{i}.ffn_up.weight", [hidden, ffn], 12),
            _tensor(f"blk.{i}.ffn_down.weight", [ffn, hidden], 14 if i % 2 else 12), _tensor(f"blk.{i}.attn_norm.weight", [hidden], 0),
        ]
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv)) + b"".join(kv) + b"".join(tensors)


def test_parse_header_grows_window_and_reverses_dims():
    data = build_gguf()
    calls = []

    def fetch(off, n):
        calls.append((off, n))
        return data[off : off + n]

    gguf.INITIAL_FETCH, saved = 64, gguf.INITIAL_FETCH  # force several growth rounds
    try:
        h = gguf.read_header(fetch)
    finally:
        gguf.INITIAL_FETCH = saved
    assert len(calls) > 1 and h.version == 3
    assert h.architecture == "qwen3" and h.file_type == "Q4_K_M"
    assert h.kv["_tokens_count"] == 100 and "tokenizer.ggml.tokens" not in h.kv
    emb = next(t for t in h.tensors if t.name == "token_embd.weight")
    assert emb.shape == [100, 64] and emb.dtype == "q4_k" and emb.numel == 6400  # ggml ne is innermost-first
    assert next(t for t in h.tensors if t.name == "output.weight").dtype == "q6_k"


def test_truncated_header_raises():
    data = build_gguf()[:200]
    with pytest.raises(gguf.GGUFError):
        gguf.read_header(lambda off, n: data[off : off + n])
    with pytest.raises(gguf.GGUFError):
        gguf.read_header(lambda off, n: b"NOPE" + b"\x00" * 100)


def test_config_from_header_builds_causal_lm_config():
    h = gguf.read_header(lambda off, n: build_gguf()[off : off + n])
    cfg, notes = gguf.config_from_header(h)
    assert cfg.model_type == "qwen3" and cfg.hidden_size == 64 and cfg.num_hidden_layers == 2
    assert cfg.vocab_size == 100 and cfg.num_key_value_heads == 2 and cfg.head_dim == 16
    assert cfg.architectures == ["Qwen3ForCausalLM"] and cfg.tie_word_embeddings is False
    tied = gguf.read_header(lambda off, n: build_gguf(tied=True)[off : off + n])
    assert gguf.config_from_header(tied)[0].tie_word_embeddings is True
    assert any("Q4_K_M" in n for n in notes)


def test_unknown_architecture_is_an_error():
    data = build_gguf().replace(b"qwen3", b"weird")
    h = gguf.read_header(lambda off, n: data[off : off + n])
    with pytest.raises(gguf.GGUFError):
        gguf.config_from_header(h)


def test_variants_and_choice():
    files = [
        "README.md", "Q/Qwen3-8B-Q4_K_M.gguf", "Q/Qwen3-8B-Q8_0-00001-of-00002.gguf", "Q/Qwen3-8B-Q8_0-00002-of-00002.gguf",
        "Q/Qwen3-8B-UD-Q4_K_XL.gguf", "Q/Qwen3-8B-BF16.gguf", "Q/Qwen3-8B-IQ4_XS.gguf",
    ]
    v = gguf.variants_of(files)
    assert set(v) == {"Q4_K_M", "Q8_0", "UD-Q4_K_XL", "BF16", "IQ4_XS"}
    assert v["Q8_0"] == ["Q/Qwen3-8B-Q8_0-00001-of-00002.gguf", "Q/Qwen3-8B-Q8_0-00002-of-00002.gguf"]
    assert gguf.choose_variant(v, None) == "Q4_K_M"
    assert gguf.choose_variant(v, "q8_0") == "Q8_0"
    assert gguf.choose_variant(v, "iq4") == "IQ4_XS"
    with pytest.raises(gguf.GGUFError):
        gguf.choose_variant(v, "Q2_K")
    # files without a quant token: distinguishing stems become the labels
    odd = gguf.variants_of(["DS-Flash-MTP-chat-v2.gguf", "DS-Flash-MTP-chat-v3.gguf"])
    assert set(odd) == {"2", "3"} or set(odd) == {"chat-v2", "chat-v3"}
    assert gguf.variants_of(["model.safetensors"]) == {}


def test_the_same_file_name_in_two_folders_is_two_variants():
    """A repo kept an earlier upload under a dated folder. Grouped by file
    name alone, the root's two Q4_K_M shards and the folder's single-file
    Q4_K_M became "Q4_K_M: 3 shards" — twice the model, which then matched
    nothing (AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF, 112.8B)."""
    from modelmap.ids import parse_model_id

    files = [
        "M-AD-IQ3_S-00001-of-00002.gguf", "M-AD-IQ3_S-00002-of-00002.gguf",
        "M-AD-Q4_K_M-00001-of-00002.gguf", "M-AD-Q4_K_M-00002-of-00002.gguf",
        "Archive 2026/gguf/M-AD-IQ3_S-00001-of-00002.gguf", "Archive 2026/gguf/M-AD-IQ3_S-00002-of-00002.gguf",
        "Archive 2026/gguf/M-AD-Q4_K_M.gguf", "Archive 2026/gguf/M-AD-Q5_K_M.gguf",
    ]
    v = gguf.variants_of(files)
    # the root comes first and keeps the plain labels, though "A" sorts before "M"
    assert list(v) == ["IQ3_S", "Q4_K_M", "Archive-2026-gguf-IQ3_S", "Archive-2026-gguf-Q4_K_M", "Q5_K_M"]
    assert v["Q4_K_M"] == files[2:4] and v["Archive-2026-gguf-Q4_K_M"] == [files[6]]
    assert v["Archive-2026-gguf-IQ3_S"] == files[4:6]
    assert v["Q5_K_M"] == [files[7]]  # found in one folder only: nothing to tell apart
    assert gguf.choose_variant(v, None) == "Q4_K_M" and gguf.choose_variant(v, "q4_k_m") == "Q4_K_M"
    for label in v:  # every label can be typed after "owner/name:"
        assert parse_model_id(f"o/n:{label}").variant == label
    # no copy at the root: each folder's is named for its folder
    v = gguf.variants_of(["v1/m-Q4_K_M.gguf", "v2/m-Q4_K_M.gguf"])
    assert v == {"v1-Q4_K_M": ["v1/m-Q4_K_M.gguf"], "v2-Q4_K_M": ["v2/m-Q4_K_M.gguf"]}
    # a very deep folder still yields a label the id grammar takes
    deep = "/".join(["some-long-folder-name"] * 5)
    v = gguf.variants_of(["m-Q4_K_M.gguf", f"{deep}/m-Q4_K_M.gguf"])
    other = next(k for k in v if k != "Q4_K_M")
    assert other.endswith("-Q4_K_M") and parse_model_id(f"o/n:{other}").variant == other


def test_projector_ggufs_are_not_model_variants():
    """A VLM's GGUF repo holds the language model *and* an mmproj file (vision
    tower + projector). The projector's quant token used to win the default
    pick — a 27B model opened as a 0.46B CLIP (prism-ml/Ternary-Bonsai-2.5-27B-GGUF)."""
    files = [
        "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
        "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
        "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
    ]
    v = gguf.variants_of(files)
    assert not any("mmproj" in f for fs in v.values() for f in fs)
    assert "mmproj" not in gguf.choose_variant(v, None).lower()
    assert gguf.companions_of(files) == [
        "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
    ]
    # the usual layout: quants at the root, the projector beside them
    v = gguf.variants_of(["m-Q4_K_M.gguf", "m-Q8_0.gguf", "mmproj-m-f16.gguf", "sub/mmproj-F32.gguf"])
    assert set(v) == {"Q4_K_M", "Q8_0"}
    # a repo that holds only projectors still opens (there is nothing else to show)
    assert set(gguf.variants_of(["mmproj-model-f16.gguf"])) != set()
    # "mmproj" inside a longer word is not the marker
    assert gguf.companions_of(["summproject-Q4_K_M.gguf"]) == []


def test_hf_module_mapping_and_dtypes():
    assert gguf.hf_module_for("blk.3.attn_q.weight") == "model.layers.3.self_attn.q_proj"
    assert gguf.hf_module_for("blk.0.ffn_down_exps.weight") == "model.layers.0.mlp.experts"
    assert gguf.hf_module_for("token_embd.weight") == "model.embed_tokens"
    assert gguf.hf_module_for("output.weight") == "lm_head"
    assert gguf.hf_module_for("blk.1.mystery.weight") is None
    from modelmap.schema import Node

    nodes = [
        Node(id="model.layers.0.self_attn.q_proj", kind="linear", cls="Linear", parent="x", depth=4, order=0, params=1, weight_shapes={"weight": [64, 64]}, dtype="bfloat16"),
        Node(id="model.layers.0.mlp.experts", kind="moe", cls="E", parent="x", depth=3, order=0, params=1, weight_shapes={"w": [4, 4, 4]}, dtype="bfloat16"),
        Node(id="model.norm", kind="norm", cls="N", parent="", depth=1, order=0, params=1, weight_shapes={"weight": [64]}, dtype="bfloat16"),
    ]
    h = gguf.read_header(lambda off, n: build_gguf()[off : off + n])
    h.tensors.append(gguf.GGUFTensor("blk.0.ffn_up_exps.weight", [4, 4, 4], "q4_k", 64))
    h.tensors.append(gguf.GGUFTensor("blk.0.ffn_down_exps.weight", [4, 4, 4], "q6_k", 64))
    notes = []
    gguf.apply_gguf_dtypes(nodes, [h], notes)
    assert nodes[0].dtype == "q4_k"
    assert nodes[1].dtype == "q4_k"  # the coarser of the fused experts' types
    assert nodes[2].dtype == "f32"
    assert notes == []


def test_choose_variant_from_a_pasted_file_stem():
    """M19: 'owner/repo/model-Q8_0' pastes arrive as variant 'model-Q8_0';
    the contained quant label decides, longest label winning."""
    from modelmap.gguf import choose_variant

    variants = {"Q8_0": ["a-Q8_0.gguf"], "BF16": ["a-BF16.gguf"], "F16": ["a-F16.gguf"]}
    assert choose_variant(variants, "Ornith-1.5-35B-Q8_0") == "Q8_0"
    assert choose_variant(variants, "model-BF16") == "BF16"


def test_read_window_caps_a_range_ignoring_server():
    """A server that ignores Range answers 200 with the WHOLE file; the fetch
    must return exactly the requested window and stop reading — not buffer
    16 GB into the worker (seen in prod when a repo turned gated)."""
    from modelmap.gguf import _read_window

    consumed = {"n": 0}

    class FullFile200:
        status_code = 200

        def iter_bytes(self):
            for i in range(10_000_000):  # would be ~640 GB if fully consumed
                consumed["n"] += 1
                yield bytes([i % 251]) * 65536

    body = b"".join(bytes([i % 251]) * 65536 for i in range(4))
    out = _read_window(FullFile200(), offset=100, length=1000)
    assert out == body[100:1100]
    assert consumed["n"] < 20  # stopped almost immediately


def test_read_window_passes_through_a_proper_206():
    from modelmap.gguf import _read_window

    class Partial206:
        status_code = 206

        def iter_bytes(self):
            yield b"abc"
            yield b"defgh"

    # a 206 body already starts at the requested offset: no skipping
    assert _read_window(Partial206(), offset=500, length=6) == b"abcdef"


def test_status_errors_are_plain_and_picklable():
    """httpx's HTTPStatusError drags live sockets across the worker's pickle
    boundary and kills the process; fetch must raise plain errors whose
    wording routes to the friendly answers (gated / rate-limited)."""
    import pickle

    from modelmap.gguf import _status_error

    gated = _status_error(401, "model-Q4_K_M.gguf", "https://huggingface.co/o/r/resolve/main/model-Q4_K_M.gguf")
    assert "gated" in str(gated)
    limited = _status_error(429, "f.gguf", "u")
    assert "429 Too Many Requests" in str(limited)
    # with the Hub's Retry-After the wait travels in the message: a short one
    # is absorbed in place, a long one is quoted to the visitor, never guessed
    from modelmap.hubio import HubRateLimited, hub_rate_limit

    quoted = _status_error(429, "f.gguf", "u", {"Retry-After": "90"})
    assert isinstance(quoted, HubRateLimited) and hub_rate_limit(quoted) == 90
    other = _status_error(500, "f.gguf", "u")
    assert "HTTP 500" in str(other)
    for e in (gated, limited, quoted, other):
        assert str(pickle.loads(pickle.dumps(e))) == str(e)


def test_header_retry_after_a_short_429_opens_a_fresh_fetcher(monkeypatch):
    """A retried header read must open a new fetcher: read_header closes its
    client in `finally`, and reusing it answered "Cannot send a request, as
    the client has been closed" in production instead of the honest
    rate-limit story. A long Retry-After is not retried at all — it surfaces
    for the server's 503."""
    from modelmap import extract
    from modelmap.extract import extract_graph
    from modelmap.hubio import HubRateLimited

    data = build_gguf()
    opened: list[str] = []
    limit_first_with = {"Retry-After": "2"}

    def fake_hub_fetcher(model_id, filename, revision, token):
        opened.append(filename)
        closed: list[int] = []

        def fetch(off, n):
            assert not closed, "fetch used after close — the production bug"
            if len(opened) == 1:
                raise gguf._status_error(429, filename, "u", limit_first_with)
            return data[off : off + n]

        fetch.close = lambda: closed.append(1)
        return fetch

    monkeypatch.setattr(gguf, "hub_fetcher", fake_hub_fetcher)
    monkeypatch.setattr(extract, "_list_files", lambda *a, **k: ["tiny-Q4_K_M.gguf"])
    monkeypatch.setattr("modelmap.hubio.time.sleep", lambda _: None)

    g = extract_graph("o/tiny-gguf")
    assert opened == ["tiny-Q4_K_M.gguf"] * 2  # second attempt, second fetcher
    assert g.to_json_dict()["nodes"]

    opened.clear()
    limit_first_with["Retry-After"] = "281"
    with pytest.raises(HubRateLimited, match="retry after 281"):
        extract_graph("o/tiny-gguf")
    assert opened == ["tiny-Q4_K_M.gguf"]  # not worth retrying in place


# ------------------------------------------------- quant types outside the table


def test_unlisted_quant_types_are_measured_from_tensor_offsets():
    """A fork's own quant type (PrismML's ternary files: GGML type 142) has no
    bits-per-weight to look up. Priced at the 16-bit fallback, a 7 GB file
    read "≈50 GB of tensors". The header's offsets say how wide it really is."""
    from modelmap import analytics

    tensors = [
        _tensor("blk.0.attn_q.weight", [100, 64], 142, offset=0),  # 6400 values in 1600 bytes + 32 of padding
        _tensor("blk.0.attn_k.weight", [100, 64], 142, offset=1632),
        _tensor("blk.0.attn_norm.weight", [64], 0, offset=3264),  # f32: a listed type stays as it is
        _tensor("blk.0.attn_v.weight", [100, 64], 142, offset=3520),  # the last one: open-ended, takes the measured width
    ]
    kv = [_kv_str("general.architecture", "llama")]
    data = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv)) + b"".join(kv) + b"".join(tensors)
    h = gguf.read_header(lambda off, n: data[off : off + n])
    assert [t.dtype for t in h.tensors] == ["2.04bpw", "2.04bpw", "f32", "2.04bpw"]
    assert any("type 142" in n and "2.04 bits per weight" in n for n in h.notes)
    assert analytics.bytes_of("2.04bpw", 2) == pytest.approx(2.04 / 8)
    assert analytics.bytes_of("type142", 2) == 2  # an unmeasured label still falls back
    assert gguf._coarser("2.04bpw", "q4_k") == "2.04bpw"
    # offsets that say nothing (all zero): the label is left alone, nothing is claimed
    flat = build_gguf().replace(struct.pack("<I", 14) + struct.pack("<Q", 0), struct.pack("<I", 142) + struct.pack("<Q", 0))
    h = gguf.read_header(lambda off, n: flat[off : off + n])
    assert "type142" in {t.dtype for t in h.tensors} and h.notes == []


# ------------------------------------------- architecture from the quantized base


def _hdr(arch="newarch", layers=2, hidden=64, heads=4, block=1000, extra_blocks=0, top=500):
    kv = {"general.architecture": arch, f"{arch}.block_count": layers + extra_blocks,
          f"{arch}.embedding_length": hidden, f"{arch}.attention.head_count": heads}
    t = [gguf.GGUFTensor(name="token_embd.weight", shape=[top], dtype="q8_0", numel=top)]
    for i in range(layers + extra_blocks):
        t.append(gguf.GGUFTensor(name=f"blk.{i}.attn_qkv.weight", shape=[block], dtype="q4_k", numel=block))
    return [gguf.GGUFHeader(version=3, kv=kv, tensors=t)]


def test_a_claimed_base_architecture_must_match_the_file():
    """The base model comes from a model card. The file gets a vote."""
    ok = dict(layers=2, hidden=64, heads=4, params=2500)
    problem, evidence = gguf.verify_against(_hdr(), **ok)
    assert problem is None and "2 blocks" in evidence and "an exact match" in evidence
    # llama.cpp stores a multi-token-prediction head as blocks past the model's depth
    problem, evidence = gguf.verify_against(_hdr(extra_blocks=1), **ok)
    assert problem is None and "1 further block" in evidence and "an exact match" in evidence
    # a little off (a resized vocabulary) is still the same architecture — and says how far off
    problem, evidence = gguf.verify_against(_hdr(top=520), **ok)
    assert problem is None and "within 0.80%" in evidence
    # anything structural is not
    assert "width" in gguf.verify_against(_hdr(hidden=128), **ok)[0]
    assert "heads" in gguf.verify_against(_hdr(heads=8), **ok)[0]
    assert "blocks" in gguf.verify_against(_hdr(layers=1), **ok)[0]
    assert "parameters" in gguf.verify_against(_hdr(block=1500), **ok)[0]


def test_a_missing_output_layer_is_named_however_small_it_is():
    """On a 235B model the output layer is 0.3% of the parameters, inside the
    1% the total may be off by: the map said "full" and had no lm_head."""
    h = _hdr(block=100_000)
    h[0].tensors.append(gguf.GGUFTensor(name="output.weight", shape=[500], dtype="q8_0", numel=500))
    ok = dict(layers=2, hidden=64, heads=4, params=200_500)
    assert gguf.verify_against(h, **ok)[0] is None
    assert "no output layer" in gguf.verify_against(h, **ok, output_layer=False)[0]
    assert gguf.verify_against(_hdr(), layers=2, hidden=64, heads=4, params=2500, output_layer=False)[0] is None  # nor has the file


def test_shapes_padded_to_four_dimensions_are_read_as_what_they_are():
    def parse(pad):
        t = [_tensor("token_embd.weight", [64, 100] + pad, 12), _tensor("output_norm.weight", [64] + pad * 2 if len(pad) == 1 else [64] + pad + pad[:1], 0)]
        kv = [_kv_str("general.architecture", "qwen3")]
        data = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(t)) + struct.pack("<Q", len(kv)) + b"".join(kv) + b"".join(t)
        return [x.shape for x in gguf.read_header(lambda off, n: data[off : off + n]).tensors]

    assert parse([1, 1]) == [[100, 64], [64]]
    assert parse([1]) == [[1, 100, 64], [1, 1, 64]]  # only a file that pads everything to four is padding


@pytest.mark.parametrize("tied", [False, True])
def test_a_vision_language_base_brings_its_output_layer(monkeypatch, tied):
    """transformers has no text-only class with an output layer for Qwen3-VL
    (or 32 others): the base came out headless, and either disagreed with the
    file or, on a big model, passed as a full map without its lm_head."""
    from transformers import Qwen3VLConfig

    from modelmap import extract
    from modelmap.extract import extract_graph

    _serve(monkeypatch, build_gguf(tied=tied).replace(b"qwen3", b"zzzz9"))
    text = dict(vocab_size=100, hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, rope_parameters={"rope_type": "default", "rope_theta": 1e4, "mrope_section": [4, 2, 2]})
    monkeypatch.setattr(extract.AutoConfig, "from_pretrained", classmethod(
        lambda cls, repo, **k: Qwen3VLConfig(text_config=text, architectures=["Qwen3VLForConditionalGeneration"])))
    d = extract_graph("o/tiny-gguf").to_json_dict()
    assert d["fidelity"] == "full" and d["architecture"] == "Qwen3VLForConditionalGeneration", d["notes"]
    by = {n["id"]: n for n in d["nodes"]}
    assert [n["id"] for n in d["nodes"] if n["kind"] == "head"] == ["lm_head"]  # and not the root
    assert by["lm_head"]["weight_shapes"] == {"weight": [100, 64]}
    assert d["trace"][-1]["node"] == "lm_head" and d["trace"][-1]["outputs"] == [[1, 7, 100]]
    assert by["model.layers.0.self_attn.q_proj"]["dtype"] == "q4_k"
    table = 100 * 64
    assert d["params_total"] == by["model"]["params"] + (0 if tied else table)
    if not tied:
        assert by["lm_head"]["dtype"] == "q6_k"
    assert not (by[""].get("attrs") or {}).get("_src")  # the wrapper is modelmap's, not a line of transformers


def test_a_safetensors_map_says_when_it_lacks_the_checkpoints_output_layer(monkeypatch):
    from types import SimpleNamespace as NS

    from modelmap import extract
    from modelmap.ids import parse_model_id

    def notes_for(tensors, ids):
        files = {"f": NS(tensors={t: NS(shape=[4, 4], dtype="BF16") for t in tensors})}
        monkeypatch.setattr(extract, "get_safetensors_metadata", lambda *a, **k: NS(files_metadata=files))
        nodes = [NS(id=i, kind=k, weight_shapes={"weight": [4, 4]}, dtype=None) for i, k in ids]
        notes: list[str] = []
        extract._apply_dtypes(parse_model_id("o/m"), "main", None, NS(dtype="bfloat16", model_type="qwen3"), nodes, notes)
        return [n for n in notes if "output layer" in n]

    body = ("model.norm", "norm")
    assert len(notes_for(["model.norm.weight", "lm_head.weight"], [body])) == 1
    assert notes_for(["model.norm.weight", "lm_head.weight"], [body, ("lm_head", "head")]) == []
    assert notes_for(["model.norm.weight"], [body]) == []


def _generative_text_configs():
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

    for kind in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
        text = (getattr(CONFIG_MAPPING[kind], "sub_configs", None) or {}).get("text_config")
        if text is not None and getattr(text, "model_type", ""):
            yield kind, text


def test_every_architecture_transformers_knows_gets_its_output_layer():
    """Not one model: all of them, on whatever transformers is locked. The
    weekly re-lock runs this, so an architecture that breaks the rule turns
    the bump red instead of turning up on the site."""
    from modelmap.extract import UnsupportedArchitectureError, _has_output_layer, _language_model

    built, headless = [], []
    for kind, text in _generative_text_configs():
        config = text()
        config.dtype, config._attn_implementation = "bfloat16", "eager"
        try:
            model = _language_model(config)
        except UnsupportedArchitectureError:
            continue  # falls back, and the note says so
        (built if _has_output_layer(model) else headless).append(kind)
    assert headless == []
    assert len(built) >= 25 and {"qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "glm4v_moe", "muse_glimmer"} <= set(built)


def _serve(monkeypatch, data, base="o/tiny", tags=None):
    from modelmap import extract

    def fake_hub_fetcher(model_id, filename, revision, token):
        fetch = lambda off, n: data[off : off + n]  # noqa: E731
        fetch.close = lambda: None
        return fetch

    monkeypatch.setattr(gguf, "hub_fetcher", fake_hub_fetcher)
    monkeypatch.setattr(extract, "_list_files", lambda *a, **k: ["tiny-Q4_K_M.gguf"])
    asked: list[str] = []
    monkeypatch.setattr(extract, "_quantized_base", lambda *a, **k: asked.append("card") or base)
    return asked


def test_an_unmapped_gguf_takes_its_architecture_from_the_model_it_quantizes(monkeypatch):
    """transformers' GGUF table lists a dozen architectures; a quantized
    repo of anything newer fell to the weights view although its model card
    names a base model transformers maps fully. Now the base's config builds
    the map — only once the file itself agrees with it."""
    from transformers import Qwen3Config

    from modelmap import extract
    from modelmap.extract import extract_graph

    data = build_gguf().replace(b"qwen3", b"zzzz9")  # an architecture no table knows
    asked = _serve(monkeypatch, data)
    tiny = dict(vocab_size=100, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    seen: list[str] = []
    monkeypatch.setattr(
        extract.AutoConfig, "from_pretrained",
        classmethod(lambda cls, repo, **k: seen.append(repo) or Qwen3Config(**tiny)),
    )
    d = extract_graph("o/tiny-gguf").to_json_dict()
    assert asked == ["card"] and seen == ["o/tiny"]
    assert d["fidelity"] in ("full", "structural") and d["architecture"] == "Qwen3ForCausalLM"
    assert d["weights_format"] == "gguf" and d["variant"] == "Q4_K_M"
    note = next(n for n in d["notes"] if n.startswith("architecture from o/tiny"))
    assert "'zzzz9'" in note and "2 blocks, width 64" in note and "within" in note
    by = {n["id"]: n for n in d["nodes"]}
    assert by["model.layers.0.self_attn.q_proj"]["dtype"] == "q4_k"  # the file's quant types, on the base's modules
    assert not any("weights view" in n for n in d["notes"])

    # a card that names the wrong model: the file disagrees, and the map falls back saying so
    monkeypatch.setattr(
        extract.AutoConfig, "from_pretrained",
        classmethod(lambda cls, repo, **k: Qwen3Config(**{**tiny, "num_hidden_layers": 6})),
    )
    d = extract_graph("o/tiny-gguf").to_json_dict()
    assert d["fidelity"] == "weights"
    assert any("does not match it (6 blocks vs the file's 2)" in n for n in d["notes"])
    assert any("no config mapping for GGUF architecture 'zzzz9'" in n for n in d["notes"])

    # no base on the card: exactly the old behaviour, and no config is fetched
    seen.clear()
    _serve(monkeypatch, data, base=None)
    monkeypatch.setattr(
        extract.AutoConfig, "from_pretrained", classmethod(lambda cls, repo, **k: seen.append(repo) or Qwen3Config(**tiny))
    )
    assert extract_graph("o/tiny-gguf").to_json_dict()["fidelity"] == "weights" and seen == []


def test_a_throttled_base_lookup_is_an_error_not_a_cached_fallback(monkeypatch):
    from modelmap import extract
    from modelmap.extract import extract_graph
    from modelmap.hubio import HubRateLimited, is_rate_limited

    _serve(monkeypatch, build_gguf().replace(b"qwen3", b"zzzz9"))
    monkeypatch.setattr("modelmap.hubio.time.sleep", lambda _: None)

    def throttled(*a, **k):
        raise HubRateLimited("429 Too Many Requests: rate limit. Retry after 120 seconds")

    monkeypatch.setattr(extract, "_quantized_base", throttled)
    with pytest.raises(Exception) as e:
        extract_graph("o/tiny-gguf")
    assert is_rate_limited(e.value)


# ------------------------------------------------- shards the names don't announce


def _head(arch=None, split=None):
    kv = {"general.architecture": arch} if arch else {}
    if split:
        kv.update({"split.no": split[0], "split.count": split[1], "split.tensors.count": 912})
    return gguf.GGUFHeader(version=3, kv=kv, tensors=[])


def _resolve(variants, heads, requested=None):
    reads, notes = [], []
    out = gguf.resolve_variant(variants, requested, lambda f: reads.append(f) or heads[f], notes)
    return *out, reads, notes


def test_a_shard_under_another_name_completes_its_model_and_is_no_variant_of_it():
    """A repo that ships a model's largest table as its own download, in two
    precisions: by name those are a "BF16" and a "Q8_0" variant, and Q8_0 won
    the default pick — a map of one table. Their headers say what they are."""
    files = [
        "M-IQ2_S-00001-of-00002.gguf", "M-Q2_K_XL-00001-of-00002.gguf", "mmproj-M-BF16.gguf",
        "ngram/M-ngram-BF16.gguf", "ngram/M-ngram-Q8_0.gguf",
    ]
    variants = gguf.variants_of(files)
    assert list(variants) == ["IQ2_S", "Q2_K_XL", "BF16", "Q8_0"]  # what the names say
    heads = {
        files[0]: _head("qwen4exp", (0, 2)), files[1]: _head("qwen4exp", (0, 2)),
        files[3]: _head(None, (1, 2)), files[4]: _head(None, (1, 2)),
    }
    label, shards, headers, offered, reads, notes = _resolve(variants, heads)
    assert label == "IQ2_S" and shards == [files[0], files[4]]
    assert headers[0].architecture == "qwen4exp" and gguf.is_tail(headers[1])
    assert list(offered) == ["IQ2_S", "Q2_K_XL"]
    assert sorted(reads) == sorted([files[0], files[3], files[4]])  # each once; the other variant not at all
    assert notes == [
        "IQ2_S: 2 shards — shard 2 of 2 is ngram/M-ngram-Q8_0.gguf, placed by its header (split.no) "
        "rather than its name; the repo also offers that shard as BF16"
    ]
    # asked for by name, the other variant is completed the same way
    label, shards, _, offered, reads, _ = _resolve(variants, heads, "Q2_K_XL")
    assert shards == [files[1], files[4]] and list(offered) == ["IQ2_S", "Q2_K_XL"]
    assert files[0] not in reads
    # and the table itself, asked for by name, is still shown as the file it is
    label, shards, headers, offered, _, notes = _resolve(variants, heads, "Q8_0")
    assert label == "Q8_0" and shards == [files[4]] and list(offered) == list(variants)
    assert notes == ["Q8_0 is shard 2 of 2 of a split model (its header says so) — a piece of a model, shown as the tensors it holds"]


def test_names_that_say_it_all_cost_no_extra_header():
    # one file per quant: only the picked one is read
    variants = gguf.variants_of(["m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-BF16.gguf"])
    heads = {f: _head("qwen3") for fs in variants.values() for f in fs}
    label, shards, _, offered, reads, notes = _resolve(variants, heads)
    assert (label, shards, reads, notes) == ("Q4_K_M", ["m-Q4_K_M.gguf"], ["m-Q4_K_M.gguf"], [])
    assert offered == variants
    # shards named as shards: read once each, nothing else
    files = ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf", "m-Q8_0.gguf"]
    variants = gguf.variants_of(files)
    heads = {files[0]: _head("qwen3", (0, 2)), files[1]: _head(None, (1, 2)), files[2]: _head("qwen3")}
    label, shards, _, offered, reads, notes = _resolve(variants, heads)
    assert (label, shards, reads) == ("Q4_K_M", files[:2], files[:2]) and notes == ["Q4_K_M: 2 shards"]
    assert offered == variants


def test_a_split_with_pieces_missing_says_so_and_a_repo_of_tails_is_left_alone():
    # the first shard counts three pieces; the repo holds one, and nothing else claims a place
    variants = gguf.variants_of(["m-Q4_K_M-00001-of-00003.gguf", "m-Q8_0.gguf"])
    heads = {"m-Q4_K_M-00001-of-00003.gguf": _head("qwen3", (0, 3)), "m-Q8_0.gguf": _head("qwen3")}
    label, shards, _, offered, reads, notes = _resolve(variants, heads)
    assert shards == ["m-Q4_K_M-00001-of-00003.gguf"] and offered == variants
    assert notes == ["Q4_K_M: 1 shard — the header counts 3 shards and the repo holds 1 of them — the map covers those"]
    # a piece that belongs to a different split (other count) is not borrowed
    heads["m-Q8_0.gguf"] = _head(None, (1, 2))
    assert _resolve(variants, heads)[1] == ["m-Q4_K_M-00001-of-00003.gguf"]
    # nothing but later shards: the first pick stands, and all of them stay on offer
    variants = gguf.variants_of(["t-Q8_0.gguf", "t-BF16.gguf"])
    heads = {"t-Q8_0.gguf": _head(None, (1, 2)), "t-BF16.gguf": _head(None, (1, 2))}
    label, shards, _, offered, _, notes = _resolve(variants, heads)
    assert (label, shards) == ("Q8_0", ["t-Q8_0.gguf"]) and offered == variants
    assert len(notes) == 1 and notes[0].startswith("Q8_0 is shard 2 of 2 of a split model")


def _raw_gguf(kv, tensors) -> bytes:
    return b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv)) + b"".join(kv) + b"".join(tensors)


def test_a_model_split_across_oddly_named_files_is_mapped_whole(monkeypatch):
    """End to end: the first shard alone is 9% short of the model its card
    names, so the base-model check refused it; with the shard its header
    counts, found under a name that announces nothing, the file is the model."""
    from transformers import Qwen3Config

    from modelmap import extract
    from modelmap.extract import extract_graph

    whole = build_gguf().replace(b"qwen3", b"zzzz9")
    moved = _tensor("blk.1.ffn_down.weight", [128, 64], 14)
    assert whole.count(moved) == 1
    split = [_kv_u32("split.no", 0), _kv_u32("split.count", 2)]
    # the first shard: everything but one block's largest matrix (tensor and kv counts fixed up by hand)
    body = whole[24:].replace(moved, b"")
    n_tensors, n_kv = struct.unpack("<QQ", whole[8:24])
    first = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", n_tensors - 1, n_kv + 2) + b"".join(split) + body
    table = _raw_gguf([_kv_u32("split.no", 1), _kv_u32("split.count", 2)], [_tensor("blk.1.ffn_down.weight", [128, 64], 8)])
    blobs = {"tiny-IQ2_S-00001-of-00002.gguf": first, "tables/tiny-table-Q8_0.gguf": table}

    def fake_hub_fetcher(model_id, filename, revision, token):
        fetch = lambda off, n: blobs[filename][off : off + n]  # noqa: E731
        fetch.close = lambda: None
        return fetch

    listing = list(blobs)
    monkeypatch.setattr(gguf, "hub_fetcher", fake_hub_fetcher)
    monkeypatch.setattr(extract, "_list_files", lambda *a, **k: listing)
    monkeypatch.setattr(extract, "_quantized_base", lambda *a, **k: "o/tiny")
    tiny = dict(vocab_size=100, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    monkeypatch.setattr(extract.AutoConfig, "from_pretrained", classmethod(lambda cls, repo, **k: Qwen3Config(**tiny)))

    d = extract_graph("o/tiny-gguf").to_json_dict()
    assert d["fidelity"] in ("full", "structural") and d["architecture"] == "Qwen3ForCausalLM"
    assert d["variant"] == "IQ2_S" and d["variants"] == ["IQ2_S"]
    assert any("shard 2 of 2 is tables/tiny-table-Q8_0.gguf" in n for n in d["notes"])
    by = {n["id"]: n for n in d["nodes"]}
    assert by["model.layers.1.mlp.down_proj"]["dtype"] == "q8_0"  # the second file's own precision
    assert by["model.layers.0.mlp.down_proj"]["dtype"] == "q4_k"
    assert not any("weights view" in n for n in d["notes"])

    # the table not uploaded (yet): the shard that is there does not add up, and the map says both things
    listing.remove("tables/tiny-table-Q8_0.gguf")
    d = extract_graph("o/tiny-gguf").to_json_dict()
    assert d["fidelity"] == "weights"
    assert any("the header counts 2 shards and the repo holds 1" in n for n in d["notes"])
    assert any("does not match it" in n for n in d["notes"])


def test_the_output_table_counts_whichever_shard_holds_it():
    """A split file keeps its metadata in the first shard and its tensors
    wherever they fell. Read from the first shard alone, a model whose output
    table sits in the second looked like one with tied embeddings."""
    whole = build_gguf()
    out = _tensor("output.weight", [64, 100], 14)
    n_tensors, n_kv = struct.unpack("<QQ", whole[8:24])
    first = whole[:8] + struct.pack("<QQ", n_tensors - 1, n_kv) + whole[24:].replace(out, b"")
    h1 = gguf.read_header(lambda off, n: first[off : off + n])
    second = _raw_gguf([_kv_u32("split.no", 1), _kv_u32("split.count", 2)], [out])
    h2 = gguf.read_header(lambda off, n: second[off : off + n])
    assert gguf.config_from_header(h1)[0].tie_word_embeddings is True  # alone, that is all it can say
    assert gguf.config_from_header(h1, [h2])[0].tie_word_embeddings is False


def test_drafts_adapters_and_matrices_are_offered_but_never_the_default():
    """unsloth/Qwen4-35B-A3B-GGUF opened as a 0.4B model: its only plain
    "Q4_K_M" was a speculative-decoding draft."""
    v = gguf.variants_of([
        "MTP/dflash-M-Q4_K_M.gguf", "MTP/dflash-M-Q8_0.gguf", "MTP/mtp-M-Q8_0.gguf", "M-LoRA.gguf", "imatrix_unsloth.gguf",
        "Q8_0/M-Q8_0-00001-of-00002.gguf", "Q8_0/M-Q8_0-00002-of-00002.gguf", "UD-Q4_K_XL/M-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf",
    ])
    assert list(v)[:2] == ["Q8_0", "UD-Q4_K_XL"]  # the model first, under plain labels
    assert set(list(v)[2:]) == {"dflash-Q4_K_M", "dflash-Q8_0", "mtp-Q8_0", "M-LoRA", "imatrix_unsloth"}
    assert gguf.choose_variant(v, None) == "UD-Q4_K_XL"
    assert gguf.choose_variant(v, "Q8_0") == "Q8_0"
    # links made under the old labels still open the file they named
    assert gguf.choose_variant(v, "mtp-M-Q8_0") == "mtp-Q8_0"
    assert gguf.choose_variant(v, "M-Q8_0") == "Q8_0"


def test_a_model_that_keeps_its_mtp_head_is_the_model():
    for f in ("M-Q4_K_M-mtp.gguf", "M-MTP-Q4_K_M.gguf", "M-noMTP-Q4_K_M.gguf", "MTP/M-Q4_K_M.gguf", "Explorative-7B-Q4_K_M.gguf"):
        assert gguf.sidecar_kind(f) is None, f
    kinds = {"mtp-M.gguf": "mtp", "M-DFlash2-Q8_0.gguf": "dflash2", "drafts/M-F16.gguf": "draft",
             "M-draft-Q4_0.gguf": "draft", "lora/M-r2.gguf": "lora", "M-imatrix.gguf": "imatrix"}
    assert {f: gguf.sidecar_kind(f) for f in kinds} == kinds
    # a repo of nothing but drafts maps them like any other model
    v = gguf.variants_of(["M-DFlash2-Q4_K_M.gguf", "M-DFlash2-Q8_0.gguf"])
    assert v == {"Q4_K_M": ["M-DFlash2-Q4_K_M.gguf"], "Q8_0": ["M-DFlash2-Q8_0.gguf"]}
    # and beside a projector alone, the draft is still the only model there is
    assert gguf.choose_variant(gguf.variants_of(["dflash-M-Q8_0.gguf", "mmproj-F16.gguf"]), None) == "Q8_0"
