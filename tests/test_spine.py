"""A map without the model's code (design doc §36): the main path is drawn when
names and shapes settle it, and only then; packed weights count in full; and
what is sent is JSON a browser can read."""

import json

import pytest
import torch

from modelmap import cache, spine, weights_view
from modelmap.schema import finite


def table(*rows):
    out: dict = {}
    for name, *shape in rows:
        m, _, t = name.rpartition(".")
        out.setdefault(m, {})[t] = shape
    return out


def layers(parent, n, width, *more):
    return [(f"{parent}.{i}.{x}", *s) for i in range(n) for x, *s in (("attn_norm.weight", width), ("wq.weight", 2048, width), *more)]


def arrows(edges):
    return [(e.src, e.dst) for e in edges]


TEXT = [("embed.weight", 9000, 512), ("norm.weight", 512), ("head.weight", 9000, 512)]


def test_a_language_model_reads_from_tokens_to_scores():
    """deepseek-ai/DeepSeek-V4.1-Flash-1214, reported as "messed up": 40 layers,
    an image tower, a projector and drafting layers, all of them loose."""
    path, edges = spine.find(table(
        *TEXT, ("image_start.image_start", 512), *layers("layers", 40, 512),
        ("vision.patch_embed.proj.weight", 128, 588), ("vision.norm.weight", 128), *layers("vision.blocks", 8, 128),
        ("aligner.w1.weight", 512, 1152), ("aligner.w2.weight", 512, 512),
        # the drafting layers see the text's width, and one of their matrices a multiple of the tower's
        *layers("mtp", 3, 512, ("wo_a.weight", 700, 384), ("main_proj.weight", 512, 1536)),
    ))
    assert path == ["embed", "layers", "norm", "head"]
    assert arrows(edges) == [("embed", "layers"), ("layers", "norm"), ("norm", "head"), ("aligner", "layers"), ("vision", "aligner")]


def test_arrows_join_the_parts_of_one_level():
    # GLM-5.4: the language model is a box of its own; the tower ends at its width
    lm = "model.language_model"
    path, edges = spine.find(table(
        (f"{lm}.embed_tokens.weight", 9000, 512), *layers(f"{lm}.layers", 6, 512), (f"{lm}.norm.weight", 512), ("lm_head.weight", 9000, 512),
        ("model.visual.patch_embed.proj.weight", 128, 3, 2, 14, 14), *layers("model.visual.blocks", 4, 128), ("model.visual.merger.proj.weight", 512, 512),
    ))
    assert path == [f"{lm}.embed_tokens", f"{lm}.layers", f"{lm}.norm", "lm_head"]
    assert arrows(edges) == [(f"{lm}.embed_tokens", f"{lm}.layers"), (f"{lm}.layers", f"{lm}.norm"), ("model", "lm_head"), ("model.visual", lm)]
    # Ling-3.3-flash: the tower inside `model`, its projector outside. Both arrows would make a loop
    _, edges = spine.find(table(
        ("model.word_embeddings.weight", 9000, 512), *layers("model.layers", 6, 512), ("model.norm.weight", 512), ("lm_head.weight", 9000, 512),
        ("model.visual.patch_embed.proj.weight", 128, 3, 14, 14), *layers("model.visual.blocks", 4, 128),
        ("linear_proj.0.weight", 512, 640), ("linear_proj.2.weight", 512, 512),
    ))
    assert ("linear_proj", "model") in arrows(edges) and ("model", "linear_proj") not in arrows(edges)


def test_two_towers_side_by_side_are_not_joined():
    # SigLIP: a picture and a text encoder of one width, compared at the end
    tower = [("vision_model.patch_embedding.weight", 512, 3, 16, 16), *layers("vision_model.layers", 3, 512)]
    path, edges = spine.find(table(("text_model.token_embedding.weight", 9000, 512), *layers("text_model.layers", 9, 512), *tower))
    assert path == ["text_model.token_embedding", "text_model.layers"] and arrows(edges) == [("text_model.token_embedding", "text_model.layers")]


def test_a_path_ends_where_the_evidence_does():
    # tied embeddings: the scores come from the table the tokens went in by
    assert spine.find(table(*TEXT[:2], *layers("layers", 4, 512)))[0] == ["embed", "layers", "norm"]
    # two norms at the end: which one is last is anyone's guess
    path, edges = spine.find(table(*TEXT, ("exit_norm.weight", 512), *layers("layers", 4, 512)))
    assert path == ["embed", "layers", "head"] and arrows(edges) == [("embed", "layers"), ("layers", "head")]


@pytest.mark.parametrize("rows", [
    # an encoder and a decoder: two lists of the same length
    [("shared.weight", 9000, 512), *layers("encoder.block", 6, 512), *layers("decoder.block", 6, 512), ("lm_head.weight", 9000, 512)],
    # an image generator: its table holds a thousand picture classes, not tokens
    [("y_embedder.embedding_table.weight", 1001, 512), ("label_embeddings.weight", 1001, 512), *layers("blocks", 8, 512), ("norm.weight", 512)],
    # two vocabularies of one size
    [("text.embed_tokens.weight", 9000, 512), ("audio.embed_tokens.weight", 9000, 512), *layers("layers", 6, 512)],
    # Whisper: a long encoder, a short decoder, and the table is the decoder's
    [("model.decoder.embed_tokens.weight", 9000, 512), *layers("model.encoder.layers", 32, 512), *layers("model.decoder.layers", 4, 512)],
    # MusicGen: the text encoder is a small part of something else
    [("text_encoder.embed_tokens.weight", 9000, 512), *layers("text_encoder.layers", 6, 512), *layers("decoder.blocks", 6, 2048)],
    # layers of another width
    [("embed.weight", 9000, 512), *layers("layers", 6, 256)],
    # no layers, no table
    [("a.weight", 4, 4), ("b.weight", 4, 4)],
])
def test_no_path_is_drawn_on_a_guess(rows):
    assert spine.find(table(*rows)) == ([], [])


def test_the_weights_view_carries_the_path_and_leaves_layers_alone():
    rows = [*TEXT, *layers("layers", 6, 512, ("ffn.w1.weight", 128, 512))]
    g = weights_view.weights_graph("o/new", tensors=[(n, list(s), "bf16") for n, *s in rows])
    kinds = {n.id: n.kind for n in g.nodes}
    assert g.path == ["embed", "layers", "norm", "head"] and kinds["head"] == "head"
    assert not [e for e in g.edges if e.src.startswith("layers.0.")]  # what runs when in there, the file does not say
    assert weights_view.weights_graph("o/parts", tensors=[("a.weight", [4, 4], "bf16"), ("b.weight", [4, 4], "bf16")]).path == []


def test_fp4_packed_beside_a_power_of_two_scale_counts_in_full():
    """DeepSeek-V4.1-Flash read 508B of its 763B: experts come as I8 bytes with
    two values in each, and 23.6B scales were counted as parameters."""
    g = weights_view.weights_graph("o/mx", tensors=[
        ("layers.0.ffn.experts.0.w1.weight", [64, 128], "i8"), ("layers.0.ffn.experts.0.w1.scale", [64, 8], "f8_e8m0"),  # really [64, 256]
        ("layers.0.attn.wo.weight", [64, 128], "f8_e4m3"), ("layers.0.attn.wo.scale", [2, 4], "f8_e8m0"),  # FP8, a scale per 32×32
        ("layers.0.int8.weight", [64, 128], "i8"), ("layers.0.int8.scale", [64, 4], "f8_e8m0"),  # MXINT8: a value a byte
        ("layers.0.experts.0.w1.weight", [64, 128], "u8"), ("layers.0.experts.0.w1.weight_scale", [64, 8], "u8"),  # mistral: bytes for scales, too
        ("layers.0.other.weight", [64, 128], "u8"), ("layers.0.other.weight_scale", [64, 4], "u8"),  # bytes that do not add up: as stored
        ("layers.0.plain.weight", [64, 128], "i8"), ("layers.0.plain.scale", [64, 8], "f32"),  # some other scheme: as stored
    ])
    by = {n.id: n for n in g.nodes}
    packed = by["layers.0.ffn.experts.0.w1"]
    assert (packed.dtype, packed.weight_shapes, packed.params) == ("mxfp4", {"weight": [64, 256]}, 64 * 256)
    assert by["layers.0.attn.wo"].params == by["layers.0.int8"].params == 64 * 128 and by["layers.0.int8"].dtype == "i8"
    assert by["layers.0.experts.0.w1"].params == 64 * 256 and by["layers.0.experts.0.w1"].dtype == "mxfp4"
    assert by["layers.0.other"].params == 64 * 128 + 64 * 4
    assert by["layers.0.plain"].params == 64 * 128 + 64 * 8
    assert any("FP4-packed" in n and n.startswith("2 weight") for n in g.notes)


# --------------------------------------------------------------- readable by a browser


def strict(text):
    def refuse(word):
        raise AssertionError(f"{word} is not JSON")
    return json.loads(text, parse_constant=refuse)


def test_infinity_in_a_config_reaches_the_browser_as_a_word(monkeypatch, tmp_path):
    """nvidia/Nemotron-Labs-Cascade-3-30B-A3B: time_step_limit = [0, inf]. No
    visitor could open the map; Python, which reads it back, saw nothing."""
    import gzip

    g = weights_view.weights_graph("o/inf", tensors=[("a.weight", [2, 2], "bf16")])
    g.config = {"time_step_limit": (0.0, float("inf")), "nested": {"x": [float("nan"), -float("inf")]}, "eps": 1e-5}
    doc = strict(gzip.decompress(cache.encode(g.to_json_dict())))
    assert doc["config"] == {"time_step_limit": [0.0, "Infinity"], "nested": {"x": ["NaN", "-Infinity"]}, "eps": 1e-5}
    with pytest.raises(ValueError):  # nothing else may slip one in
        cache.encode({"x": float("inf")})
    # an entry an older version wrote is read the same way
    monkeypatch.setenv("MODELMAP_CACHE", str(tmp_path))
    cache._path("o/old", "main").write_bytes(gzip.compress(b'{"config":{"t":[0.0,Infinity]}}'))
    assert cache.get("o/old", "main") == {"config": {"t": [0.0, "Infinity"]}}
    assert finite(True) is True and finite(3) == 3


def test_experts_are_traced_when_the_config_says_float32():
    """The same model stopped after 10 steps: transformers multiplies all
    experts in one operation that takes bf16 only."""
    from transformers import MixtralConfig, MixtralForCausalLM

    from modelmap.trace import run_trace

    c = MixtralConfig(vocab_size=64, hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    c._attn_implementation = "eager"
    with torch.device("meta"):
        m = MixtralForCausalLM(c)
    assert {p.dtype for p in m.parameters()} == {torch.float32}
    t = run_trace(m, c)
    assert t.fidelity == "full" and t.steps[-1].node == "lm_head", t.notes
    assert {p.dtype for p in m.parameters()} == {torch.float32}  # put back: the map shows what the model declares
