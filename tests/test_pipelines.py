"""Models from any installed library, and pipelines that mix them (design doc
§34): who describes a model does not matter, only whether the description
builds, and whether it agrees with the file. No network: tiny configs on disk."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import modelmap.assemble as assemble
from modelmap import edges, trace
from modelmap.analytics import Assumptions, compute_costs, plan_serving, summarize
from modelmap.annotate import annotate
from modelmap.export import to_markdown
from modelmap.extract import extract_graph
from modelmap.ids import Source
from modelmap.schema import Node, Repeat, TraceStep

FLUX = {
    "_class_name": "FluxTransformer2DModel", "patch_size": 1, "in_channels": 16, "num_layers": 3, "num_single_layers": 4,
    "attention_head_dim": 16, "num_attention_heads": 2, "joint_attention_dim": 32, "pooled_projection_dim": 32,
    "axes_dims_rope": [4, 4, 8], "guidance_embeds": True,
}
CLIP = {
    "model_type": "clip_text_model", "architectures": ["CLIPTextModel"], "hidden_size": 32, "intermediate_size": 64,
    "num_hidden_layers": 3, "num_attention_heads": 2, "vocab_size": 100, "max_position_embeddings": 77, "projection_dim": 32,
}
VAE = {
    "_class_name": "AutoencoderKL", "latent_channels": 4, "block_out_channels": [32, 32], "layers_per_block": 1,
    "down_block_types": ["DownEncoderBlock2D"] * 2, "up_block_types": ["UpDecoderBlock2D"] * 2,
}


def write(folder, files: dict):
    for name, content in files.items():
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(content))
    return folder


@pytest.fixture
def pipeline(tmp_path):
    write(tmp_path, {
        "model_index.json": {
            "_class_name": "FluxPipeline", "_diffusers_version": "0.43.0", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "vae": ["diffusers", "AutoencoderKL"], "transformer": ["diffusers", "FluxTransformer2DModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"], "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": [None, None],
        },
        "transformer/config.json": FLUX, "text_encoder/config.json": CLIP, "vae/config.json": VAE,
    })
    model, _ = assemble.build_part(FLUX)
    save_file({n: torch.zeros(p.shape, dtype=torch.float16) for n, p in model.named_parameters()},
              tmp_path / "transformer/diffusion_pytorch_model.safetensors")
    return tmp_path


def flows(graph, parent=""):
    return {(e.src, e.dst) for e in graph.edges if e.kind == "flow" and e.src.rpartition(".")[0] == parent}


def test_a_pipeline_is_one_connected_map_whatever_library_each_part_is_from(pipeline):
    g = extract_graph(f"local:{pipeline}", allow_local=True)
    assert g.fidelity == "full" and g.architecture == "FluxPipeline"
    # in the order they run, not the order the index lists them; no scheduler, no tokenizer
    assert [(p["name"], p["role"]) for p in g.parts] == [("text_encoder", "reads"), ("transformer", "draws"), ("vae", "decodes")]
    assert {p["makes"] for p in g.parts} == {"image"}
    assert flows(g) == {("text_encoder", "transformer"), ("transformer", "vae")}
    # inside the transformer the arrows are what the forward did: picture and words side by side into the layers
    inner = flows(g, "transformer")
    assert {("transformer.x_embedder", "transformer.transformer_blocks"), ("transformer.context_embedder", "transformer.transformer_blocks")} <= inner
    assert ("transformer.x_embedder", "transformer.context_embedder") not in inner
    assert {r.count for r in g.repeats if r.parent.startswith("transformer.")} == {3, 4}
    # each part's stored precision comes from its own folder
    by_id = {n.id: n for n in g.nodes}
    assert by_id["transformer.x_embedder"].dtype == "f16"
    url = by_id["transformer"].attrs["_src_url"]
    assert url.startswith("https://github.com/huggingface/diffusers/blob/v") and "/src/diffusers/models/" in url
    # the replay goes through all three, in order
    order = [s.node.split(".")[0] for s in g.trace]
    assert order == sorted(order, key=["text_encoder", "transformer", "vae"].index)


def test_a_part_nobody_can_build_leaves_the_others_on_the_map(pipeline):
    index = json.loads((pipeline / "model_index.json").read_text())
    index["text_encoder"] = ["transformers", "SomethingNew"]
    write(pipeline, {"model_index.json": index, "text_encoder/config.json": {"model_type": "not_yet_invented"}})
    g = extract_graph(f"local:{pipeline}", allow_local=True)
    assert [p["name"] for p in g.parts] == ["transformer", "vae"]
    assert g.fidelity == "structural"
    assert any(n.startswith("text_encoder is not on the map, nor in its totals") for n in g.notes)


def test_a_single_file_is_matched_to_the_config_beside_it(tmp_path):
    """Loose files, one folder per variant (chatrlabs/Qwen-Image-2.1-…): a
    config further down describes them, and the tensors prove it."""
    write(tmp_path, {"some-variant/config.json": FLUX})
    model, _ = assemble.build_part(FLUX)
    tensors = {f"model.diffusion_model.{n}": torch.zeros(p.shape, dtype=torch.bfloat16) for n, p in model.named_parameters()}
    save_file(tensors, tmp_path / "some-variant/model.safetensors")
    g = extract_graph(f"local:{tmp_path}", allow_local=True)
    assert g.architecture == "FluxTransformer2DModel" and g.fidelity == "full"
    assert [(p["name"], p["role"]) for p in g.parts] == [("", "draws")]
    assert {n.dtype for n in g.nodes if n.weight_shapes} == {"bf16"}
    assert any("tensors are in the file by name and shape" in n for n in g.notes)


def test_a_config_that_disagrees_with_the_file_is_not_used(tmp_path):
    write(tmp_path, {"config.json": FLUX})
    save_file({"blocks.0.w.weight": torch.zeros(8, 8), "blocks.1.w.weight": torch.zeros(8, 8)}, tmp_path / "model.safetensors")
    g = extract_graph(f"local:{tmp_path}", allow_local=True)
    assert g.fidelity == "weights" and not g.parts
    assert any("no description found matches the file" in n for n in g.notes)


def test_a_file_in_another_tools_naming_is_held_to_its_size():
    model, _ = assemble.build_part(FLUX)
    total = sum(p.numel() for p in model.parameters())
    assert assemble.agreement(model, [("double_blocks.0.w", [total], "f16")])[0] is None
    assert "in the file" in assemble.agreement(model, [("double_blocks.0.w", [2 * total], "f16")])[0]


def test_a_gated_base_is_known_by_what_the_hub_says_in_public(monkeypatch):
    """FLUX.1-dev's files need a licence click; that it is a FluxPipeline does
    not. The library's defaults stand in, for the file to confirm or refuse."""
    gated = type("GatedRepoError", (Exception,), {})
    monkeypatch.setattr(assemble, "read_json", lambda *a, **k: (_ for _ in ()).throw(gated("401 gated repo")))
    info = SimpleNamespace(config={"diffusers": {"_class_name": "FluxPipeline"}})
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", lambda self, repo, **k: info)
    src = Source("o/flux-gguf", "o/flux-gguf")
    found = list(assemble.candidates(src, Source("o/flux", "o/flux"), [], "main", None))
    assert [(c[1], c[2]) for c in found] == [({"guidance_embeds": True}, "FluxTransformer2DModel"), ({}, "FluxTransformer2DModel")]
    assert "gated" in found[0][0]


def test_only_modules_of_the_library_are_ever_built():
    for name in ("DiffusionPipeline", "logging", "FlowMatchEulerDiscreteScheduler", "no_such_thing"):
        with pytest.raises(ValueError, match="isn't in diffusers"):
            assemble.build_part({"_class_name": name})
    assert assemble._diffusers_class("path", "../../os") is None


# ------------------------------------------------------------- what feeds what


class Side(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.idle, self.out = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)

    def forward(self, x):
        q, k = self.a(x), self.b(x)
        self.idle(x.to(k.dtype))  # k is asked for its dtype, nothing more
        y = torch.zeros_like(q)
        y[:] = q + k
        return self.out(y)


def recorded(model, *args):
    rec = trace.Recorder()
    with torch.no_grad(), rec.listening(model):
        model(*args)
    return rec


def test_parts_that_run_side_by_side_are_not_a_chain():
    rec = recorded(Side().to("meta"), torch.zeros(1, 4, device="meta"))
    assert set(rec.links) == {("a", "out"), ("b", "out")}
    assert [s.node for s in rec.steps] == ["a", "b", "idle", "out"]
    # nothing is left behind on the model, or in torch
    assert not any(m._forward_hooks for m in Side().modules())


def node(i, parent, order=0):
    return Node(id=i, kind="linear", cls="Linear", parent=parent, depth=i.count(".") + 1, order=order, params=1)


def test_a_skip_is_drawn_between_big_parts_and_left_out_inside_a_layer():
    for top, kinds in (("", {("down", "up"): "aux"}), ("layers.0", {})):
        pre = f"{top}." if top else ""
        ns = [node(pre + n, top, i) for i, n in enumerate(("down", "mid", "up"))]
        steps = [TraceStep(i, n.id, [], []) for i, n in enumerate(ns)]
        links = [(pre + a, pre + b) for a, b in (("down", "mid"), ("mid", "up"), ("down", "up"))]
        got = {(e.src.removeprefix(pre), e.dst.removeprefix(pre)): e.kind for e in edges.build(ns, [], steps, links)}
        assert got == {("down", "mid"): "flow", ("mid", "up"): "flow"} | kinds


def test_layers_are_a_chain_and_experts_are_not():
    ns = [node("layers.0", "layers", 0), node("layers.3", "layers", 3), node("experts.0", "experts", 0), node("experts.1", "experts", 1)]
    reps = [Repeat("layers", "layers.0", 3, "s", ["0", "1", "2"]), Repeat("experts", "experts.0", 2, "t", ["0", "2"])]
    assert [(e.src, e.dst) for e in edges.build(ns, reps, [], [])] == [("layers.0", "layers.3")]


def test_a_forward_that_stopped_early_falls_back_to_the_declared_order_and_only_there():
    ns = [node(n, "", i) for i, n in enumerate(("a", "b", "c", "d"))]
    steps = [TraceStep(0, "a", [], []), TraceStep(1, "b", [], [])]
    assert {(e.src, e.dst) for e in edges.build(ns, [], steps, [("a", "b")], complete=False)} == {("a", "b"), ("b", "c"), ("c", "d")}
    # what a complete forward never ran gets no arrow
    assert {(e.src, e.dst) for e in edges.build(ns, [], steps, [("a", "b")])} == {("a", "b")}


def test_what_passes_between_the_parts():
    assert assemble.wiring(["text_encoder", "text_encoder_2", "unet", "vae"]) == [
        ("text_encoder", "unet"), ("text_encoder_2", "unet"), ("unet", "vae")]
    assert assemble.wiring(["text_encoder", "connectors", "transformer", "vae", "audio_vae", "vocoder"]) == [
        ("text_encoder", "connectors"), ("connectors", "transformer"), ("transformer", "vae"), ("transformer", "audio_vae"), ("audio_vae", "vocoder")]
    assert assemble.wiring(["text_encoder", "transformer", "transformer_2", "vae"]) == [
        ("text_encoder", "transformer"), ("transformer", "transformer_2"), ("transformer_2", "vae")]


# --------------------------------------------------------------------- numbers


def test_a_generator_has_no_context_to_pay_for(pipeline):
    doc = extract_graph(f"local:{pipeline}", allow_local=True).to_json_dict()
    short, long = (compute_costs(doc, None, Assumptions(T=t)).root for t in (7, 4096))
    assert short.kv_per_token == 0 and short.macs == long.macs > 0 and short.act_bytes == long.act_bytes
    p = plan_serving(doc)
    assert p.kv_bytes == 0 and p.fits and p.weight_bytes == pytest.approx(short.param_bytes)
    s = summarize(doc)
    assert s["cost"]["macs_per_token"] is None
    assert sum(x["params"] for x in s["parts"]) == s["params_total"]
    md = to_markdown(doc)
    assert "| transformer | FluxTransformer2DModel | removes noise, step by step |" in md and "KV cache |" not in md


def test_finding_a_class_in_its_file_happens_once_per_class(monkeypatch):
    import inspect

    import modelmap.annotate as an

    an._source_of.cache_clear()
    calls = []
    real = inspect.getsourcelines
    monkeypatch.setattr(an.inspect, "getsourcelines", lambda c: calls.append(c) or real(c))
    for i in range(20):
        annotate(f"l{i}", nn.Linear(2, 2))
    assert calls.count(nn.Linear) == 1


@pytest.mark.parametrize("name, macs, gb", [("qwen-image-2.1-gguf", None, 13.3), ("sdxl", None, None), ("wan2.2-t2v-a14b", None, None)])
def test_both_cost_models_agree_on_a_generator(name, macs, gb):
    """The numbers web/tests/parts.test.ts checks, from the Python twin."""
    import gzip
    from pathlib import Path

    doc = json.loads(gzip.decompress((Path(__file__).parent.parent / "web/tests/fixtures" / f"{name}.graph.json.gz").read_bytes()))
    root = compute_costs(doc).root
    assert root.kv_per_token == 0 and root.macs > 0
    if gb:
        assert root.param_bytes / 2**30 == pytest.approx(gb, abs=0.05)


def test_two_generators_are_compared_by_the_part_that_draws(pipeline, tmp_path_factory):
    from modelmap.compare import align

    other = tmp_path_factory.mktemp("other")
    write(other, {"model_index.json": json.loads((pipeline / "model_index.json").read_text()),
                  "transformer/config.json": FLUX | {"num_layers": 5}, "text_encoder/config.json": CLIP, "vae/config.json": VAE})
    a, b = (extract_graph(f"local:{p}", allow_local=True).to_json_dict() for p in (pipeline, other))
    assert [(c.field, c.a, c.b) for c in align(a, b).config_diff] == [("num_layers", "3", "5")]


def test_an_index_can_neither_run_the_repos_code_nor_leave_its_folder(pipeline):
    index = json.loads((pipeline / "model_index.json").read_text())
    index["../../elsewhere"] = ["diffusers", "AutoencoderKL"]
    index["text_encoder"] = ["transformers", "Mine"]
    ran = pipeline / "ran"
    write(pipeline, {"model_index.json": index, "text_encoder/config.json": {
        "model_type": "mine", "auto_map": {"AutoConfig": "configuration_mine.MineConfig"}}})
    (pipeline / "text_encoder/configuration_mine.py").write_text(f"open({str(ran)!r}, 'w').close()\nclass MineConfig: pass\n")
    g = extract_graph(f"local:{pipeline}", allow_local=True)
    assert [p["name"] for p in g.parts] == ["transformer", "vae"]
    assert not ran.exists() and not any("elsewhere" in n for n in g.notes)
