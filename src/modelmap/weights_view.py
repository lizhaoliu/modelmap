"""Fallback ladder, rung 3 (design doc §05): a structural tree from
safetensors headers alone — tensor names, shapes, and dtypes via HTTP range
reads (or local files, or a GGUF tensor table). Explore-only: no classes,
no trace; the main path only when names and shapes settle it (spine.py)."""

from __future__ import annotations

import json
import os
import re
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

from huggingface_hub import get_safetensors_metadata, parse_safetensors_file_metadata

from modelmap import collapse, spine
from modelmap.hubio import is_auth_error, repo_files, repo_info, with_retries
from modelmap.schema import SCHEMA_VERSION, Edge, Graph, Node

MAX_FILES = 300


def _collect_tensors(model_id: str, revision: str, token: str | None, notes: list[str]):
    """Tensor name → TensorInfo for the whole repo.

    Fast path: the standard root-level model.safetensors(.index.json). Then
    every *.safetensors the index didn't cover (audio tokenizers, codecs,
    diffusers-style components in subfolders), namespaced by folder so
    components don't collide ("transformer/…" → "transformer.blocks.0…").
    Auth failures (gated repos) propagate — the caller's message about
    accepting the license is the fix, not "no headers"."""
    tensors: dict = {}
    covered: set[str] | None = None
    try:
        meta = with_retries(
            lambda: get_safetensors_metadata(model_id, revision=revision, token=token)
        )
        for fm in meta.files_metadata.values():
            tensors.update(fm.tensors)
        covered = set(meta.files_metadata)
    except Exception as e:
        if is_auth_error(e):
            raise

    try:
        listing = repo_files(model_id, revision, token)
    except Exception as e:
        if not tensors or is_auth_error(e):
            raise
        return tensors  # the indexed files are enough; don't fail on a listing hiccup
    files = [
        f for f in listing
        if f.endswith(".safetensors") and (covered is None or f not in covered)
    ]
    if not files and not tensors:
        raise ValueError(f"'{model_id}' has no safetensors files to build a weights view from")
    if len(files) > MAX_FILES:
        notes.append(f"repo has {len(files)} safetensors files; reading the first {MAX_FILES}")
        files = files[:MAX_FILES]

    failed = 0
    clobbered = 0

    def header(f: str):
        try:
            return with_retries(lambda: parse_safetensors_file_metadata(model_id, f, revision=revision, token=token))
        except Exception as e:
            if is_auth_error(e):
                raise
            return None

    # side by side, merged in the listing's order: one after another, a repo of
    # 216 loose files (Kijai/WanVideo_comfy) outlasted the request's time limit
    with ThreadPoolExecutor(6) as ex:
        headers = list(ex.map(header, files))
    for f, fm in zip(files, headers):
        prefix = f.rsplit("/", 1)[0].replace("/", ".") + "." if "/" in f else ""
        if fm is None:
            failed += 1
            continue
        for tname, info in fm.tensors.items():
            if prefix + tname in tensors:
                clobbered += 1
            tensors[prefix + tname] = info
    if failed:
        notes.append(f"{failed} safetensors files could not be parsed")
    if clobbered:
        notes.append(
            f"{clobbered} tensor names appear in more than one file (precision or variant "
            "re-exports of one component) — the map keeps one copy of each"
        )
    if not tensors:
        raise ValueError(f"could not read any safetensors headers from '{model_id}'")
    return tensors


TensorTriple = tuple[str, list[int], str]  # (name, shape, dtype)

_SHARD = re.compile(r"-\d{5}-of-\d{5}(?=\.safetensors$)")
_VARIANT = re.compile(r"\.(fp16|fp32|bf16|int8|non_ema|ema)(?=[.-])", re.I)


def main_files(files: list[str], folder: str) -> list[str]:
    """The safetensors of one component folder: its plain export, or one of
    its precision variants when that is all there is."""
    here = [f for f in files if f.endswith(".safetensors") and f.rpartition("/")[0] == folder]
    sets: dict[str, list[str]] = defaultdict(list)
    for f in here:
        sets[_SHARD.sub("", f)].append(f)
    if not sets:
        return []
    best = min(sets, key=lambda s: (bool(_VARIANT.search(s)), "consolidated" in s, s))
    return sorted(sets[best])


def file_sets(src, files: list[str], revision: str, token: str | None) -> list[list[str]]:
    """Every *.safetensors of the repo, shards together, biggest set first."""
    here = [f for f in files if f.endswith(".safetensors")]
    if not here:
        return []
    if src.local:
        size = {f: os.path.getsize(src.repo if os.path.isfile(src.repo) else os.path.join(src.repo, f)) for f in here}
    else:
        size = {s.rfilename: s.size or 0 for s in repo_info(src.repo, revision, token).siblings or []}
    sets: dict[str, list[str]] = defaultdict(list)
    for f in here:
        sets[_SHARD.sub("", f)].append(f)
    return sorted((sorted(g) for g in sets.values()), key=lambda g: (-sum(size.get(f, 0) for f in g), g))


def tensors_of(src, files: list[str], revision: str, token: str | None) -> list[TensorTriple]:
    """The tensor tables of these files, side by side: a pipeline has a dozen."""
    def one(f: str) -> list[TensorTriple]:
        if src.local:
            return local_safetensors(src.repo if os.path.isfile(src.repo) else os.path.join(src.repo, f))
        fm = with_retries(lambda: parse_safetensors_file_metadata(src.repo, f, revision=revision, token=token))
        return [(t, list(i.shape), str(i.dtype).lower()) for t, i in fm.tensors.items()]
    with ThreadPoolExecutor(6) as ex:
        return [t for part in ex.map(one, files[:40]) for t in part]


def local_safetensors(path: str) -> list[TensorTriple]:
    """Tensor table of every *.safetensors under a local checkpoint dir (or a
    single file): the 8-byte header length + JSON header, no tensor data."""
    files = [path] if os.path.isfile(path) else sorted(
        os.path.join(root, f)
        for root, _, fs in os.walk(path)
        for f in fs
        if f.endswith(".safetensors")
    )
    out: list[TensorTriple] = []
    for fp in files[:MAX_FILES]:
        with open(fp, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        rel = os.path.relpath(fp, path) if os.path.isdir(path) else ""
        prefix = rel.rsplit("/", 1)[0].replace("/", ".") + "." if "/" in rel else ""
        for tname, info in header.items():
            if tname == "__metadata__":
                continue
            out.append((prefix + tname, list(info["shape"]), str(info["dtype"]).lower()))
    return out


def weights_graph(
    model_id: str,
    revision: str = "main",
    token: str | None = None,
    notes: list[str] | None = None,
    tensors: Iterable[TensorTriple] | None = None,
    **extra,
) -> Graph:
    notes = list(notes or [])
    if tensors is None:
        tensors = [
            (tname, list(info.shape), str(info.dtype).lower())
            for tname, info in _collect_tensors(model_id, revision, token, notes).items()
        ]
    tensors = _unpack_mx(_unpack_nvfp4(list(tensors), notes), notes)

    # "model.layers.0.self_attn.q_proj.weight" → module "…q_proj", tensor "weight"
    mod_weights: dict[str, dict[str, list[int]]] = defaultdict(dict)
    mod_dtypes: dict[str, Counter] = defaultdict(Counter)
    for tname, shape, dtype in tensors:
        mod, _, leaf = tname.rpartition(".")
        mod = mod or tname
        mod_weights[mod][leaf] = list(shape)
        mod_dtypes[mod][dtype] += 1

    params_by_node: dict[str, int] = defaultdict(int)
    node_ids: set[str] = set()
    for mod, ws in mod_weights.items():
        p = sum(_numel(s) for s in ws.values())
        parts = mod.split(".")
        for i in range(1, len(parts) + 1):
            nid = ".".join(parts[:i])
            node_ids.add(nid)
            params_by_node[nid] += p

    siblings: dict[str, list[str]] = defaultdict(list)
    for nid in node_ids:
        parent = nid.rsplit(".", 1)[0] if "." in nid else None
        siblings[parent].append(nid)
    order: dict[str, int] = {}
    for ks in siblings.values():
        ks.sort(key=_natural_key)
        for i, nid in enumerate(ks):
            order[nid] = i

    nodes = []
    for nid in sorted(node_ids, key=_natural_key):
        leaf = nid.rsplit(".", 1)[-1]
        dtype = mod_dtypes[nid].most_common(1)[0][0] if mod_dtypes.get(nid) else None
        nodes.append(Node(
            id=nid,
            kind=_classify_name(leaf, is_leaf=nid in mod_weights),
            cls="?",
            parent=nid.rsplit(".", 1)[0] if "." in nid else None,
            depth=nid.count(".") + 1,
            order=order[nid],
            params=params_by_node[nid],
            dtype=dtype,
            weight_shapes=mod_weights.get(nid),
        ))

    nodes, repeats = collapse.collapse_repeats(nodes)
    # A tensor table says what there is, never what runs after what: siblings
    # come sorted by name, and an arrow from to_k to to_out would be made up.
    # Only the layers of a stack carry their order in their numbers (experts
    # are numbered too, but they stand side by side), and the main path when
    # names and shapes settle it (spine.py).
    path, edges = spine.find(mod_weights)
    for n in nodes:
        if path and n.id == path[-1] and len(mod_weights.get(n.id, {}).get("weight", ())) == 2:
            n.kind = "head"
    kids: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        if n.parent in {r.parent for r in repeats} and "expert" not in n.parent.rsplit(".", 1)[-1]:
            kids[n.parent].append(n)
    for ks in kids.values():
        ks.sort(key=lambda n: n.order)
        edges.extend(Edge(src=a.id, dst=b.id) for a, b in zip(ks, ks[1:]))

    return Graph(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        revision=revision,
        fidelity="weights",
        architecture=None,
        params_total=sum(_numel(shape) for _, shape, _ in tensors),
        config={},
        nodes=nodes,
        repeats=repeats,
        edges=edges,
        trace=[],
        notes=notes,
        path=path,
        **extra,
    )


_NVFP4_BLOCK = 16  # values per scale
_NVFP4_SIDE = ("_scale", "_amax", "_outer_scale_denominator")


def _unpack_nvfp4(tensors: list[TensorTriple], notes: list[str]) -> list[TensorTriple]:
    """NVFP4 exports (TensorRT Model Optimizer) store a quantized weight as
    packed bytes — two 4-bit values per uint8 — beside a table with one FP8
    scale per 16 values. Read as stored, a 26.4B model counts 17.9B: half of
    every packed weight is missing, and the scale tables are counted as
    parameters. Recognized by that geometry alone (no config needed): the
    weight gets its real shape back, the format's own side tensors are left
    out of the map."""
    by_name = {name: (shape, dtype) for name, shape, dtype in tensors}
    unpacked: dict[str, list[int]] = {}
    for name, (shape, dtype) in by_name.items():
        scale = by_name.get(name + "_scale")
        if dtype != "u8" or not shape or scale is None:
            continue
        s = scale[0]
        if len(s) == len(shape) and s[:-1] == shape[:-1] and s[-1] * _NVFP4_BLOCK == shape[-1] * 2:
            unpacked[name] = [*shape[:-1], shape[-1] * 2]
    if not unpacked:
        return tensors
    side = {name + sfx for name in unpacked for sfx in _NVFP4_SIDE}
    out: list[TensorTriple] = []
    tables = 0
    for name, shape, dtype in tensors:
        if name in unpacked:
            out.append((name, unpacked[name], "nvfp4"))
        elif name in side:
            tables += _numel(shape)
        else:
            out.append((name, shape, dtype))
    notes.append(
        f"{len(unpacked)} weight tensors are NVFP4-packed (two 4-bit values per stored byte): shapes and "
        f"parameter counts shown are the unpacked ones; their scale tables ({_fmt_count(tables)} values) "
        "are part of the format, not parameters"
    )
    return out


_MX_BLOCK = 32  # values per scale in the OCP microscaling (MX) formats


def _unpack_mx(tensors: list[TensorTriple], notes: list[str]) -> list[TensorTriple]:
    """Microscaling exports (DeepSeek-V4.1) put a `scale` table of F8_E8M0
    beside each quantized `weight`: one power of two per 32 values. E8M0 can
    hold nothing else, so those tables are never parameters. FP4 weights have
    no dtype of their own in safetensors and come as bytes, two values in each:
    the scale table gives the real length away. Read as stored,
    DeepSeek-V4.1-Flash (763B) counts 508B."""
    by_name = {name: (shape, dtype) for name, shape, dtype in tensors}

    def scale_of(name: str) -> str | None:
        return next((k for k in (name.removesuffix("weight") + "scale", name + "_scale") if k != name and k in by_name), None)

    real: dict[str, list[int]] = {}
    side: set[str] = set()
    for name, (shape, dtype) in by_name.items():
        scale = scale_of(name)
        if scale is None or not shape:
            continue
        s, kind = by_name[scale]
        # mistral keeps the scales as plain bytes: there the shapes alone have to say it
        if dtype in ("i8", "u8") and kind in ("f8_e8m0", "u8") and s[:-1] == shape[:-1] and s[-1] * _MX_BLOCK == shape[-1] * 2:
            real[name] = [*shape[:-1], shape[-1] * 2]
        if kind == "f8_e8m0" or name in real:
            side.add(scale)
    packed, tables = len(real), sum(_numel(by_name[n][0]) for n in side)
    out = [(n, real.get(n, shape), "mxfp4" if n in real else dtype) for n, shape, dtype in tensors if n not in side]
    if packed:
        notes.append(
            f"{packed} weight tensors are FP4-packed (two 4-bit values per stored byte): shapes and "
            f"parameter counts shown are the unpacked ones"
        )
    if tables:
        notes.append(f"the scale tables of the quantized weights ({_fmt_count(tables)} values) are part of the format, not parameters")
    return out


def _fmt_count(n: int) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.3g}{unit}"
    return str(n)


def _classify_name(leaf: str, is_leaf: bool) -> str:
    l = leaf.lower()
    if "rotary" in l:
        return "module"
    if "embed" in l or l in ("wte", "wpe"):
        return "embedding"
    if l in ("lm_head", "score", "classifier"):
        return "head"
    if l in ("self_attn", "attn", "attention", "cross_attn"):
        return "attention"
    if l == "experts":
        return "moe"
    if l in ("mlp", "ffn", "intermediate") or "expert" in l:
        return "mlp"
    if "norm" in l or l == "ln_f" or l.startswith("ln_"):
        return "norm"
    if l.endswith("_proj") or l in ("fc1", "fc2", "dense", "proj", "gate", "query", "key", "value"):
        return "linear"
    return "module" if is_leaf else "container"


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _natural_key(nid: str):
    return [(0, int(p)) if p.isdigit() else (1, p) for p in nid.split(".")]
