"""One model out of whatever library defines its parts (design doc §34).

A repo says what it holds in one of three ways: a config.json with a
`model_type` (transformers), one with a `_class_name` (diffusers), or a
model_index.json that lists parts from both. `build_part` turns any of them
into a module tree on the meta device; everything after that — tracing, arrows,
dtypes, costs — works on modules and does not ask where they came from.

Only classes of the installed libraries are ever used: a name in a repo picks
one of them, it never imports code of its own.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import re
import typing
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import nn

from modelmap import trace
from modelmap.hubio import is_auth_error, is_rate_limited, with_retries
from modelmap.ids import Source
from modelmap.schema import TraceStep

log = logging.getLogger(__name__)

INDEX = "model_index.json"
_NOT_A_MODEL = re.compile(r"tokenizer|scheduler|processor|feature_extractor|safety_checker|guider|watermark")
_DRAWS = re.compile(r"^(transformer|unet|prior|decoder|dit|denoiser)(_\d+)?$")
_READS = re.compile(r"encoder|text|image_encoder")


class RawConfig:
    """A plain config.json, with the few manners extraction expects."""

    def __init__(self, raw: dict[str, Any], cls: str):
        self._raw = {k: v for k, v in raw.items() if not k.startswith("_")}
        self.architectures = [cls]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["_raw"][name]
        except KeyError:
            raise AttributeError(name) from None

    def to_dict(self) -> dict[str, Any]:
        return dict(self._raw)


@dataclass
class Part:
    name: str
    model: nn.Module
    config: Any


@dataclass
class Assembly:
    """A pipeline's parts in the order they run."""

    cls: str
    parts: list[Part]
    makes: str = "image"
    missing: dict[str, str] = field(default_factory=dict)  # part → why it could not be built


# ------------------------------------------------------------------ reading


def read_json(src: Source, path: str, revision: str, token: str | None) -> dict[str, Any] | None:
    """A small JSON file of the repo; None when it has none."""
    try:
        if src.local:
            file = os.path.join(src.repo, path)
        else:
            from huggingface_hub import hf_hub_download

            file = with_retries(lambda: hf_hub_download(src.repo, path, revision=revision, token=token))
        with open(file, encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, dict) else None
    except Exception as e:
        if is_auth_error(e) or is_rate_limited(e):
            raise
        return None


# ----------------------------------------------------------------- building


def _diffusers_class(name: str, library: str = "diffusers") -> type[nn.Module] | None:
    import diffusers

    cls = getattr(diffusers, name, None)
    if cls is None and re.fullmatch(r"[a-z0-9_]+", library) and library != "diffusers":
        # a pipeline's private part ("ltx2": "LTX2Vocoder") lives beside the pipeline
        try:
            cls = getattr(importlib.import_module(f"diffusers.pipelines.{library}"), name, None)
        except ImportError:
            return None
    # a name whose own dependencies are missing resolves to a stub that is no module
    return cls if isinstance(cls, type) and issubclass(cls, nn.Module) else None


def build_part(raw: dict[str, Any], cls: str | None = None, library: str = "diffusers", config: Callable[[], Any] | None = None) -> tuple[nn.Module, Any]:
    """(module on the meta device, its config). `config` loads a transformers
    config when the part is one of theirs. Raises ValueError with the reason."""
    if raw.get("model_type") and config is not None:
        from modelmap.extract import UnsupportedArchitectureError, _instantiate_meta

        try:
            c = config()
            if cls:
                c.architectures = [cls]
            c._attn_implementation = "eager"
            return _instantiate_meta(c, False), c
        except (UnsupportedArchitectureError, ValueError, KeyError) as e:
            raise ValueError(str(e).split("\n")[0][:200]) from e
    name = cls or raw.get("_class_name")
    if not isinstance(name, str):
        raise ValueError("its config names neither a model type nor a class")
    kind = _diffusers_class(name, library)
    if kind is None:
        import diffusers

        raise ValueError(f"`{name}` isn't in diffusers {diffusers.__version__}")
    c = RawConfig(raw, name)
    try:
        with torch.device("meta"):
            model = kind.from_config(c.to_dict()) if hasattr(kind, "from_config") else kind(**c.to_dict())
    except Exception as e:
        raise ValueError(f"{name}: {type(e).__name__}: {str(e)[:160]}") from e
    # the config as the class completed it: a repo states only what it changed
    whole = getattr(model, "config", None)
    return model.eval(), RawConfig(dict(whole), name) if isinstance(whole, dict) else c


def pipeline(src: Source, index: dict[str, Any], revision: str, token: str | None) -> Assembly:
    """Build every part a model_index.json lists, in the order they run."""
    import diffusers
    from transformers import AutoConfig

    cls = str(index.get("_class_name") or "Pipeline")
    listed = {
        k: v for k, v in index.items()
        # the name becomes a folder and a module id: a plain word or nothing
        if re.fullmatch(r"\w+", k) and isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v) and not _NOT_A_MODEL.search(k)
    }
    # the pipeline class declares the order its parts run in
    said = str(getattr(getattr(diffusers, cls, None), "model_cpu_offload_seq", None) or "").split("->")
    order = [n for n in said if n in listed]
    rank = lambda n: 0 if _READS.search(n) else 2 if "vae" in n or "vocoder" in n else 1  # noqa: E731
    order += sorted((n for n in listed if n not in order), key=rank)
    if any(n not in said for n in order):
        order.sort(key=rank)
    out = Assembly(cls, [], _makes(getattr(diffusers, cls, None), cls))
    for name in order:
        library, part_cls = listed[name]
        raw = read_json(src, f"{name}/config.json", revision, token)
        if raw is None:
            out.missing[name] = f"{part_cls}: no config in the repo"
            continue
        where = os.path.join(src.repo, name) if src.local else src.repo
        kw = {} if src.local else {"subfolder": name, "revision": revision, "token": token}
        try:
            model, config = build_part(raw, part_cls, library, lambda: with_retries(lambda: AutoConfig.from_pretrained(where, trust_remote_code=False, **kw)))
        except ValueError as e:
            out.missing[name] = str(e)
            continue
        out.parts.append(Part(name, model, config))
    return out


def _makes(pipeline_cls: type | None, name: str) -> str:
    """image, video or sound: which processor the pipeline hands its result to."""
    try:
        source = inspect.getsource(pipeline_cls.__init__) if pipeline_cls else ""
    except (OSError, TypeError):
        source = ""
    if "VideoProcessor(" in source or (not source and re.search(r"video|3D", name, re.I)):
        return "video"
    return "sound" if re.search(r"audio|music", name, re.I) else "image"


def role(name: str, model: nn.Module) -> str:
    """What a part is for. `name` is its folder, "" for a model by itself."""
    cls = type(model).__name__
    if "vocoder" in name or "Vocoder" in cls:
        return "sounds"
    if hasattr(model, "encode") and hasattr(model, "decode"):
        return "decodes"
    if name:
        return "draws" if _DRAWS.match(name) else "reads" if _READS.search(name) else "connects"
    return "draws" if re.search(r"Transformer|UNet|DiT", cls) and "ControlNet" not in cls else "other"


def described(name: str, model: nn.Module, config: Any, makes: str | None = None) -> dict[str, Any]:
    """One entry of the document's `parts`."""
    cls = type(model).__name__
    raw = {k: v for k, v in config.to_dict().items() if not k.startswith("_")}
    return {"name": name, "cls": cls, "role": role(name, model), "makes": makes or _makes(None, cls), "config": raw}


def as_module(a: Assembly) -> nn.Module:
    """The parts under one root, named as the repo's folders are."""
    root = type(a.cls, (nn.Module,), {"__module__": __name__})()
    for p in a.parts:
        root.add_module(p.name, p.model)
    return root.eval()


# ------------------------------------------------------------------ running


def run(a: Assembly, seq_len: int) -> trace.Traced:
    """Each part run by itself; what passes between them is the pipeline's
    business, and it is always the same: what reads the prompt feeds what
    draws, and what draws feeds what turns the result into pixels or sound."""
    steps: list[TraceStep] = []
    links = wiring([p.name for p in a.parts])
    notes: list[str] = []
    fidelity = "full" if a.parts and not a.missing else "structural"
    for p in a.parts:
        t = trace.run_trace(p.model, p.config, seq_len=seq_len)
        if t.fidelity != "full":
            fidelity = "structural"
        steps += [TraceStep(0, f"{p.name}.{s.node}", s.inputs, s.outputs) for s in t.steps]
        links += [(f"{p.name}.{x}", f"{p.name}.{y}") for x, y in t.links]
        notes += [f"{p.name}: {n}" for n in t.notes]
    for i, s in enumerate(steps):
        s.step = i
    return trace.Traced(steps, fidelity, notes, links, wired=True)


def wiring(names: list[str]) -> list[tuple[str, str]]:
    draws = [n for n in names if _DRAWS.match(n)]
    if not draws:
        return list(zip(names, names[1:]))
    before, after = names[: names.index(draws[0])], [n for n in names[names.index(draws[0]) :] if n not in draws]
    between = [n for n in before if not _READS.search(n)]  # LTX-2's connectors stand between text encoder and transformer
    readers = [n for n in before if n not in between]
    path = between + draws
    links = [(r, path[0]) for r in readers] + list(zip(path, path[1:]))
    last = draws[-1]
    for n in after:
        maker = next((m for m in after if m == "audio_vae"), None) if n == "vocoder" else None
        links.append((maker or last, n))
    return links


# ----------------------------------------------------- whose weights are these


def agreement(model: nn.Module, tensors: list[tuple[str, list[int], str]]) -> tuple[str | None, str, bool]:
    """(problem, evidence, exact): does a file hold this model? Best case every
    tensor has its place, by name and shape. Files in another tool's naming
    are held to the parameter total, as a GGUF of a language model is."""
    mine = {n: list(p.shape) for n, p in model.named_parameters()}
    named = {_plain(n): list(s) for n, s, _ in tensors}
    held = sum(1 for n in mine if n in named)
    if mine and held == len(mine):
        wrong = [n for n in mine if named[n] != mine[n] and _numel(named[n]) == _numel(mine[n])]
        if not wrong:
            same = sum(1 for n in mine if named[n] == mine[n])
            return None, f"all {len(mine)} of its tensors are in the file by name" + (" and shape" if same == len(mine) else ""), True
        return f"{len(wrong)} tensors have another shape ({wrong[0]})", "", False
    want = sum(p.numel() for p in model.parameters())
    have = sum(_numel(s) for s in named.values())
    off = abs(have - want) / max(want, 1)
    if off > 0.01:
        return f"{want / 1e9:.2f}B parameters vs {have / 1e9:.2f}B in the file", "", False
    return None, f"{want / 1e9:.2f}B parameters — " + ("an exact match" if have == want else f"within {off:.2%}"), have == want


_WRAPPED = re.compile(r"^(model\.diffusion_model\.|diffusion_model\.|transformer\.|model\.)(?=.)")


def _plain(name: str) -> str:
    return _WRAPPED.sub("", name)


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def candidates(src: Source, base: Source | None, files: list[str], revision: str, token: str | None):
    """(where it is described, raw config, class, library) for every diffusers
    model that this repo or the one it was made from describes; the part that
    draws first, since that is what people quantize and fine-tune."""
    seen: list[dict[str, Any]] = []
    for f in sorted((f for f in files if f == "config.json" or f.endswith("/config.json")), key=lambda f: (f.count("/"), f))[:6]:
        raw = read_json(src, f, revision, token)
        if raw and isinstance(raw.get("_class_name"), str) and raw not in seen:
            seen.append(raw)
            yield f"this repo's {f}", raw, raw["_class_name"], "diffusers"
    if base is None:
        return
    try:
        index = read_json(base, INDEX, "main", token)
    except Exception as e:
        if not is_auth_error(e):
            raise
        yield from _by_public_name(base, token)
        return
    if index is None:
        raw = read_json(base, "config.json", "main", token)
        if raw and isinstance(raw.get("_class_name"), str):
            yield base.repo, raw, raw["_class_name"], "diffusers"
        return
    parts = [(k, v) for k, v in index.items() if isinstance(v, list) and len(v) == 2 and v[0] and v[0] != "transformers" and not _NOT_A_MODEL.search(k)]
    for name, (library, cls) in sorted(parts, key=lambda p: 0 if _DRAWS.match(p[0]) else 1):
        raw = read_json(base, f"{name}/config.json", "main", token)
        if raw is not None:
            yield f"{base.repo} ({name})", raw, cls, library


def _by_public_name(base: Source, token: str | None):
    """A gated base (FLUX.1-dev) keeps its files to those who accepted its
    terms, but the Hub says in public which pipeline it is. The library's own
    defaults for that pipeline's denoiser are tried in its place; as with any
    other candidate, the file has the last word."""
    import diffusers
    from huggingface_hub import HfApi

    info = with_retries(lambda: HfApi(token=token).model_info(base.repo))
    said = (info.config or {}).get("diffusers") if isinstance(info.config, dict) else None
    name = said.get("_class_name") if isinstance(said, dict) else None
    pipe = getattr(diffusers, name, None) if isinstance(name, str) else None
    try:
        hints = typing.get_type_hints(pipe.__init__) if pipe is not None else {}
    except Exception:
        return
    for part, kind in hints.items():
        if not (_DRAWS.match(part) and isinstance(kind, type) and issubclass(kind, nn.Module)):
            continue
        takes = inspect.signature(kind.__init__).parameters
        for raw in ([{"guidance_embeds": True}] if "guidance_embeds" in takes else []) + [{}]:
            yield f"diffusers' defaults for a {name} ({base.repo} is gated)", raw, kind.__name__, "diffusers"
