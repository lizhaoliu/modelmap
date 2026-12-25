"""Per-module metadata beyond shapes: what the module object already knows.

Annotators run over every module during extraction and return a flat
dict merged into the node's `attrs`. Built-ins harvest `extra_repr()`
(in_features, kernel_size, eps, …) and the defining source location (with a
GitHub link for transformers / torch classes). Register your own with
@register_annotator (see EXTENDING.md).
"""

from __future__ import annotations

import functools
import inspect
import os
import re
import sys
from typing import Any, Callable

from torch import nn

Annotator = Callable[[str, nn.Module], dict[str, Any] | None]  # (qualified name, module)
_ANNOTATORS: list[Annotator] = []


def register_annotator(fn: Annotator) -> Annotator:
    _ANNOTATORS.append(fn)
    return fn


def annotate(name: str, module: nn.Module) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fn in _ANNOTATORS:
        try:
            r = fn(name, module)
        except Exception:  # never let an annotator break extraction
            continue
        if r:
            out.update({k: v for k, v in r.items() if v is not None and v != ""})
    return out


# ------------------------------------------------------------ extra_repr

_POSITIONAL = {  # torch classes whose extra_repr leads with positional values
    "Embedding": ("num_embeddings", "embedding_dim"),
    "Conv1d": ("in_channels", "out_channels"), "Conv2d": ("in_channels", "out_channels"),
    "Conv3d": ("in_channels", "out_channels"), "ConvTranspose2d": ("in_channels", "out_channels"),
    "LayerNorm": ("normalized_shape",), "GroupNorm": ("num_groups", "num_channels"),
    "BatchNorm1d": ("num_features",), "BatchNorm2d": ("num_features",),
    "MultiheadAttention": ("embed_dim", "num_heads"),
}


def _split_top_level(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


@register_annotator
def _extra_repr(name: str, module: nn.Module) -> dict[str, Any] | None:
    try:
        text = module.extra_repr()
    except Exception:
        return None
    if not text or len(text) > 400:
        return None
    out: dict[str, Any] = {}
    positional = list(_POSITIONAL.get(type(module).__name__, ()))
    pi = 0
    for part in _split_top_level(text):
        if "=" in part and re.match(r"^[A-Za-z_]\w*\s*=", part):
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            key = positional[pi] if pi < len(positional) else ("shape" if part.startswith("(") else f"arg{pi}")
            out[key] = part
            pi += 1
    return out


# ------------------------------------------------------------ source link

_ROOTS: list[tuple[str, str, str]] = []  # (abs package dir, github repo, ref)


def _roots() -> list[tuple[str, str, str]]:
    if _ROOTS and ("diffusers" not in sys.modules or any(r[1].endswith("/diffusers") for r in _ROOTS)):
        return _ROOTS
    _ROOTS.clear()
    try:
        import transformers

        _ROOTS.append((os.path.dirname(transformers.__file__), "huggingface/transformers",
                       f"v{transformers.__version__}"))
    except Exception:
        pass
    diffusers = sys.modules.get("diffusers")  # loaded only for the models that need it
    if diffusers is not None:
        _ROOTS.append((os.path.dirname(diffusers.__file__), "huggingface/diffusers", f"v{diffusers.__version__}"))
    try:
        import torch

        ver = torch.__version__.split("+")[0]
        _ROOTS.append((os.path.dirname(torch.__file__), "pytorch/pytorch", f"v{ver}"))
    except Exception:
        pass
    return _ROOTS


@register_annotator
def _source(name: str, module: nn.Module) -> dict[str, Any] | None:
    return _source_of(type(module), len(_roots()))


@functools.lru_cache(maxsize=4096)
def _source_of(cls: type, _known_roots: int) -> dict[str, Any] | None:
    """Finding a class in its file means parsing that file: once per class, not
    once per module (a U-Net has 2,700 modules of 60 classes)."""
    try:
        file = inspect.getsourcefile(cls)
        line = inspect.getsourcelines(cls)[1]
    except (TypeError, OSError):
        return None
    if not file or file.startswith(os.path.dirname(__file__)):  # modelmap's own wrapper is nobody's source
        return None
    for root, repo, ref in _roots():
        if file.startswith(root):
            rel = os.path.relpath(file, root).replace(os.sep, "/")
            package = os.path.basename(root)
            sub = "torch/" if package == "torch" else f"src/{package}/"
            return {
                "_src": f"{os.path.basename(root)}/{rel}:{line}",
                "_src_url": f"https://github.com/{repo}/blob/{ref}/{sub}{rel}#L{line}",
            }
    return {"_src": f"{os.path.basename(file)}:{line}"}


# ------------------------------------------------------------- plugins

def load_plugins() -> list[str]:
    """Import modules named in $MODELMAP_PLUGINS (comma-separated). Importing
    is how a plugin registers its input builders and annotators."""
    import importlib

    loaded = []
    for mod in filter(None, (m.strip() for m in os.environ.get("MODELMAP_PLUGINS", "").split(","))):
        try:
            importlib.import_module(mod)
            loaded.append(mod)
        except Exception as e:  # report, don't fail extraction
            loaded.append(f"{mod} (failed: {type(e).__name__}: {e})")
    return loaded
