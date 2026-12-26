"""The main path of a model nobody here has the code for (design doc §36).

A tensor table says what there is, not what runs after what, and siblings
chained by name are made up (§33). But one path can be read off it: a table
with a row per token of the vocabulary can only be where text goes in, the
numbered layers that work at that table's width come next, and a second table
of the same shape is where the scores come out. It is drawn only when names
and shapes agree and nothing else fits as well; otherwise there is no path."""

from __future__ import annotations

import math
import re
from collections import defaultdict

from modelmap.edges import _siblings
from modelmap.schema import Edge

_NUMBERED = re.compile(r"(^|\.)\d+(\.|$)")
_A_LAYER = re.compile(r"(^|\.)\d+\.")  # inside a numbered part: not a plain step like "proj.0"
_TOKENS_IN = re.compile(r"(^|\.)(embed|wte|shared|token_embd|embed_in|\w*embed_?tokens|\w*(tok|token|word)_?embeddings?|embeddings?)$")
_NORM = re.compile(r"norm|^ln_f$|^ln_final$", re.I)
_PATCH = re.compile(r"patch", re.I)
_VOCAB = 5000  # a table this tall is a vocabulary; a smaller one needs its way out to prove it

Shapes = dict[str, dict[str, list[int]]]  # module → {tensor: shape}


def find(modules: Shapes) -> tuple[list[str], list[Edge]]:
    """([token table, layers, last norm, scores], the arrows): the last two
    only when they are there. Empty when the tensors do not settle it."""
    outside = {m: ws for m, ws in modules.items() if not _NUMBERED.search(m)}
    towers = _image_towers(outside)
    outside = {m: ws for m, ws in outside.items() if not _under(m, towers)}

    tables = {m: ws["weight"] for m, ws in outside.items() if len(ws.get("weight", ())) == 2}
    tall = {m: s for m, s in tables.items() if _TOKENS_IN.search(m) and s[0] > s[1] and (
        s[0] >= _VOCAB or any(o != m and t == s for o, t in tables.items()))}
    if not tall:
        return [], []
    most = max(s[0] for s in tall.values())
    entry = [m for m, s in tall.items() if s[0] == most]
    if len(entry) != 1:  # an encoder and a decoder, each with its own
        return [], []
    vocab, width = tall[entry[0]]

    stack = _layers(modules, width, towers)
    if stack is None or not _is_the_model(modules, entry[0], stack):
        return [], []
    home = stack.rpartition(".")[0]
    norms = [
        m for m, ws in outside.items()
        if ws.get("weight") == [width] and m.rpartition(".")[0] == home
        and _NORM.search(m.rpartition(".")[2]) and "emb" not in m.rpartition(".")[2]
    ]
    heads = [m for m, s in tables.items() if m != entry[0] and s == [vocab, width]]
    path = [entry[0], stack, *(norms if len(norms) == 1 else []), *(heads if len(heads) == 1 else [])]

    links = list(zip(path, path[1:]))
    for t in towers:
        links += _pictures_in(t, modules, stack, width, path)
    return path, _arrows(links)


def _under(m: str, roots) -> bool:
    return any(m == r or m.startswith(r + ".") for r in roots)


def _image_towers(outside: Shapes) -> list[str]:
    """The top-level part, or the part of `model`, that cuts an image into patches."""
    found = []
    for m, ws in outside.items():
        parts = m.split(".")
        i = next((i for i, p in enumerate(parts) if _PATCH.search(p)), 0)
        if i and "weight" in ws:  # a patch table at the very top belongs to no tower
            found.append(".".join(parts[: 2 if parts[0] == "model" and i > 1 else 1]))
    return sorted(set(found) - {"model"})


def _layers(modules: Shapes, width: int, towers: list[str]) -> str | None:
    """The one list of numbered layers that works at `width`: every layer keeps
    something of that size. A second list half as long would be a rival (an
    encoder); a shorter one is an extra (layers that draft tokens ahead)."""
    lists: dict[str, set[str]] = defaultdict(set)
    fits: dict[str, set[str]] = defaultdict(set)
    named: set[str] = set()
    for m, ws in modules.items():
        parts = m.split(".")
        i = next((i for i, p in enumerate(parts) if p.isdigit()), None)
        if i is None:
            continue
        parent = ".".join(parts[:i])
        if i == 0 or _under(parent, towers):
            continue
        lists[parent].add(parts[i])
        if any(width in s for s in ws.values()):
            fits[parent].add(parts[i])
    for m in modules:  # a list holds nothing but its layers
        named.update(p for p in lists if m.startswith(p + ".") and not m[len(p) + 1 :].split(".")[0].isdigit())
    sizes = sorted(((len(n), p) for p, n in lists.items() if len(n) > 1 and n == fits[p]), reverse=True)
    if not sizes or sizes[0][1] in named or (len(sizes) > 1 and 2 * sizes[1][0] > sizes[0][0]):
        return None
    return sizes[0][1]


def _is_the_model(modules: Shapes, entry: str, stack: str) -> bool:
    """The layers hold most of what is not the vocabulary (else this is the text encoder of
    something that makes sound), and the table does not sit in a box with
    layers of its own (Whisper's decoder is not where its encoder starts)."""
    size = {m: sum(math.prod(s) for s in ws.values()) for m, ws in modules.items()}
    table = modules[entry]["weight"]
    rest = sum(n for m, n in size.items() if modules[m].get("weight") != table)
    if 2 * sum(n for m, n in size.items() if _under(m, [stack])) < rest:
        return False
    pair = _siblings(entry, stack)
    return pair is not None and not any(_under(m, [pair[0]]) and _NUMBERED.search(m) for m in modules)


def _pictures_in(tower: str, modules: Shapes, stack: str, width: int, path: list[str]) -> list[tuple[str, str]]:
    """How what the image tower saw reaches the layers: by itself when it ends
    at their width, else through the one part that takes its width to theirs.
    A tower as wide as the layers proves nothing (SigLIP's two stand apart)."""
    own = next((ws["weight"][0] for m, ws in modules.items() if _under(m, [tower]) and _PATCH.search(m) and "weight" in ws), 0)
    if own in (0, 1, width):
        return []
    inside = [s for m, ws in modules.items() if _under(m, [tower]) for s in ws.values()]
    if any(len(s) > 1 and s[0] == width for s in inside):
        return [(tower, stack)]
    parts: dict[str, list[list[int]]] = defaultdict(list)
    for m, ws in modules.items():
        if not _under(m, [tower, *path]) and not _A_LAYER.search(m):
            parts[m.split(".")[0]] += [s for s in ws.values() if len(s) == 2]
    through = [
        p for p, ss in parts.items() if p != stack.split(".")[0]
        and any(s[1] % own == 0 and s[1] % width for s in ss) and any(s[0] == width for s in ss)
    ]
    # last leg first: where both cannot be drawn without a loop, this one matters
    return [(through[0], stack), (tower, through[0])] if len(through) == 1 else []


def _arrows(links: list[tuple[str, str]]) -> list[Edge]:
    """Lifted to the parts of one level. A part that sits beside the box its
    input comes from would close a loop: the first arrow drawn stays."""
    after: dict[str, set[str]] = defaultdict(set)

    def leads(a: str, b: str) -> bool:
        return a == b or any(leads(c, b) for c in after[a])

    out = []
    for a, b in links:
        pair = _siblings(a, b)
        if pair and pair[1] not in after[pair[0]] and not leads(pair[1], pair[0]):
            after[pair[0]].add(pair[1])
            out.append(Edge(src=pair[0], dst=pair[1]))
    return out
