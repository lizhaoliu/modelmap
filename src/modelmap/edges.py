"""Arrows between the parts of one level: who feeds whom (design doc §34).

The traced forward says which part's output went into which (trace.Recorder),
at any depth. Lifted to siblings that is the map's arrow. Execution order is
the stand-in where the forward never got to; it makes chains out of things
that run side by side (query → key → value), so it is used only there."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from modelmap.schema import Edge, Node, Repeat, TraceStep

_AUX = re.compile(r"(rotary|rope|pos_emb|position_embed|positional)", re.I)
_IN_A_LAYER = re.compile(r"(^|\.)\d+(\.|$)")


def is_aux(n: Node) -> bool:
    """A parameter-free side computation (rotary / positional phases) whose
    output feeds other modules but which the residual stream never passes
    through — drawn as a dashed input to its consumer, not a chain link."""
    leaf = n.id.rsplit(".", 1)[-1]
    return n.params == 0 and n.kind in ("module", "container", "embedding") and bool(_AUX.search(n.cls + " " + leaf))


def build(
    nodes: list[Node], repeats: list[Repeat], steps: list[TraceStep],
    links: Iterable[tuple[str, str]] = (), complete: bool = True, wired: bool = False,
) -> list[Edge]:
    first: dict[str, int] = {}  # first execution step of every module, propagated to its ancestors
    for st in steps:
        parts = st.node.split(".")
        for i in range(1, len(parts) + 1):
            first.setdefault(".".join(parts[:i]), st.step)

    kids: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        if n.parent is not None:
            kids[n.parent].append(n)
    fed: dict[str, dict[tuple[str, str], None]] = defaultdict(dict)
    on_map = _on_the_map(repeats)
    for a, b in links:
        pair = _siblings(on_map(a), on_map(b))
        if pair:
            fed[pair[0].rpartition(".")[0]][pair] = None

    stacks = {r.parent for r in repeats}
    edges: list[Edge] = []
    inf = float("inf")
    for parent, ks in kids.items():
        ks.sort(key=lambda n: (first.get(n.id, inf), n.order))
        main = [n for n in ks if not is_aux(n)]
        if wired and parent == "":
            edges.extend(_measured(sorted(ks, key=lambda n: n.order), fed[parent], False))
        elif parent in stacks:
            # the layers of a stack run in the order of their numbers, whatever
            # the few designs on the map pass to each other; experts do not
            if "expert" not in parent.rsplit(".", 1)[-1]:
                edges.extend(Edge(src=a.id, dst=b.id) for a, b in zip(main, main[1:]))
        elif fed[parent] or complete:
            edges.extend(_measured(ks, fed[parent], bool(_IN_A_LAYER.search(parent))))
            if not complete:  # what the forward never reached, in the order it is declared
                late = [n for n in main if n.id not in first]
                edges.extend(Edge(src=a.id, dst=b.id) for a, b in zip([n for n in main if n.id in first][-1:] + late, late))
        else:
            edges.extend(Edge(src=a.id, dst=b.id) for a, b in zip(main, main[1:]))
            for x in (n for n in ks if is_aux(n)):
                fx = first.get(x.id, inf)
                user = next((m for m in main if first.get(m.id, inf) > fx), None) or (main or [None])[-1 if fx == inf else 0]
                if user is not None:
                    edges.append(Edge(src=x.id, dst=user.id, kind="aux"))
    return edges


def _measured(ks: list[Node], pairs: Iterable[tuple[str, str]], in_layer: bool) -> list[Edge]:
    """`ks` in execution order. A part used twice (an activation, a dropout)
    would make a loop: only arrows that go forward are drawn."""
    at = {n.id: i for i, n in enumerate(ks)}
    side = {n.id for n in ks if is_aux(n)}
    go = [(a, b) for a, b in pairs if a in at and b in at and at[a] < at[b] and b not in side]
    after: dict[str, set[str]] = defaultdict(set)
    for a, b in go:
        if a not in side:
            after[a].add(b)
    reach: dict[str, set[str]] = {}
    for n in reversed(ks):
        reach[n.id] = set().union(*(after[n.id], *(reach.get(b, set()) for b in after[n.id])))
    out = []
    for a, b in sorted(go, key=lambda p: (at[p[0]], at[p[1]])):
        if a in side:
            out.append(Edge(src=a, dst=b, kind="aux"))
        elif any(b in reach[c] for c in after[a] if c != b):
            # there is a longer way round: a skip. Between large parts (a U-Net's
            # two halves) it is worth a dashed line; inside a layer it is the
            # residual stream, which every layer has
            if not in_layer:
                out.append(Edge(src=a, dst=b, kind="aux"))
        else:
            out.append(Edge(src=a, dst=b))
    return out


def _siblings(a: str, b: str) -> tuple[str, str] | None:
    """The two parts of one level that hold a and b."""
    x, y = a.split("."), b.split(".")
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]:
        i += 1
    if i in (len(x), len(y)):  # one holds the other: its own input or output
        return None
    return ".".join(x[: i + 1]), ".".join(y[: i + 1])


def _on_the_map(repeats: list[Repeat]):
    """layers.17.mlp → layers.0.mlp: the member that stands for its design."""
    stands_for = {f"{r.parent}.{m}": r.representative for r in repeats for m in r.members}

    def path(p: str) -> str:
        parts = p.split(".")
        i = 1
        while i <= len(parts):
            here = ".".join(parts[:i])
            rep = stands_for.get(here, here)
            if rep != here:
                parts[:i] = rep.split(".")
            i += 1
        return ".".join(parts)
    return path
