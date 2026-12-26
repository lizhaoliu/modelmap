"""Hooked fake forward on the meta device (design doc §05, stage 3).

Meta tensors carry shape and dtype but no storage, so a full forward pass costs
milliseconds regardless of parameter count — and shape inference still runs,
which is exactly the data Flow mode needs.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
from torch.overrides import TorchFunctionMode

from modelmap.inputs import DEFAULT_SEQ_LEN, build_dummy_inputs  # noqa: F401 (re-exported)
from modelmap.schema import TraceStep


class Recorder:
    """What ran, in which order, on which shapes — and what fed what.

    `links` holds (producer, consumer) pairs of module paths: consumer took in
    a tensor that producer had made, directly or through the additions,
    concatenations and reshapes in between. Recorded on the real forward, so
    two inputs that run side by side are two arrows, not a chain. A tensor
    that is passed in and only asked for its dtype feeds nothing: what counts
    has to show in the consumer's output, or in a part inside it."""

    def __init__(self) -> None:
        self.steps: list[TraceStep] = []
        self.links: dict[tuple[str, str], None] = {}  # an ordered set
        self.truncated = False
        self._given: dict[str, list[list[str]]] = {}  # per running module, who made its inputs
        self._used_inside: dict[str, set[str]] = {}  # per module, makers that reached a part of it

    @contextlib.contextmanager
    def listening(self, module: torch.nn.Module, prefix: str = "") -> Iterator[None]:
        handles = []
        for n, m in module.named_modules():
            name = f"{prefix}.{n}" if prefix and n else prefix or n
            if name:
                handles.append(m.register_forward_pre_hook(self._enter(name), with_kwargs=True))
                handles.append(m.register_forward_hook(self._leave(name), with_kwargs=True))
        try:
            with _Provenance():
                yield
        finally:
            for h in handles:
                h.remove()

    def _enter(self, name: str):
        def hook(module, args, kwargs):
            makers = dict.fromkeys(m for t in _tensors((args, kwargs)) for m in getattr(t, _MADE_BY, ()) if m != name)
            self._given.setdefault(name, []).append(list(makers))
        return hook

    def _leave(self, name: str):
        def hook(module, args, kwargs, output):
            out = list(_tensors(output))
            shows = {m for t in out for m in getattr(t, _MADE_BY, ())} | self._used_inside.pop(name, set())
            for maker in (self._given.get(name) or [[]]).pop():
                if maker in shows or not out:
                    self.links[(maker, name)] = None
                    around = name.rpartition(".")[0]
                    while around:  # every module around this one used it too
                        self._used_inside.setdefault(around, set()).add(maker)
                        around = around.rpartition(".")[0]
            for t in out:
                setattr(t, _MADE_BY, (name,))
            if len(self.steps) >= MAX_STEPS:
                self.truncated = True
                return
            self.steps.append(TraceStep(
                step=len(self.steps),
                node=name,
                inputs=_tensor_shapes((args, kwargs)),
                outputs=_tensor_shapes(output),
            ))
        return hook


_MADE_BY = "_modelmap_made_by"


class _Provenance(TorchFunctionMode):
    """The result of an operation was made by whoever made its inputs."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "")
        written = args and isinstance(args[0], torch.Tensor) and (
            name == "__setitem__" or name.startswith("__i") or (name.endswith("_") and not name.endswith("__"))
        )
        made = [t for t in _tensors(out)] + ([args[0]] if written else [])
        if made:
            makers = tuple(dict.fromkeys(m for t in _tensors((args, kwargs)) for m in getattr(t, _MADE_BY, ())))
            if makers:
                for t in made:
                    setattr(t, _MADE_BY, makers)
        return out


def _tensors(obj: Any, depth: int = 0) -> Iterator[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        yield obj
    elif depth < 4 and isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _tensors(x, depth + 1)
    elif depth < 4 and isinstance(obj, dict):  # transformers' ModelOutput is one
        for x in obj.values():
            yield from _tensors(x, depth + 1)
    elif depth < 4 and hasattr(obj, "__dataclass_fields__"):
        for k in obj.__dataclass_fields__:
            yield from _tensors(getattr(obj, k, None), depth + 1)


MAX_SHAPES_PER_SIDE = 4
MAX_STEPS = 20_000


@dataclass
class Traced:
    steps: list[TraceStep]
    fidelity: str  # "full" when the forward completed; "structural" when an op without a shape-only version stopped it
    notes: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    # the parts under the root are listed in the order they run, and `links`
    # hold everything that passes between them, traced or not (a pipeline)
    wired: bool = False


def run_trace(model, config, seq_len: int = DEFAULT_SEQ_LEN) -> Traced:
    """Run the model on tensors that have shapes and no values, whichever
    library it comes from. Steps up to a fault are kept (fallback ladder, rung 2)."""
    if type(model).__module__.startswith("diffusers."):
        from modelmap import diffusion

        notes, builder = [], "picture"
        ways = [run for _, run in diffusion.ways_to_run(model, config.to_dict(), seq_len)]
    else:
        inputs, notes, builder = build_dummy_inputs(model, config, seq_len)
        ways = [lambda: model(**inputs)]
        if {p.dtype for p in model.parameters()} == {torch.float32}:
            ways.append(lambda: _in_half(model, inputs))
    best, fault = Recorder(), None
    for run in ways:
        rec = Recorder()
        try:
            with torch.no_grad(), rec.listening(model):
                run()
            best, fault = rec, None
            break
        except Exception as e:  # data-dependent shapes, .item(), … — expected for e.g. MoE routing
            if fault is None or len(rec.steps) > len(best.steps):
                best, fault = rec, e
    if fault is not None:
        notes.append(f"traced forward faulted after {len(best.steps)} steps: {type(fault).__name__}: {str(fault)[:300]}")
    elif best.truncated:
        notes.append(
            f"trace truncated at {MAX_STEPS} steps (very high module count); "
            "flow replay covers the recorded prefix"
        )
    steps, links = best.steps, list(best.links)

    # multimodal models: the text-only forward never runs the encoder towers,
    # so trace them separately and put their steps first (towers.py)
    if builder == "multimodal-text-path":
        from modelmap.towers import trace_towers

        towers, ends = trace_towers(model, config)
        notes = [n for n in notes if not n.startswith("text path traced")] + towers.notes
        if towers.steps:
            # what an encoder saw joins the text on its way into the first layer
            into = next((s.node for s in steps if _FIRST_LAYER.search(s.node)), None)
            links = towers.links + links + [(end, into) for end in ends if into]
            steps = towers.steps + steps
            for i, s in enumerate(steps):
                s.step = i
    return Traced(steps, "full" if fault is None else "structural", notes, links)


def _in_half(model, inputs) -> None:
    """The same forward in bf16, put back afterwards: transformers multiplies
    all experts at once with an op that takes nothing else, and some configs
    (NemotronH) declare float32. The shapes are the same either way."""
    model.to(torch.bfloat16)
    try:
        model(**{k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v for k, v in inputs.items()})
    finally:
        model.to(torch.float32)


_FIRST_LAYER = re.compile(r"(^|\.)(layers|h|blocks?)\.0(\.|$)")


def _tensor_shapes(obj: Any) -> list[list[int]]:
    out: list[list[int]] = []
    _collect(obj, out)
    return out


def _collect(obj: Any, out: list[list[int]]) -> None:
    if len(out) >= MAX_SHAPES_PER_SIDE:
        return
    if isinstance(obj, torch.Tensor):
        out.append(list(obj.shape))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            _collect(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _collect(x, out)
    elif hasattr(obj, "to_tuple"):  # transformers ModelOutput
        _collect(obj.to_tuple(), out)
