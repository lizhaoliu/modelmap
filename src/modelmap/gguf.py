"""GGUF checkpoints without downloading them (design doc §18).

A GGUF file starts with a self-describing header: key/value metadata (the
architecture hyper-parameters llama.cpp needs, which map onto a transformers
config) followed by every tensor's name, shape, quant type and offset. The
header is a few MB at most (the tokenizer vocabulary is the bulk), so HTTP
range reads give us everything modelmap needs — the module tree, and the
*real* bytes per weight of a Q4_K_M / Q8_0 / IQ2_XXS variant — while the
multi-GB tensor data stays on the Hub.

Pipeline for `owner/name[:variant]` whose repo holds *.gguf files:
  1. list files → group by quant label → pick the variant (default Q4_K_M)
  2. read the header of every shard of that variant (range requests)
  3. metadata → transformers config (transformers' own GGUF key mapping)
     → meta instantiate + traced forward, like a safetensors repo
  4. per-tensor quant types → per-module dtypes via the standard llama.cpp
     tensor names (blk.N.attn_q → model.layers.N.self_attn.q_proj)
  5. fallback: no config mapping → weights view straight from the tensor list
"""

from __future__ import annotations

import logging
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

log = logging.getLogger(__name__)

MAGIC = b"GGUF"
INITIAL_FETCH = 2 * 1024 * 1024
MAX_HEADER = 256 * 1024 * 1024
MAX_SHARDS = 32

# ggml_type enum → name (llama.cpp ggml.h); names are lower-cased as dtypes
GGML_TYPES: dict[int, str] = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1",
    10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k", 15: "q8_k",
    16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s",
    22: "iq2_s", 23: "iq4_xs", 24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64",
    29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4",
}

# general.file_type → llama.cpp's overall quant label
FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4",
}


class GGUFError(ValueError):
    pass


class _NeedMore(Exception):
    pass


@dataclass
class GGUFTensor:
    name: str
    shape: list[int]  # torch order (outermost first)
    dtype: str  # ggml type name, lower-case
    numel: int


@dataclass
class GGUFHeader:
    version: int
    kv: dict[str, Any]
    tensors: list[GGUFTensor]
    header_bytes: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def architecture(self) -> str | None:
        a = self.kv.get("general.architecture")
        return a if isinstance(a, str) else None

    @property
    def file_type(self) -> str | None:
        ft = self.kv.get("general.file_type")
        return FILE_TYPES.get(ft) if isinstance(ft, int) else None


# ------------------------------------------------------------ byte sources

Fetch = Callable[[int, int], bytes]  # (offset, length) → bytes (may be short at EOF)


def hub_fetcher(model_id: str, filename: str, revision: str, token: str | None) -> Fetch:
    import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(model_id, filename, revision=revision)
    base = build_hf_headers(token=token)
    client = httpx.Client(follow_redirects=True, timeout=60)

    def fetch(offset: int, length: int) -> bytes:
        h = {**base, "Range": f"bytes={offset}-{offset + length - 1}"}
        with client.stream("GET", url, headers=h) as r:
            if r.status_code == 416:
                return b""
            if r.status_code not in (200, 206):
                # never raise httpx's own error here: it drags the live
                # Request/Response (open SSL stream) along, and exceptions
                # cross the worker's process boundary by pickling — an
                # unpicklable one kills the worker mid-sendback
                raise _status_error(r.status_code, filename, url, r.headers)
            return _read_window(r, offset, length)

    fetch.close = client.close  # type: ignore[attr-defined]
    return fetch


def _status_error(status: int, filename: str, url: str, headers=None) -> Exception:
    """A plain, picklable error whose wording routes it to the right friendly
    answer upstream: 401/403 → the gated message, 429 → the rate-limit 503
    (carrying the Hub's Retry-After, so a short wait is absorbed in place and
    a long one is quoted to the visitor instead of guessed at)."""
    if status in (401, 403):
        return GGUFError(f"{status} on '{filename}' — a gated repo needs its license accepted and a token ({url})")
    if status == 429:
        from modelmap.hubio import HubRateLimited, retry_after_seconds

        wait = retry_after_seconds(headers or {})
        return HubRateLimited(
            f"429 Too Many Requests from the Hub fetching '{filename}'"
            + (f"; retry after {wait} seconds" if wait is not None else "")
        )
    return GGUFError(f"HTTP {status} from the Hub fetching '{filename}' ({url})")


def _read_window(r, offset: int, length: int) -> bytes:
    """The requested byte window from a streamed response — never more.

    A server that ignores the Range header answers 200 with the WHOLE file;
    `r.content` on a 16 GB checkpoint would buffer all of it and kill the
    worker (seen in production when a repo turned gated mid-CDN-propagation).
    On 200 the body starts at byte 0, so skip to `offset` first; stop reading
    the moment the window is full."""
    skip = offset if r.status_code == 200 else 0
    out = bytearray()
    for chunk in r.iter_bytes():
        if skip:
            if len(chunk) <= skip:
                skip -= len(chunk)
                continue
            chunk = chunk[skip:]
            skip = 0
        out += chunk[: length - len(out)]
        if len(out) >= length:
            break
    return bytes(out)


def local_fetcher(path: str) -> Fetch:
    def fetch(offset: int, length: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read(length)

    return fetch


# ----------------------------------------------------------------- parser

_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_T_STRING, _T_ARRAY = 8, 9


class _Reader:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise _NeedMore
        b = self.buf[self.pos : self.pos + n]
        self.pos += n
        return b

    def scalar(self, t: int):
        fmt, size = _SCALAR[t]
        return struct.unpack(fmt, self.take(size))[0]

    def string(self) -> str:
        n = struct.unpack("<Q", self.take(8))[0]
        if n > 64 * 1024 * 1024:
            raise GGUFError("implausible string length in GGUF header")
        return self.take(n).decode("utf-8", errors="replace")

    def value(self, t: int, *, keep: bool = True):
        if t == _T_STRING:
            return self.string()
        if t == _T_ARRAY:
            et = struct.unpack("<I", self.take(4))[0]
            n = struct.unpack("<Q", self.take(8))[0]
            if n > 50_000_000:
                raise GGUFError("implausible array length in GGUF header")
            if not keep and et in _SCALAR:  # skip in one hop
                self.take(_SCALAR[et][1] * n)
                return n
            out = []
            for _ in range(n):
                v = self.value(et, keep=keep)
                if keep:
                    out.append(v)
            return out if keep else n
        if t in _SCALAR:
            return self.scalar(t)
        raise GGUFError(f"unknown GGUF value type {t}")


# big, uninteresting arrays (the vocabulary) are parsed but not retained
_SKIP_KEYS = re.compile(r"^tokenizer\.ggml\.(tokens|scores|token_type|merges)$")


def _parse(buf: bytes) -> GGUFHeader:
    r = _Reader(buf)
    if r.take(4) != MAGIC:
        raise GGUFError("not a GGUF file (bad magic)")
    version = struct.unpack("<I", r.take(4))[0]
    if version < 2:
        raise GGUFError(f"GGUF v{version} is not supported")
    n_tensors = struct.unpack("<Q", r.take(8))[0]
    n_kv = struct.unpack("<Q", r.take(8))[0]
    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key = r.string()
        t = struct.unpack("<I", r.take(4))[0]
        keep = not _SKIP_KEYS.match(key)
        v = r.value(t, keep=keep)
        if keep:
            kv[key] = v
        elif key == "tokenizer.ggml.tokens":
            kv["_tokens_count"] = v  # the array length: the vocabulary size
    tensors: list[GGUFTensor] = []
    offsets: list[int] = []
    for _ in range(n_tensors):
        name = r.string()
        nd = struct.unpack("<I", r.take(4))[0]
        if nd > 8:
            raise GGUFError("implausible tensor rank in GGUF header")
        dims = [struct.unpack("<Q", r.take(8))[0] for _ in range(nd)]
        t = struct.unpack("<I", r.take(4))[0]
        offsets.append(struct.unpack("<Q", r.take(8))[0])
        shape = list(reversed(dims))  # ggml ne[0] is innermost
        numel = 1
        for d in dims:
            numel *= d
        tensors.append(GGUFTensor(name=name, shape=shape, dtype=GGML_TYPES.get(t, f"type{t}"), numel=numel))
    _unpad_shapes(tensors)
    notes = _measure_unknown_types(tensors, offsets)
    return GGUFHeader(version=version, kv=kv, tensors=tensors, header_bytes=r.pos, notes=notes)


def _unpad_shapes(tensors: list[GGUFTensor]) -> None:
    """Some writers store every tensor with ggml's full four dimensions, so a
    202048 × 6656 table reads [1, 1, 202048, 6656] — a vocabulary of one. When
    the whole file does that (norms included, which have one dimension), the
    leading ones are padding."""
    if not tensors or any(len(t.shape) != 4 for t in tensors) or not any(t.shape[:3] == [1, 1, 1] for t in tensors):
        return
    for t in tensors:
        while len(t.shape) > 1 and t.shape[0] == 1:
            t.shape.pop(0)


def _measure_unknown_types(tensors: list[GGUFTensor], offsets: list[int]) -> list[str]:
    """A quant type this table does not list (a fork's own format) has no
    bits-per-weight to look up — and pricing it at the fallback 16 bits made a
    7 GB ternary file read "≈50 GB". The header says where every tensor's
    data starts, so the width is measured instead: the gap to the next
    tensor's offset (padding of < 32 bytes included) over the element count.
    Such tensors are relabeled "<x>bpw", which both analytics twins price."""
    unknown = {t.dtype for t in tensors if t.dtype.startswith("type")}
    if not unknown:
        return []
    order = sorted(range(len(tensors)), key=lambda i: offsets[i])
    size: dict[int, int] = {a: offsets[b] - offsets[a] for a, b in zip(order, order[1:])}  # the last one is open-ended
    notes: list[str] = []
    for label in sorted(unknown):
        idx = [i for i, t in enumerate(tensors) if t.dtype == label and i in size and t.numel]
        elements = sum(tensors[i].numel for i in idx)
        if not elements:
            continue
        bpw = 8 * sum(size[i] for i in idx) / elements
        if not 0.5 <= bpw <= 64:  # offsets that make no sense: leave the label alone
            continue
        measured = f"{bpw:.2f}bpw"
        for t in tensors:
            if t.dtype == label:
                t.dtype = measured
        notes.append(
            f"GGML tensor type {label[4:]} is not a standard llama.cpp quant type; measured from the file's "
            f"tensor offsets at {bpw:.2f} bits per weight"
        )
    return notes


def read_header(fetch: Fetch) -> GGUFHeader:
    """Parse a GGUF header through `fetch`, growing the window until the
    tensor table is complete."""
    size = INITIAL_FETCH
    buf = b""
    try:
        while True:
            chunk = fetch(len(buf), size - len(buf))
            buf += chunk
            try:
                return _parse(buf)
            except _NeedMore:
                if not chunk or len(buf) >= MAX_HEADER:
                    raise GGUFError("GGUF header is truncated or larger than the read limit")
                size = min(size * 2, MAX_HEADER)
    finally:
        close = getattr(fetch, "close", None)
        if close:
            close()


# --------------------------------------------------------------- variants

_SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
_QUANT = re.compile(
    r"(?i)(?:^|[-._ ])((?:UD-)?(?:IQ|Q|TQ)\d(?:_[A-Z0-9]{1,3})*|BF16|F16|F32|FP16|FP32|MXFP4)(?=[-._ ]|$)"
)


def _stem(filename: str) -> str:
    base = filename.rsplit("/", 1)[-1]
    base = base[: -len(".gguf")] if base.lower().endswith(".gguf") else base
    return _SHARD.sub("", base)


# llama.cpp ships a vision-language model as two GGUFs: the language model and
# a separate multimodal projector ("mmproj-*.gguf": the vision tower + its
# projector, a few hundred MB). The projector is not a quantization of the
# model — its own quant token ("mmproj-Q8_0") must never win the default pick.
_COMPANION = re.compile(r"(?i)(?:^|[-._/ ])mmproj(?:[-._ ]|$)")


def companions_of(files: list[str]) -> list[str]:
    """The repo's multimodal-projector GGUFs (see `_COMPANION`)."""
    return sorted(f for f in files if f.lower().endswith(".gguf") and _COMPANION.search(f.rsplit("/", 1)[-1]))


# Other files that travel with a quantized model and are not it: draft models
# for speculative decoding ("mtp-*", "dflash-*", "drafts/*"), LoRA adapters,
# importance matrices. They stay on offer — a draft is worth a look — but under
# a label that says what they are, after the model's own quants, and are never
# the default pick. "model-Q4_K_M-mtp.gguf" is the whole model with its MTP
# head left in: only the prefix marks a draft.
_SIDECAR = re.compile(r"(?i)^(mtp|imatrix)(?=[-._ ]|$)|(?:^|[-._ ])(dflash\d*|draft|imatrix|lora)(?=[-._ ]|$)")
_SIDECAR_DIR = re.compile(r"(?i)(?:^|/)(dflash\d*|draft|imatrix|lora)s?/")


def sidecar_kind(filename: str) -> str | None:
    """"mtp", "dflash", "lora"… for a file that accompanies a model; None for
    a file that is one."""
    m = _SIDECAR.search(_stem(filename)) or _SIDECAR_DIR.search(filename)
    return next(g for g in m.groups() if g).lower() if m else None


def _with_sidecars(models: list[str], sidecars: list[str]) -> dict[str, list[str]]:
    """The model's variants, then each kind of sidecar's, labels kept apart."""
    out = variants_of(models)
    kinds: dict[str, list[str]] = {}
    for f in sidecars:
        kinds.setdefault(sidecar_kind(f) or "", []).append(f)
    for kind, files in kinds.items():
        for label, shards in variants_of(files).items():
            out[label if kind in label.lower() else f"{kind}-{label}"] = shards
    return out


def variants_of(files: list[str]) -> dict[str, list[str]]:
    """Group a repo's *.gguf files into variants keyed by quant label
    ("Q4_K_M"); shards of one variant group together. Files whose name has
    no recognizable quant token are keyed by their distinguishing stem.
    Projector files are left out unless they are all the repo holds.

    Shards share a folder: the same file name in two folders is two variants
    (a repo that keeps an earlier upload under "old/"), never three shards of
    one. The copy at the root keeps the plain label and comes first; the
    others carry their folder in the label."""
    ggufs = sorted(f for f in files if f.lower().endswith(".gguf"))
    if not ggufs:
        return {}

    sidecars = [f for f in ggufs if sidecar_kind(f)]
    models = [f for f in ggufs if f not in sidecars]
    if sidecars and len(companions_of(models)) < len(models):
        return _with_sidecars(models, sidecars)

    companions = set(companions_of(ggufs))
    if len(companions) < len(ggufs):
        ggufs = [f for f in ggufs if f not in companions]
    groups: dict[tuple[str, str], list[str]] = {}
    for f in ggufs:
        groups.setdefault((f.rpartition("/")[0], _stem(f)), []).append(f)
    stems = list(dict.fromkeys(s for _, s in groups))
    labels: dict[str, str] = {}
    for s in stems:
        m = _QUANT.search(s)
        labels[s] = m.group(1).upper() if m else ""
    # quant tokens must be unique among stems; otherwise fall back to the stem
    counts: dict[str, int] = {}
    for l in labels.values():
        counts[l] = counts.get(l, 0) + 1
    prefix = os.path.commonprefix(stems) if len(stems) > 1 else ""
    folders: dict[str, int] = {}
    for _, s in groups:
        folders[s] = folders.get(s, 0) + 1
    out: dict[str, list[str]] = {}
    # shallowest first: the root's files are the repo's main offer
    for d, s in sorted(groups, key=lambda g: (g[0].count("/") + 1 if g[0] else 0, ggufs.index(groups[g][0]))):
        l = labels[s]
        if not l or counts[l] > 1:
            l = s[len(prefix):].strip("-._ ") or s
        if d and folders[s] > 1:
            # a label is typed after "owner/name:", so it stays within that grammar
            l = (re.sub(r"[^\w.\-]+", "-", d).strip("-._") + "-" + l)[-64:].lstrip("-._")
        # still colliding: disambiguate
        key = l
        i = 2
        while key in out:
            key = f"{l}#{i}"
            i += 1
        out[key] = sorted(groups[(d, s)], key=_shard_no)
    return out


def _shard_no(f: str) -> int:
    m = _SHARD.search(_stem_keep_shard(f))
    return int(m.group(1)) if m else 0


def _stem_keep_shard(f: str) -> str:
    base = f.rsplit("/", 1)[-1]
    return base[: -len(".gguf")] if base.lower().endswith(".gguf") else base


_PREFERRED = ["Q4_K_M", "Q4_K_S", "UD-Q4_K_XL", "Q5_K_M", "IQ4_XS", "Q4_0", "Q6_K", "Q8_0", "Q5_0", "BF16", "F16"]


def choose_variant(variants: dict[str, list[str]], requested: str | None) -> str:
    if requested:
        for k in variants:
            if k.lower() == requested.lower():
                return k
        for k in variants:  # substring match on the label or a file name
            if requested.lower() in k.lower() or any(requested.lower() in f.lower() for f in variants[k]):
                return k
        # the reverse: a pasted file name ("model-Q8_0") *contains* a label —
        # the longest match is the most specific ("BF16" beats "F16")
        cands = [k for k in variants if len(k) >= 2 and k.lower() in requested.lower()]
        if cands:
            return max(cands, key=len)
        raise GGUFError(f"no GGUF variant matches '{requested}'; available: {', '.join(variants)}")
    for p in _PREFERRED:
        if p in variants:
            return p
    return next(iter(variants))


# ----------------------------------------------------------- split models

MAX_PROBES = 4  # headers read beyond the picked variant's own, to place files whose names don't


def split_place(h: GGUFHeader) -> tuple[int, int] | None:
    """(index, count) from llama.cpp's split metadata — where this file sits
    among the pieces of one model; None for a file that is whole."""
    no, count = h.kv.get("split.no"), h.kv.get("split.count")
    if isinstance(no, int) and isinstance(count, int) and count > 1 and 0 <= no < count:
        return no, count
    return None


def is_tail(h: GGUFHeader) -> bool:
    """A later piece of a split model: it places itself after the first shard
    and, like every shard but the first, names no architecture of its own."""
    place = split_place(h)
    return h.architecture is None and place is not None and place[0] > 0


def resolve_variant(
    variants: dict[str, list[str]], requested: str | None, read: Callable[[str], GGUFHeader], notes: list[str]
) -> tuple[str, list[str], list[GGUFHeader], dict[str, list[str]]]:
    """Choose the variant to map and gather its shards: (label, files, their
    headers, the variants worth offering).

    File names are the first guess — a quant token, a "-00001-of-00003"
    suffix — and the headers have the last word. llama.cpp writes each
    shard's place into it (split.no / split.count), and a repo can ship a
    shard under a name that says nothing of it: a model's largest table as
    its own download, in a precision of the reader's choosing. Such a file
    is not a variant of the model, so it is never the default pick and is not
    offered as one; it is the rest of whichever first shard counts more
    pieces than its name gathered. `read` fetches one file's header; an
    ordinary repo costs no read beyond the picked variant's own."""
    heads: dict[str, GGUFHeader] = {}

    def head(f: str) -> GGUFHeader:
        if f not in heads:
            heads[f] = read(f)
        return heads[f]

    label = choose_variant(variants, requested)
    tails: dict[str, list[str]] = {}
    probes = 0
    if not requested:
        rest, pick = dict(variants), label
        while len(rest) > 1 and probes < MAX_PROBES and is_tail(head(rest[pick][0])):
            tails[pick] = rest.pop(pick)
            probes += 1
            pick = choose_variant(rest, None)
        if is_tail(head(rest[pick][0])):
            tails = {}  # nothing here but tails: the first pick stands, as the file it is
        else:
            label = pick

    files = list(variants[label])
    if len(files) > MAX_SHARDS:
        notes.append(f"variant {label} has {len(files)} shards; reading the first {MAX_SHARDS}")
        files = files[:MAX_SHARDS]
    headers = [head(f) for f in files]
    place = split_place(headers[0])
    placed: list[str] = []
    if place and place[0] == 0 and place[1] > len(files) and len(files) < MAX_SHARDS:
        count = place[1]
        # a lone file whose name claims no place in a sequence may still hold one
        for k, fs in variants.items():
            if k == label or k in tails or len(fs) != 1 or _SHARD.search(_stem_keep_shard(fs[0])):
                continue
            if probes >= MAX_PROBES:
                break
            probes += 1
            if is_tail(head(fs[0])):
                tails[k] = fs
        have = {(split_place(h) or (i, count))[0] for i, h in enumerate(headers)}
        tensors = headers[0].kv.get("split.tensors.count")
        for no in range(1, count):
            if no in have:
                continue
            fits = {
                k: fs for k, fs in tails.items()
                if split_place(heads[fs[0]]) == (no, count)
                and heads[fs[0]].kv.get("split.tensors.count") in (tensors, None)
            }
            if not fits:
                continue
            k = choose_variant(fits, None)
            files.append(fits[k][0])
            headers.append(heads[fits[k][0]])
            have.add(no)
            others = [o for o in fits if o != k]
            placed.append(
                f"shard {no + 1} of {count} is {fits[k][0]}, placed by its header (split.no) rather than its name"
                + (f"; the repo also offers that shard as {', '.join(others)}" if others else "")
            )
        if len(have) < count:
            placed.append(f"the header counts {count} shards and the repo holds {len(have)} of them — the map covers those")
    if placed:
        notes.append(f"{label}: {len(files)} shard{'s' if len(files) > 1 else ''} — " + "; ".join(placed))
    elif len(files) > 1:
        notes.append(f"{label}: {len(files)} shards")
    elif is_tail(headers[0]):
        notes.append(
            f"{label} is shard {place[0] + 1} of {place[1]} of a split model (its header says so) — "
            "a piece of a model, shown as the tensors it holds"
        )
    return label, files, headers, {k: v for k, v in variants.items() if k not in tails}


# ------------------------------------------------------- config mapping

# gguf arch name → transformers model_type (transformers' reverse of its own hack)
_ARCH_TO_MODEL_TYPE = {
    "qwen2moe": "qwen2_moe", "qwen3moe": "qwen3_moe", "gemma3": "gemma3_text",
    "gemma4": "gemma4_text", "command-r": "cohere", "minimax-m2": "minimax_m2",
    "gpt-oss": "gpt_oss", "deepseek2": "deepseek_v3",
}


def config_from_header(h: GGUFHeader, rest: Sequence[GGUFHeader] = ()) -> tuple[Any, list[str]]:
    """Build a transformers config from GGUF metadata; raises GGUFError when
    the architecture has no known mapping. `h` is the first shard — the one
    that carries the metadata; `rest` are the later shards, whose tensor
    tables can hold the two tensors the config is also read from."""
    from transformers import AutoConfig
    from transformers.integrations.ggml import GGUF_CONFIG_DEFAULTS_MAPPING, GGUF_CONFIG_MAPPING

    notes: list[str] = []
    arch = h.architecture
    if not arch:
        raise GGUFError("GGUF header has no general.architecture")
    model_type = _ARCH_TO_MODEL_TYPE.get(arch, arch)
    mapping = GGUF_CONFIG_MAPPING.get(model_type) or GGUF_CONFIG_MAPPING.get(arch)
    if mapping is None:
        raise GGUFError(f"no config mapping for GGUF architecture '{arch}'")
    kwargs: dict[str, Any] = dict(GGUF_CONFIG_DEFAULTS_MAPPING.get(model_type, {}))
    for suffix, cfg_key in mapping.items():
        if cfg_key is None:
            continue
        v = h.kv.get(f"{arch}.{suffix}")
        if v is not None:
            kwargs[cfg_key] = v
    # vocab: explicit key, else the embedding tensor's outer dim
    if "vocab_size" not in kwargs:
        emb = next((t for hh in (h, *rest) for t in hh.tensors if t.name == "token_embd.weight"), None)
        if emb:
            kwargs["vocab_size"] = emb.shape[0]
        elif isinstance(h.kv.get("_tokens_count"), int):
            kwargs["vocab_size"] = h.kv["_tokens_count"]
    # head_dim when only the rope dimension / key length is known
    if "head_dim" not in kwargs:
        kl = h.kv.get(f"{arch}.attention.key_length")
        if isinstance(kl, int):
            kwargs["head_dim"] = kl
    # tied embeddings: no separate output tensor, in any shard
    kwargs["tie_word_embeddings"] = not any(t.name == "output.weight" for hh in (h, *rest) for t in hh.tensors)
    # instantiate under bf16: shapes don't care, and some MoE kernels assert
    # bf16 inputs even on meta tensors (the real quant types come from the
    # tensor table afterwards)
    kwargs["dtype"] = "bfloat16"
    try:
        config = AutoConfig.for_model(model_type, **kwargs)
    except Exception as e:  # unknown model_type in this transformers version
        raise GGUFError(f"transformers cannot build a '{model_type}' config: {e}") from e
    # a GGUF is a generative checkpoint: name the causal-LM class so the
    # module tree carries the lm_head (tied or not), like a Hub repo would
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        lm = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type)
        if lm:
            config.architectures = [lm]
    except ImportError:
        pass
    name = h.kv.get("general.name") or h.kv.get("general.basename")
    notes.append(
        f"GGUF {arch}{f' ({name})' if name else ''}: config rebuilt from the file header"
        + (f"; file type {h.file_type}" if h.file_type else "")
    )
    return config, notes


# ------------------------------------------------------- tensor mapping

# llama.cpp standard tensor names → HF module paths (suffixes under model.layers.N)
_BLK = {
    "attn_norm": "input_layernorm", "attn_norm_2": "input_layernorm_2",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_qkv": "self_attn.qkv_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "attn_q_a": "self_attn.q_a_proj", "attn_q_b": "self_attn.q_b_proj", "attn_q_a_norm": "self_attn.q_a_layernorm",
    "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa", "attn_kv_b": "self_attn.kv_b_proj",
    "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "ffn_norm": "post_attention_layernorm", "post_attention_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm", "ffn_pre_norm": "pre_feedforward_layernorm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "ffn_gate_inp": "mlp.gate", "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
    "ffn_gate_exps": "mlp.experts", "ffn_up_exps": "mlp.experts", "ffn_down_exps": "mlp.experts",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj", "exp_probs_b": "mlp.gate",
}
_TOP = {
    "token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head",
    "rope_freqs": "model.rotary_emb", "position_embd": "model.embed_positions",
}


def hf_module_for(name: str) -> str | None:
    """GGUF tensor name → HF module path (without the .weight/.bias leaf)."""
    base = name.rsplit(".", 1)[0] if name.endswith((".weight", ".bias")) else name
    m = re.match(r"^blk\.(\d+)\.(.+)$", base)
    if m:
        suffix = _BLK.get(m.group(2))
        return f"model.layers.{m.group(1)}.{suffix}" if suffix else None
    return _TOP.get(base)


_BLOCK_OF_TENSOR = re.compile(r"^blk\.(\d+)\.")
_BLOCK_OF_NODE = re.compile(r"(?:^|\.)(?:layers|h|blocks|block)\.(\d+)(?:\.|$)")


def verify_against(
    headers: list[GGUFHeader], *, layers: int | None, hidden: int | None, heads: int | None, params: int,
    output_layer: bool = True,
) -> tuple[str | None, str]:
    """Does this file hold the architecture someone else's config describes?

    The config comes from a model card's claim ("quantized from X"), so it is
    checked against what the file itself says: block count, width, heads, and
    the parameter total — which has to agree to within 1% once any blocks the
    file carries beyond the config's depth (llama.cpp stores a multi-token-
    prediction head as extra blocks) are set aside. Returns (problem,
    evidence); problem is None when everything that could be checked agrees."""
    h = headers[0]
    arch = h.architecture or ""
    kv = lambda k: h.kv.get(f"{arch}.{k}")  # noqa: E731
    width, file_heads, blocks = kv("embedding_length"), kv("attention.head_count"), kv("block_count")
    if isinstance(width, int) and hidden and width != hidden:
        return f"width {hidden} vs the file's {width}", ""
    if isinstance(file_heads, int) and heads and file_heads != heads:
        return f"{heads} attention heads vs the file's {file_heads}", ""
    if isinstance(blocks, int) and layers and blocks < layers:
        return f"{layers} blocks vs the file's {blocks}", ""
    # named, because the total can hide it: on a big model it is under 1%
    if not output_layer and any(t.name == "output.weight" for hh in headers for t in hh.tensors):
        return "no output layer, which the file has", ""
    total = extra = extra_blocks = 0
    seen: set[int] = set()
    for hh in headers:
        for t in hh.tensors:
            total += t.numel
            m = _BLOCK_OF_TENSOR.match(t.name)
            if m and layers and int(m.group(1)) >= layers:
                extra += t.numel
                seen.add(int(m.group(1)))
    extra_blocks = len(seen)
    core = total - extra
    off = abs(core - params) / max(params, 1)
    if off > 0.01:
        return f"{_fmt_params(params)} parameters vs {_fmt_params(core)} in the file", ""
    evidence = (
        (f"{layers} blocks, " if layers else "") + (f"width {hidden}, " if hidden else "")
        + f"{_fmt_params(params)} parameters " + ("— an exact match" if core == params else f"— within {off:.2%}")
    )
    if extra_blocks:
        evidence += (
            f"; the file also carries {extra_blocks} further block{'s' if extra_blocks > 1 else ''} "
            f"({_fmt_params(extra)}) outside that architecture, not on the map"
        )
    return None, evidence


def _numel(shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _fmt_params(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n >= 1e6 else str(n)


def apply_gguf_dtypes(nodes, headers: list[GGUFHeader], notes: list[str]) -> None:
    """Per-module dtypes from the GGUF tensor table. Modules whose tensors
    llama.cpp names in a way the mapping does not know (fused q/k/v, a new
    architecture's own parts) take their type from the unnamed tensors that
    can hold them — leaving them at the config's bf16 prices them at four
    times what is in the file."""
    by_module: dict[str, str] = {}
    unmapped = 0
    # unnamed matrices: per block and at the top level, numel by dtype
    loose_block: dict[int, dict[str, int]] = {}
    loose_top: list[GGUFTensor] = []
    for h in headers:
        for t in h.tensors:
            mod = hf_module_for(t.name)
            if mod is None:
                unmapped += 1
                if len(t.shape) >= 2:
                    m = _BLOCK_OF_TENSOR.match(t.name)
                    if m:
                        d = loose_block.setdefault(int(m.group(1)), {})
                        d[t.dtype] = d.get(t.dtype, 0) + t.numel
                    else:
                        loose_top.append(t)
                continue
            # a module with several tensors at different types (fused experts):
            # keep the lowest-precision one — it dominates the bytes
            prev = by_module.get(mod)
            by_module[mod] = t.dtype if prev is None else _coarser(prev, t.dtype)
    # checkpoint names may be relative to a base model prefix (e.g. a model
    # whose HF tree is "model.layers…" — or not); match by suffix
    by_id = {n.id: n for n in nodes}
    hits = 0
    named: set[str] = set()
    for mod, d in by_module.items():
        n = by_id.get(mod)
        if n is None:
            cands = [x for x in nodes if x.id.endswith("." + mod) or x.id == mod.split(".", 1)[-1]]
            n = cands[0] if len(cands) == 1 else None
        if n is not None:
            n.dtype = d
            named.add(n.id)
            hits += 1
    # the rest: matrices the mapping could not name. A module can only live in
    # its block's unnamed tensors if they are big enough to hold it; one that
    # is bigger is stored outside the blocks — a top-level tensor of exactly
    # its size, or one it is a per-layer slice of (Qwen4's per-layer token
    # embedding: 40 slices of one 20B tensor, at a different quant type than
    # anything inside the blocks).
    inferred = 0
    for n in nodes:
        shapes = n.weight_shapes or {}
        own = sum(_numel(sh) for sh in shapes.values() if len(sh) >= 2)
        if n.id in named or not own:
            continue
        guess = None
        m = _BLOCK_OF_NODE.search(n.id)
        if m:
            by_dtype = loose_block.get(int(m.group(1)), {})
            if own <= sum(by_dtype.values()):
                guess = max(by_dtype, key=by_dtype.get)  # type: ignore[arg-type]
        if guess is None:
            cands = {t.dtype for t in loose_top if t.numel == own} or {
                t.dtype for t in loose_top if t.numel > own and t.numel % own == 0
            }
            guess = next(iter(cands)) if len(cands) == 1 else None
        if guess:
            n.dtype = guess
            inferred += 1
    if unmapped:
        notes.append(
            f"{unmapped} GGUF tensors have no standard HF name"
            + (
                f"; {inferred} module types take their quant type from the unnamed tensors that can hold them"
                if inferred else " (dtypes kept from config)"
            )
        )
    if not hits:
        notes.append("GGUF tensor names did not match the module tree; quant dtypes not applied")


def _coarser(a: str, b: str) -> str:
    from modelmap.analytics import bytes_of

    return a if bytes_of(a, 2) <= bytes_of(b, 2) else b


# ------------------------------------------------------------ weights view


def gguf_nodes(headers: list[GGUFHeader]):
    """Tensor list → (name, shape, dtype) triples for weights_view, with
    standard llama.cpp names rewritten to their HF paths so the fallback tree
    still classifies (q_proj → linear, self_attn → attention)."""
    out = []
    for h in headers:
        for t in h.tensors:
            leaf = t.name.rsplit(".", 1)[-1] if t.name.endswith((".weight", ".bias")) else "weight"
            mod = hf_module_for(t.name)
            out.append((f"{mod}.{leaf}" if mod else t.name, t.shape, t.dtype))
    return out
