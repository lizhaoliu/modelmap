"""Model-id → Graph, without downloading weights (design doc §05).

Pipeline:
  1. AutoConfig.from_pretrained            — fetches config.json only (~2 KB)
  2. instantiate under torch.device("meta") — full nn.Module tree, no storage
  3. hooked fake forward (trace.py)         — execution order + tensor shapes
  4. collapse repeats (collapse.py) + serialize

Fallback ladder: full → structural (forward faulted; approximate order) →
weights view (instantiation impossible; tree from safetensors names alone).

Sources (design doc §16–§18):
  owner/name            a Hub repo (config.json + safetensors / pytorch bins)
  owner/name:Q4_K_M     a GGUF variant in a Hub repo — config rebuilt from the
                        GGUF header, real quant dtypes per module (gguf.py)
  local:/path/to/ckpt   a local checkpoint directory, file or .gguf — only
                        when the caller allows it (the CLI does; the hosted
                        server does not)
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections import Counter, defaultdict

import torch
from torch import nn

import transformers
from huggingface_hub import get_safetensors_metadata
from transformers import AutoConfig, AutoModel

from modelmap import analytics, assemble, collapse, edges, gguf, trace, weights_view
from modelmap.annotate import annotate, load_plugins
from modelmap.hubio import commit_of, is_auth_error, is_rate_limited, repo_files, repo_info, with_retries
from modelmap.ids import LOCAL_PREFIX, LocalPathError, Source, parse_model_id  # noqa: F401
from modelmap.schema import SCHEMA_VERSION, Graph, Node

log = logging.getLogger(__name__)


class UnsupportedArchitectureError(RuntimeError):
    pass


# model-id grammar lives in ids.py (torch-free, shared with the server)


def _list_files(src: Source, revision: str, token: str | None) -> list[str]:
    if src.local:
        if os.path.isfile(src.repo):
            return [os.path.basename(src.repo)]
        out = []
        for root, _, fs in os.walk(src.repo):
            rel = os.path.relpath(root, src.repo)
            for f in fs:
                out.append(f if rel == "." else f"{rel}/{f}")
        return sorted(out)
    return repo_files(src.repo, revision, token)


def _weights_format(files: list[str]) -> str | None:
    low = [f.lower() for f in files]
    if any(f.endswith(".safetensors") for f in low):
        return "safetensors"
    if any(f.endswith(".gguf") for f in low):
        return "gguf"
    if any(f.endswith((".bin", ".pt", ".pth")) for f in low):
        return "pytorch"
    return None


_MOE_CLS = re.compile(r"(SparseMoe|Experts$|MoE$|MoeBlock$|MoEBlock$|MoeMLP$|MoELayer$|SparseMoeBlock)", re.I)


def extract_graph(
    model_id: str,
    revision: str = "main",
    token: str | None = None,
    trust_remote_code: bool = False,
    seq_len: int = trace.DEFAULT_SEQ_LEN,
    allow_local: bool = False,
) -> Graph:
    src = parse_model_id(model_id, allow_local=allow_local)
    graph = _extract(src, revision, token, trust_remote_code, seq_len)
    graph.revision = revision  # as asked, not the commit it was read at
    return graph


def _extract(src: Source, revision: str, token: str | None, trust_remote_code: bool, seq_len: int) -> Graph:
    notes: list[str] = []
    plugins = load_plugins()
    if plugins:
        notes.append("plugins: " + ", ".join(plugins))

    # The file listing is a Hub *API* call (rate-limited per IP, and a hosted
    # server shares its egress IP); config.json is a plain file fetch. So list
    # only when the id asks for it: a variant, a GGUF-looking repo name, or a
    # local path (free) — otherwise only if the config turns out unloadable.
    files: list[str] | None = None
    if src.local or src.variant or "gguf" in src.repo.lower():
        try:
            files = _list_files(src, revision, token)
        except Exception as e:
            if src.variant:
                raise
            log.warning("could not list files for %s: %s", src.repo, e)
            files = []
        variants = gguf.variants_of(files)
        if variants and (src.variant or _weights_format(files) != "safetensors"):
            return _extract_gguf(src, revision, token, files, variants, seq_len, notes)
        if src.variant:
            raise ValueError(f"'{src.repo}' has no GGUF files; ':{src.variant}' selects a GGUF variant")

    if not src.local:  # one state of the repo from here on, and no API call to find out which
        revision = commit_of(src.repo, revision, token)
    try:
        config = with_retries(
            lambda: AutoConfig.from_pretrained(
                src.repo, revision=revision, token=token, trust_remote_code=trust_remote_code
            )
        )
    except (ValueError, OSError) as e:
        # expected shapes: custom-code repos (execute arbitrary Python — refused
        # by default, §05), repos transformers can't parse at all (no
        # model_type, diffusers-style pipelines, brand-new architectures), and
        # local dirs without a config.json; all degrade to the weights view —
        # or to the GGUF path when that is what the repo holds
        if is_auth_error(e):
            # a gated repo: degrading would mask the one message the user can
            # act on (accept the license, add a token) behind a header failure
            raise
        if files is None:
            try:
                files = _list_files(src, revision, token)
            except Exception as le:
                # surface the Hub's answer when it is the informative one — a
                # missing/private repo, a gated repo, or a rate-limited server
                # (the server maps 429s to a friendly 503); otherwise the
                # config error is the story
                if is_rate_limited(le):
                    # the listing is an API call, the weights' index is a file: a
                    # model too new for transformers can still be read from it
                    try:
                        return _weights_only(src, revision, token, [*notes, _degrade_note(e)], "safetensors")
                    except Exception as we:  # no index to read: the limit is the story
                        raise we if is_auth_error(we) else le
                if "not found" in str(le).lower() or is_auth_error(le) or "429" in str(le):
                    raise le
                raise e
        if assemble.INDEX in files:
            graph = _extract_pipeline(src, revision, token, files, seq_len, notes)
            if graph is not None:
                return graph
        variants = gguf.variants_of(files)
        if variants:
            return _extract_gguf(src, revision, token, files, variants, seq_len, notes)
        graph = _extract_described(src, revision, token, files, seq_len, notes)
        if graph is not None:
            return graph
        notes.append(_degrade_note(e))
        return _weights_only(src, revision, token, notes, _weights_format(files))
    fmt = _weights_format(files) if files is not None else None

    # eager attention is plain matmul+softmax and always has meta kernels;
    # sdpa/flash backends may not
    config._attn_implementation = "eager"

    try:
        model = _instantiate_meta(config, trust_remote_code)
    except UnsupportedArchitectureError as e:
        notes.append(f"could not instantiate architecture: {e}")
        return _weights_only(src, revision, token, notes, fmt)

    graph = _graph_from_model(src, revision, model, config, seq_len, notes)
    graph.weights_format = fmt
    if _apply_dtypes(src, revision, token, config, graph.nodes, notes) and fmt is None:
        graph.weights_format = "safetensors"
    return graph


# ------------------------------------------------- anything diffusers defines


def _extract_pipeline(src: Source, revision: str, token: str | None, files: list[str], seq_len: int, notes: list[str]) -> Graph | None:
    """A repo with a model_index.json: text encoder, denoiser and decoder on
    one map, whichever library each comes from."""
    index = assemble.read_json(src, assemble.INDEX, revision, token)
    if index is None:
        return None
    a = assemble.pipeline(src, index, revision, token)
    for name, why in a.missing.items():
        notes.append(f"{name} is not on the map, nor in its totals: {why}")
    if not a.parts:
        return None
    graph = _graph_from_model(
        src, revision, assemble.as_module(a),
        assemble.RawConfig({"pipeline": a.cls}, a.cls), seq_len, notes, ran=assemble.run(a, seq_len),
    )
    graph.parts = [assemble.described(p.name, p.model, p.config, a.makes) for p in a.parts]
    graph.weights_format = _weights_format(files)
    for p in a.parts:
        declared = getattr(p.config, "dtype", None)
        if declared is not None:
            for n in graph.nodes:
                if n.weight_shapes and n.id.startswith(p.name + "."):
                    n.dtype = str(declared).removeprefix("torch.")
        try:
            tensors = weights_view.tensors_of(src, weights_view.main_files(files, p.name), revision, token)
        except Exception as e:
            if is_rate_limited(e):
                raise
            notes.append(f"{p.name}: no safetensors metadata: {type(e).__name__}")
            continue
        if tensors:
            _match_dtypes(tensors, p.config, graph.nodes, notes, part=p.name)
    return graph


def _descriptions(src: Source, base: str | None, files: list[str], revision: str, token: str | None) -> list[tuple]:
    """The diffusers configs that may describe a file of this repo: its own,
    and those of the repo its model card says it was made from."""
    return list(assemble.candidates(src, Source(base, base) if base else None, files, revision, token))


def _described(descriptions: list[tuple], tensors: list[weights_view.TensorTriple], notes: list[str]):
    """(model, config) from the description that agrees with the file
    (assemble.agreement); None when none does."""
    refused: list[str] = []
    close = None  # right size, other names: kept unless a later one is exact
    for where, raw, cls, library in descriptions:
        try:
            model, config = assemble.build_part(raw, cls, library)
        except ValueError as e:
            refused.append(f"{where}: {e}")
            continue
        problem, evidence, exact = assemble.agreement(model, tensors)
        if problem is None:
            found = model, config, f"architecture from {where}, a {cls}; checked against the file: {evidence}"
            close = found if exact else close or found
            if exact:
                break
            continue
        refused.append(f"{where}: {problem}")
    if close:
        notes.append(close[2])
        return close[0], close[1]
    if refused:
        notes.append("no description found matches the file (" + "; ".join(refused[:3]) + ")")
    return None


def _extract_described(src: Source, revision: str, token: str | None, files: list[str], seq_len: int, notes: list[str]) -> Graph | None:
    """A repo of loose safetensors, or one with a diffusers config.json: find
    the file that is a whole model and what describes it."""
    if not any(f.endswith(".safetensors") for f in files):
        return None
    # what might describe it first: most repos that end up here have nothing,
    # and every file header is one more request to the Hub
    descriptions = _descriptions(src, None if src.local else _made_from(src, revision, token), files, revision, token)
    if not descriptions:
        return None
    sets = weights_view.file_sets(src, files, revision, token)
    said: list[str] = []
    for group in sets[:4]:  # biggest first: adapters and small extras come last
        try:
            tensors = weights_view.tensors_of(src, group, revision, token)
        except Exception as e:
            if is_auth_error(e) or is_rate_limited(e):
                raise
            continue
        said = []
        built = _described(descriptions, tensors, said)
        if built is None:
            continue
        model, config = built
        graph = _graph_from_model(src, revision, model, config, seq_len, notes)
        graph.weights_format = "safetensors"
        notes.extend(said)
        if len(sets) > 1:
            notes.append(f"the repo holds {len(sets)} sets of weights; this map describes {group[0]}")
        _match_dtypes([(assemble._plain(t), s, d) for t, s, d in tensors], config, graph.nodes, notes)
        _usual_dtype(graph.nodes, tensors, notes)
        return graph
    notes.extend(said)
    return None


def _graph_from_model(
    src: Source, revision: str, model, config, seq_len: int, notes: list[str], ran: trace.Traced | None = None,
) -> Graph:
    nodes = _build_nodes(model)
    ran = ran or trace.run_trace(model, config, seq_len=seq_len)
    notes.extend(ran.notes)
    nodes, repeats = collapse.collapse_repeats(nodes)
    archs = getattr(config, "architectures", None) or []
    return Graph(
        schema_version=SCHEMA_VERSION,
        model_id=src.model_id,
        revision=revision,
        fidelity=ran.fidelity,
        architecture=archs[0] if archs else type(model).__name__,
        params_total=sum(p.numel() for p in model.parameters()),
        config={k: v for k, v in config.to_dict().items() if not k.startswith("_")},
        nodes=nodes,
        repeats=repeats,
        edges=edges.build(nodes, repeats, ran.steps, ran.links, ran.fidelity == "full", ran.wired),
        trace=ran.steps,
        notes=notes,
        parts=[assemble.described("", model, config)] if type(model).__module__.startswith("diffusers.") else [],
    )


def _usual_dtype(nodes: list[Node], tensors: list[weights_view.TensorTriple], notes: list[str]) -> None:
    """A file in another tool's naming still says what most of it is stored
    in, matrices and vectors apart. Only fills in what no name could."""
    bare = [n for n in nodes if n.weight_shapes and not n.dtype]
    held: dict[bool, Counter] = {True: Counter(), False: Counter()}
    for _, shape, dtype in tensors:
        held[len(shape) >= 2][dtype] += assemble._numel(shape)
    for n in bare:
        kind = held[any(len(s) >= 2 for s in (n.weight_shapes or {}).values())] or held[True] or held[False]
        if kind:
            n.dtype = kind.most_common(1)[0][0]
    if len(bare) > 3:
        notes.append(f"the file names its tensors another way: {len(bare)} module types show the precision most of it is stored in")


def _mixed_layers(headers) -> bool:
    """True when the same tensor role is stored at different quant types in
    different blocks (Q4_K_M keeps some ffn_down at Q6_K, e.g.)."""
    by_role: dict[str, set[str]] = defaultdict(set)
    for h in headers:
        for t in h.tensors:
            m = re.match(r"^blk\.\d+\.(.+)$", t.name)
            if m:
                by_role[m.group(1)].add(t.dtype)
    return any(len(v) > 1 for v in by_role.values())


_UNKNOWN_TYPE = re.compile(r"model type `([^`]+)` but Transformers does not recognize")


def _degrade_note(e: Exception) -> str:
    """Why the config rung failed, in one honest sentence. Transformers' own
    error ends with several lines of pip-upgrade advice that is wrong for
    architectures that only exist in a vendor's codebase — don't parrot it."""
    msg = str(e)
    if "trust_remote_code" in msg:
        return "repo requires trust_remote_code; refused — weights view only"
    m = _UNKNOWN_TYPE.search(msg)
    if m:
        return (
            f"model type `{m.group(1)}` isn't in transformers {transformers.__version__} — "
            "either brand-new, or loadable only through the vendor's own code — weights view only"
        )
    short = msg.split("You can update Transformers")[0].strip().rstrip(".")
    return f"not a transformers-loadable config ({short}) — weights view only"


def _weights_only(src: Source, revision: str, token: str | None, notes: list[str], fmt: str | None) -> Graph:
    if src.local:
        tensors = weights_view.local_safetensors(src.repo)
        if not tensors:
            hint = (
                " — this repo's config needs trust_remote_code; retry with --trust-remote-code "
                "(runs the repo's own Python)"
                if any("trust_remote_code" in n for n in notes)
                else ""
            )
            raise LocalPathError(f"{src.repo}: no config.json transformers can load and no safetensors files{hint}")
        return weights_view.weights_graph(src.model_id, revision=revision, notes=notes, tensors=tensors, weights_format=fmt)
    try:
        return weights_view.weights_graph(src.repo, revision=revision, token=token, notes=notes, weights_format=fmt)
    except ValueError as e:
        if "no safetensors" not in str(e):
            raise
        # tell the user what the repo *does* hold and why that isn't readable
        if fmt == "pytorch":
            raise ValueError(
                f"'{src.repo}' ships only pickle checkpoints (.bin/.pt) — those can't be inspected "
                "without downloading and executing them; modelmap reads transformers configs, "
                "safetensors, and GGUF"
            ) from e
        raise ValueError(
            f"'{src.repo}' has no transformers-loadable config, no safetensors, and no GGUF — "
            "nothing modelmap can read without downloading weights"
        ) from e


def _open_gguf(src: Source, f: str, revision: str, token: str | None) -> gguf.Fetch:
    if src.local:
        return gguf.local_fetcher(os.path.join(src.repo, f) if os.path.isdir(src.repo) else src.repo)
    return gguf.hub_fetcher(src.repo, f, revision, token)


def _extract_gguf(
    src: Source, revision: str, token: str | None, files: list[str],
    variants: dict[str, list[str]], seq_len: int, notes: list[str],
) -> Graph:
    def read(f: str) -> gguf.GGUFHeader:
        # a fresh fetcher per attempt: read_header closes its client when it
        # finishes, and a retry (a short Hub 429) must not reuse a closed one
        return with_retries(lambda: gguf.read_header(_open_gguf(src, f, revision, token)))

    # the variant, its shards (wherever the repo keeps them), and the variants
    # that are the model rather than a piece of it
    label, shards, headers, variants = gguf.resolve_variant(variants, src.variant, read, notes)
    head = headers[0]
    for h in headers:  # what the parser had to work out for itself (unlisted quant types)
        notes.extend(n for n in h.notes if n not in notes)
    extra = {"weights_format": "gguf", "variant": label, "variants": list(variants)}
    projectors = [f for f in gguf.companions_of(files) if f not in shards]
    if projectors:
        notes.append(
            f"the repo also ships a vision projector as a separate GGUF ({projectors[0].rsplit('/', 1)[-1]}"
            + (f" and {len(projectors) - 1} more" if len(projectors) > 1 else "")
            + ") — this map is the language model"
        )
    try:
        config, cnotes = gguf.config_from_header(head, headers[1:])
        notes.extend(cnotes)
        config._attn_implementation = "eager"
        model = _instantiate_meta(config, False)
    except (gguf.GGUFError, UnsupportedArchitectureError) as e:
        # transformers' GGUF table knows a dozen architectures; the model this
        # file was quantized from usually has a config.json that says it all
        # (a later shard picked by name is a piece of a model: nothing to look up)
        built = None if gguf.is_tail(head) else _gguf_from_base(src, revision, token, headers, files, notes)
        if built is None:
            notes.append(f"{e} — weights view from the GGUF tensor table")
            return weights_view.weights_graph(
                src.model_id, revision=revision, notes=notes, tensors=gguf.gguf_nodes(headers), **extra
            )
        model, config = built
    graph = _graph_from_model(src, revision, model, config, seq_len, notes)
    graph.weights_format, graph.variant, graph.variants = "gguf", label, list(variants)
    # config-declared dtype first (f16/bf16 floor), then the real quant types
    declared = getattr(config, "dtype", None)
    for n in graph.nodes:
        if n.weight_shapes:
            n.dtype = str(declared).removeprefix("torch.") if declared else None
    if graph.parts:
        _match_dtypes([(assemble._plain(t), s, d) for t, s, d in gguf.gguf_nodes(headers)], config, graph.nodes, notes)
        _usual_dtype(graph.nodes, gguf.gguf_nodes(headers), notes)
    else:
        gguf.apply_gguf_dtypes(graph.nodes, headers, notes)
    total = sum(t.numel * analytics.bytes_of(t.dtype, 2) for h in headers for t in h.tensors)
    notes.append(
        f"{label}: ≈{analytics.fmt_bytes(total)} of tensors in the file"
        + ("; quant types vary per layer — the map shows the first block's" if _mixed_layers(headers) else "")
    )
    # the document's config records what the header told us
    graph.config["gguf"] = {
        k: v for k, v in head.kv.items()
        if not k.startswith(("tokenizer.", "_")) and not isinstance(v, (list, dict)) and len(str(v)) < 200
    }
    return graph


def _quantized_base(src: Source, revision: str, token: str | None) -> str | None:
    """The repo this one's model card says it is a quantization of (the Hub
    turns `base_model:` + a quantized relation into this tag)."""
    return _made_from(src, revision, token, ("quantized",))


def _made_from(src: Source, revision: str, token: str | None, how: tuple[str, ...] = ("quantized", "finetune", "merge")) -> str | None:
    info = repo_info(src.repo, revision, token)
    for relation in how:  # an adapter is not the model it is for
        for tag in info.tags or []:
            if tag.startswith(f"base_model:{relation}:"):
                return tag.split(":", 2)[2]
    return None


def _gguf_from_base(src: Source, revision: str, token: str | None, headers, files: list[str], notes: list[str]):
    """(model, config) built from the config.json of the model this GGUF
    repo says it quantizes — or None, with the reason in `notes`.

    A card's claim is not evidence, so the result is only used when the file
    agrees with it: gguf.verify_against compares depth, width, heads and the
    parameter total. A GGUF holds the language model alone (a vision tower
    ships beside it as mmproj), so a composite config contributes its
    text_config, under the text model's own causal-LM class."""
    head = headers[0]
    base = None
    try:
        base = None if src.local else _quantized_base(src, revision, token)
        if not base:
            return _described(_descriptions(src, None, files, revision, token), gguf.gguf_nodes(headers), notes)
        full = with_retries(lambda: AutoConfig.from_pretrained(
            base, revision=commit_of(base, token=token), token=token, trust_remote_code=False))
    except Exception as e:
        # throttled: answer 503 and try again, rather than cache a fallback
        # view for a day because of one bad minute
        if is_rate_limited(e):
            raise
        if base:
            built = _described(_descriptions(src, base, files, revision, token), gguf.gguf_nodes(headers), notes)
            if built is not None:
                return built
            notes.append(
                f"the model card names {base} as the model quantized here, but its config could not be used "
                f"({_degrade_note(e).split(' — ')[0]})"
            )
        return None
    config = getattr(full, "text_config", None)
    if config is None or isinstance(config, dict):
        config = full
    # a split file keeps these two tables in whichever shard they landed in
    named = {t.name: t for h in headers for t in h.tensors if t.name in ("token_embd.weight", "output.weight")}
    emb = named.get("token_embd.weight")
    if emb and emb.shape and getattr(config, "vocab_size", None) not in (None, emb.shape[0]):
        notes.append(f"vocabulary {emb.shape[0]} in the file ({config.vocab_size} in {base}'s config)")
        config.vocab_size = emb.shape[0]
    config.tie_word_embeddings = "output.weight" not in named
    config.dtype = "bfloat16"  # as for header-built configs: shapes don't care, some MoE kernels do
    config._attn_implementation = "eager"
    # an embedding model's file says how it pools, and holds no output layer
    pools = head.kv.get(f"{head.architecture}.pooling_type") and "output.weight" not in named
    try:
        model = _language_model(config, head=not pools)
    except UnsupportedArchitectureError as e:
        notes.append(f"the model card names {base} as the model quantized here, but it could not be built ({e})")
        return None
    if isinstance(model, TextWithOutputLayer):
        # what the text model is a part of: the name people know it by
        config.architectures = getattr(full, "architectures", None) or [type(model.model).__name__]
        notes.append(
            f"transformers has no text-only class with an output layer for '{config.model_type}': "
            f"this is its {type(model.model).__name__} with the file's output layer (lm_head) on top"
        )
    params = sum(p.numel() for p in model.parameters())
    problem, evidence = gguf.verify_against(
        headers,
        layers=getattr(config, "num_hidden_layers", None),
        hidden=getattr(config, "hidden_size", None),
        heads=getattr(config, "num_attention_heads", None),
        params=params,
        output_layer=_has_output_layer(model),
    )
    if problem:
        notes.append(
            f"the model card names {base} as the model quantized here, but the file does not match it ({problem})"
        )
        return None
    notes.append(
        f"architecture from {base}, which this repo's model card says it quantizes (transformers has no GGUF "
        f"mapping for '{head.architecture}'); checked against the file: {evidence}"
    )
    return model, config


def _language_model(config, *, head: bool = True):
    """The text model a config describes, on the meta device, with its output
    layer — checked on what was built, not on what transformers was expected
    to have: a map without its lm_head looks complete and is wrong."""
    try:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        lm = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(config.model_type)
        if lm:
            config.architectures = [lm]
    except ImportError:
        pass
    model = _instantiate_meta(config, False)
    if head and not _has_output_layer(model):
        tied = bool(getattr(config, "tie_word_embeddings", False))
        try:
            table = model.get_input_embeddings().weight
        except (AttributeError, NotImplementedError):
            return model  # no token table: not a language model
        width = getattr(config, "hidden_size", None) or table.shape[1]
        if not tied or table.shape[1] == width:  # a table of another width cannot double as the output layer
            model = TextWithOutputLayer(model, table, width, tied)
    return model


def _has_output_layer(model) -> bool:
    get = getattr(model, "get_output_embeddings", None)
    try:
        return get is not None and get() is not None
    except (AttributeError, NotImplementedError):
        return False


class TextWithOutputLayer(torch.nn.Module):
    """A headless text model plus the output layer its GGUF file holds.

    A third of the vision-language architectures in transformers have no
    text-only causal-LM class: the output layer exists only on the class that
    also holds the vision tower, which a GGUF ships separately. The names are
    the ones every other causal LM (and gguf.hf_module_for) uses."""

    main_input_name = "input_ids"

    def __init__(self, model, table: torch.nn.Parameter, width: int, tied: bool):
        super().__init__()
        self.model = model
        with torch.device("meta"):
            self.lm_head = torch.nn.Linear(width, table.shape[0], bias=False, dtype=table.dtype)
        if tied:
            self.lm_head.weight = table
        self.eval()

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, **inputs):
        return self.lm_head(self.model(**inputs).last_hidden_state)


def _instantiate_meta(config, trust_remote_code: bool):
    """Build the module tree on the meta device — milliseconds at any scale.

    Instantiates under the checkpoint's declared float dtype: some kernels
    (e.g. MoE grouped matmul) assert bf16 inputs even on meta tensors.
    """
    declared = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if isinstance(declared, str):
        declared = getattr(torch, declared, None)
    use_dtype = declared if isinstance(declared, torch.dtype) and declared.is_floating_point else None

    builders = []
    for arch in getattr(config, "architectures", None) or []:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            # the checkpoint's own class (e.g. Qwen3ForCausalLM) beats AutoModel,
            # which resolves to the headless base model
            builders.append((arch, lambda cls=cls: cls(config)))
    builders.append((
        "AutoModel",
        lambda: AutoModel.from_config(config, trust_remote_code=trust_remote_code),
    ))

    errors = []
    for label, build in builders:
        try:
            with torch.device("meta"), _default_dtype(use_dtype):
                model = build()
            model.eval()
            return model
        except Exception as e:
            errors.append(f"{label}: {type(e).__name__}: {e}")
    raise UnsupportedArchitectureError("; ".join(errors))


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype | None):
    if dtype is None:
        yield
        return
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _build_nodes(model) -> list[Node]:
    order_in_parent: dict[str, int] = {}
    for name, module in model.named_modules():
        for i, (child_name, _) in enumerate(module.named_children()):
            order_in_parent[f"{name}.{child_name}" if name else child_name] = i

    nodes = []
    for name, module in model.named_modules():
        own = {pn: list(p.shape) for pn, p in module.named_parameters(recurse=False)}
        parent = None if not name else (name.rsplit(".", 1)[0] if "." in name else "")
        nodes.append(Node(
            id=name,
            kind=_classify(name, module),
            cls=type(module).__name__,
            parent=parent,
            depth=0 if not name else name.count(".") + 1,
            order=order_in_parent.get(name, 0),
            params=sum(p.numel() for p in module.parameters()),
            weight_shapes=own or None,
            attrs=annotate(name, module) or None,
        ))
    return nodes


def _classify(name: str, module: nn.Module) -> str:
    cls = type(module).__name__
    lcls = cls.lower()
    leaf = name.rsplit(".", 1)[-1].lower() if name else ""
    has_children = next(module.children(), None) is not None

    if "rotary" in lcls or "rotary" in leaf:
        return "module"  # rope is computation, not a lookup table
    if isinstance(module, nn.Embedding) or "embedding" in lcls or "embed" in leaf:
        return "embedding"
    if leaf in ("lm_head", "score", "classifier") or lcls.endswith("head"):
        return "head"
    if "attention" in lcls or leaf in ("self_attn", "attn", "attention", "cross_attn"):
        return "attention"
    if "norm" in lcls or "norm" in leaf:  # before moe: Qwen3MoeRMSNorm is a norm
        return "norm"
    # the MoE block itself, or the (fused or ModuleList) experts container —
    # not every class that merely carries "Moe" in its name (decoder layers, norms)
    if _MOE_CLS.search(cls) or leaf == "experts":
        return "moe"
    if (
        "mlp" in lcls or "feedforward" in lcls or "intermediate" in lcls
        or "expert" in lcls or leaf in ("mlp", "ffn")
    ):
        return "mlp"
    if isinstance(module, nn.Linear) or cls == "Conv1D":  # transformers Conv1D ≡ linear
        return "linear"
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return "conv"
    return "container" if has_children else "module"


_PACKED = ("qweight", "weight_packed", "qzeros", "weight.absmax")  # AWQ/GPTQ, compressed-tensors, bnb


def _quant_label(config) -> str | None:
    """A dtype label for quantized linear weights, from quantization_config."""
    q = getattr(config, "quantization_config", None)
    if q is None:
        return None
    q = q if isinstance(q, dict) else getattr(q, "to_dict", lambda: {})()
    method = str(q.get("quant_method") or "").lower()
    bits = q.get("bits") or q.get("weight_bits") or q.get("num_bits")
    if method in ("bitsandbytes", "bnb"):
        if q.get("load_in_4bit"):
            return str(q.get("bnb_4bit_quant_type") or "int4")
        if q.get("load_in_8bit"):
            return "int8"
    if method in ("fp8", "fbgemm_fp8", "finegrained_fp8"):
        return "f8_e4m3"
    if method == "mxfp4":
        return "mxfp4"
    if method == "modelopt":  # NVIDIA TensorRT Model Optimizer exports
        algo = str(q.get("quant_algo") or "").lower()
        if "nvfp4" in algo:
            return "nvfp4"
        if "fp8" in algo:
            return "f8_e4m3"
    if method == "compressed-tensors":
        groups = q.get("config_groups") or {}
        g0 = next(iter(groups.values()), {}) if isinstance(groups, dict) else {}
        w = (g0 or {}).get("weights") or {}
        nb, typ = w.get("num_bits"), str(w.get("type") or "int")
        if nb:
            return f"f8_e4m3" if typ == "float" and nb == 8 else f"int{nb}"
    if bits:
        return f"int{bits}"
    return None


def _apply_dtypes(src: Source, revision, token, config, nodes, notes) -> bool:
    """Meta params default to fp32; real dtypes come from config and headers.

    Per module, the `weight` tensor's dtype wins (scales / zero-points /
    absmax side tensors must not overwrite it); modules whose checkpoint
    tensors are packed quantized weights get the quantization_config label."""
    declared = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if declared is not None:
        d = str(declared).removeprefix("torch.")
        for n in nodes:
            if n.weight_shapes:
                n.dtype = d
    try:
        if src.local:
            tensors = weights_view.local_safetensors(src.repo)
        else:
            meta = with_retries(
                lambda: get_safetensors_metadata(src.repo, revision=revision, token=token)
            )
            tensors = [
                (tname, list(info.shape), str(info.dtype).lower())
                for fm in meta.files_metadata.values()
                for tname, info in fm.tensors.items()
            ]
    except Exception as e:
        if is_auth_error(e):  # public config, gated weights (meta-llama style)
            notes.append("weight headers are gated — dtypes shown are config.json's declaration")
        else:
            notes.append(f"no safetensors metadata: {type(e).__name__}")
        return False
    _match_dtypes(tensors, config, nodes, notes)
    return bool(tensors)


_NEW_NAME = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
_OLD_ATTENTION = re.compile(r"(?<=\.attentions\.\d\.)(query|key|value|proj_attn)\.")


def _match_dtypes(
    tensors: list[weights_view.TensorTriple], config, nodes: list[Node], notes: list[str], part: str = "",
) -> None:
    """Give every module the dtype its checkpoint tensors are stored in. `part`
    names the component of a pipeline these tensors are for."""
    here = f"{part}." if part else ""
    nodes = [n for n in nodes if n.id == part or n.id.startswith(here)]
    qlabel = _quant_label(config)
    # checkpoints in a vendor layout (DeepSeek's "layers.N.ffn.experts.3.w1")
    # are renamed on load by transformers' conversion mapping; apply the same
    # renames so tensors find their modules
    renames = _checkpoint_renames(getattr(config, "model_type", None))
    if renames:
        tensors = [(_apply_renames(t, renames), shape, dtype) for t, shape, dtype in tensors]
    if part:  # diffusers reads the attention names of its first years too
        tensors = [(_OLD_ATTENTION.sub(lambda m: _NEW_NAME[m.group(1)] + ".", t), shape, dtype) for t, shape, dtype in tensors]
    # a separate dtype for routed experts (DeepSeek-V4: fp4 experts, fp8 elsewhere)
    expert_label = getattr(config, "expert_dtype", None)
    expert_label = str(expert_label).lower() if isinstance(expert_label, str) else None
    # module → {leaf: (dtype, numel)}
    per_module: dict[str, dict[str, tuple[str, int]]] = defaultdict(dict)
    for tname, shape, dtype in tensors:
        mod, _, leaf = tname.rpartition(".")
        # "weight.absmax" style (bnb) nests one level deeper: fold into the module
        if leaf in ("absmax", "quant_map", "quant_state", "nested_absmax", "nested_quant_map") or leaf.startswith("quant_state"):
            mod, _, l2 = mod.rpartition(".")
            leaf = f"{l2}.{leaf}"
        numel = 1
        for d in shape:
            numel *= d
        per_module[mod if mod or part else tname][leaf] = (dtype, numel)
    dtype_by_module: dict[str, str] = {}
    quantized = 0
    for mod, leaves in per_module.items():
        # the module's main tensor: `weight` if present, else the largest
        main_leaf = "weight" if "weight" in leaves else max(leaves, key=lambda k: leaves[k][1])
        main_dtype = leaves[main_leaf][0]
        packed = any(k in leaves for k in _PACKED) or main_dtype in ("i32", "u8", "i8", "f8_e4m3", "f8_e5m2")
        # an NVFP4 export is mixed: only its byte-packed tensors are 4-bit, the
        # layers it left in FP8 (and everything in bf16) are what they say
        if qlabel == "nvfp4" and main_dtype != "u8":
            packed = False
        if qlabel and packed:
            dtype_by_module[mod] = expert_label if expert_label and re.search(r"(^|\.)experts(\.|$)", mod) and "shared" not in mod else qlabel
            quantized += 1
            continue
        dtype_by_module[mod] = main_dtype
    # checkpoint names may omit the base-model prefix (gpt2: "h.0.attn…" for
    # module "transformer.h.0.attn…"), and per-expert tensors
    # ("…experts.7.gate_proj") belong to a fused experts module — resolve each
    # checkpoint module to the nearest node that owns weights, then vote
    by_id = {n.id[len(here):] if n.id != part or not part else "": n for n in nodes}
    owners = {i for i, n in by_id.items() if n.weight_shapes}
    prefixes = {i.split(".", 1)[-1]: i for i in by_id if i}  # stripped → full

    def resolve(mod: str) -> str | None:
        # … or carry one the module tree lacks ("model.layers.0" for a headless "layers.0")
        for cand in (mod, prefixes.get(mod), mod.partition(".")[2] or None):
            cur = cand
            while cur is not None:
                if cur in owners:
                    return cur
                cur = cur.rsplit(".", 1)[0] if "." in cur else None
        # … or name one step more on the way there ("vision_tower.vision_model.encoder")
        steps = mod.split(".")
        return next((c for i in range(1, len(steps) - 1) if (c := ".".join(steps[:i] + steps[i + 1:])) in owners), None)

    if not any(n.kind == "head" for n in nodes) and any(m.rsplit(".", 1)[-1] == "lm_head" for m in per_module):
        notes.append("the checkpoint holds an output layer (lm_head) that this map does not show")

    votes: dict[str, Counter] = defaultdict(Counter)
    for mod, d in dtype_by_module.items():
        target = resolve(mod)
        if target is not None:
            votes[target][d] += 1
    for nid, c in votes.items():
        by_id[nid].dtype = c.most_common(1)[0][0]
    if qlabel:
        qc = getattr(config, "quantization_config", None)
        method = str(qc.get("quant_method", "")) if isinstance(qc, dict) else ""
        hit = sum(1 for n in nodes if n.dtype and n.dtype in (qlabel, expert_label))
        if hit:
            notes.append(
                f"{hit} module types carry {qlabel} quantized weights"
                + (f"; routed experts {expert_label}" if expert_label and any(n.dtype == expert_label for n in nodes) else "")
                + (f" ({method})" if method else " (quantization_config)")
            )
        else:
            notes.append(
                f"quantization_config says {method or qlabel}, but the checkpoint's tensor names did not match "
                "the module tree — weights are shown at the config's declared dtype"
            )


def _checkpoint_renames(model_type: str | None) -> list[tuple[re.Pattern, str]]:
    """(pattern, replacement) pairs transformers applies to this model type's
    checkpoint keys on load (transformers ≥ 5 conversion mapping); [] otherwise."""
    if not model_type:
        return []
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return []
    try:
        mapping = get_checkpoint_conversion_mapping(model_type) or []
    except Exception:
        return []
    out: list[tuple[re.Pattern, str]] = []
    for conv in mapping:
        srcs = getattr(conv, "source_patterns", None) or []
        tgts = getattr(conv, "target_patterns", None) or []
        if not srcs or not tgts:
            continue
        for src in srcs:
            try:
                out.append((re.compile(src), tgts[0]))
            except re.error:
                continue
    return out


def _apply_renames(name: str, renames: list[tuple[re.Pattern, str]]) -> str:
    for pat, rep in renames:
        if pat.search(name):
            name = pat.sub(rep, name, count=1)
    return name
