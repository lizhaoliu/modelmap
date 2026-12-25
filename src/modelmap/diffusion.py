"""Making a diffusers model run on the meta device.

Every denoiser has its own forward, but they speak one vocabulary: the noisy
picture is `hidden_states` or `sample`, the prompt `encoder_hidden_states`,
the noise level `timestep`, and the widths stand in the config. So inputs are
made from the *names* of the arguments, not per model. What a signature does
not say is how the picture is laid out (a row of patches, an image, a video);
the layouts are tried in turn and the one that runs is the one.

Tensors that carry pictures and text live on the meta device. Masks and
position ids may steer the forward (how many tokens are images?), which a
tensor without values cannot do: a second round puts those on the CPU, and
`values_where_known` lets the two kinds meet.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Iterator

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map
from torch.utils._python_dispatch import TorchDispatchMode

# a small picture whose sides differ from each other and from any usual
# channel count, so that a wrong layout fails instead of passing by accident
_F, _H, _W = 1, 24, 40


class _MetaWins(TorchDispatchMode):
    """An op on tensors without values has no values, whatever else goes in.
    Ops among CPU tensors alone stay there, so what steers the forward is
    really computed."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        flat = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        if any(x.is_meta for x in flat) and any(not x.is_meta for x in flat):
            if "index" in func.__name__:  # which rows a mask picks is known: keep how many they are
                args = tuple(_picked(a) if isinstance(a, (list, tuple)) else a for a in args)
            args, kwargs = tree_map(lambda x: x.to("meta") if isinstance(x, torch.Tensor) else x, (args, kwargs))
        return func(*args, **kwargs)


def _picked(indices):
    out: list[Any] = []
    for x in indices:
        if isinstance(x, torch.Tensor) and x.dtype == torch.bool and not x.is_meta:
            out.extend(x.nonzero(as_tuple=True))
        else:
            out.append(x)
    return type(indices)(out)


class _RepeatByCount(TorchFunctionMode):
    """repeat_interleave insists on one device before any op is dispatched."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(func, "__name__", "") == "repeat_interleave" and len(args) > 1 and isinstance(args[1], torch.Tensor):
            x, n, dim = args[0], args[1], kwargs.get("dim", args[2] if len(args) > 2 else None)
            if x.is_meta and not n.is_meta and dim is not None:
                n = n.expand(x.shape[dim]) if n.numel() == 1 else n
                return x.index_select(dim, torch.repeat_interleave(torch.arange(n.numel()), n).to("meta"))
        return func(*args, **kwargs)


def _first(cfg: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        v = cfg.get(k)
        if v is not None:
            return v
    return default


def _int(v: Any, default: int = 1) -> int:
    if isinstance(v, (list, tuple)):
        v = v[0] if v else default
    return int(v) if isinstance(v, (int, float)) else default


def _text_width(cfg: dict) -> int:
    return _int(_first(
        cfg, "text_embed_dim", "joint_attention_dim", "context_in_dim", "cap_feat_dim", "text_dim", "caption_channels",
        "in_text_dim", "encoder_hid_dim", "cross_attention_dim", default=768,
    ))


def _layouts(cfg: dict, dtype: torch.dtype) -> Iterator[tuple[str, Any, tuple[int, int, int]]]:
    """(name, noisy picture, (frames, height, width) in tokens)"""
    c = _int(_first(cfg, "in_channels", "in_visual_dim", default=4))
    if cfg.get("visual_cond"):
        c = 2 * c + 1
    meta = lambda *s: torch.zeros(s, device="meta", dtype=dtype)  # noqa: E731
    patch = _first(cfg, "patch_size", default=1)
    p = _int(patch[-1] if isinstance(patch, (list, tuple)) else patch)
    grid = (_F, _H // p, _W // p)
    yield "a row of patches", meta(1, _F * _H * _W, c), (_F, _H, _W)
    yield "a row of patches", meta(1, math.prod(grid), c * p * p), grid
    yield "an image", meta(1, c, _H, _W), grid
    yield "a video", meta(1, c, _F, _H, _W), grid
    yield "a video", meta(1, _F, c, _H, _W), grid
    yield "a video", meta(1, _F, _H, _W, c), grid
    yield "a list of images", [meta(c, _F, _H, _W)], grid


def _arguments(model, cfg: dict, picture: Any, grid: tuple[int, int, int], text: int, control: str, dtype) -> dict[str, Any]:
    meta = lambda *s: torch.zeros(s, device="meta", dtype=dtype)  # noqa: E731
    count = lambda *s: torch.zeros(s, device=control, dtype=torch.long)  # noqa: E731
    f, h, w = grid
    n = f * h * w
    width = _text_width(cfg)
    axes = len(_first(cfg, "axes_dims_rope", "axes_dim_rope", "axes_dims", "rope_axes_dim", default=(0, 0, 0)))
    text, text2 = _int(cfg.get("text_len"), text), _int(cfg.get("text_len_t5"), text)  # HunyuanDiT's are fixed
    # LTX-2's connectors pad the prompt with learned tokens, a whole number of times
    text = max(text, max((_int(v) for k, v in cfg.items() if k.endswith("learnable_registers") and v), default=0))
    prompt = meta(1, text, width)
    said = cfg.get("caption_channels")
    several = [_int(w) for w in said] if isinstance(said, (list, tuple)) else []  # HiDream: one width per text encoder
    t5 = _int(_first(cfg, "cross_attention_dim_t5", default=several[0] if several else width))
    known = {
        "encoder_hidden_states": lambda: prompt,
        "encoder_hidden_states_t5": lambda: meta(1, text2, t5),
        "text_embedding_mask_t5": lambda: torch.ones(1, text2, device=control, dtype=torch.long),
        # one hidden state per layer of the text encoder; the model picks the ones it wants
        "encoder_hidden_states_llama3": lambda: meta(1 + max(cfg.get("llama_layers") or [0]), 1, text, several[-1] if several else width),
        "pooled_embeds": lambda: meta(1, _int(cfg.get("text_emb_dim"), 768)),
        "audio_hidden_states": lambda: meta(1, _W, _int(cfg.get("audio_in_channels"), 128)),
        "audio_encoder_hidden_states": lambda: prompt, "audio_num_frames": lambda: _W,
        "cap_feats": lambda: [meta(text, width)],
        "encoder_hidden_states_mask": lambda: torch.ones(1, text, device=control, dtype=torch.bool),
        "encoder_attention_mask": lambda: torch.ones(1, text, device=control, dtype=torch.long),
        "text_embedding_mask": lambda: torch.ones(1, text, device=control, dtype=torch.long),
        "pooled_projections": lambda: meta(1, _int(_first(cfg, "pooled_projection_dim", "in_text_dim2", default=768))),
        "guidance": lambda: meta(1) if cfg.get("guidance_embeds") or cfg.get("guidance_embed") else None,
        "img_ids": lambda: count(n, axes).float() if control == "cpu" else meta(n, axes),
        "txt_ids": lambda: count(text, axes).float() if control == "cpu" else meta(text, axes),
        "img_shapes": lambda: [[(f, h, w)]],
        # Qwen-Image 2.1: the text encoder reserves one slot per 2×2 patches
        "img_mask": lambda: torch.tensor([[False] * text + [True] * (n // 4)], device=control),
        "num_frames": lambda: f, "height": lambda: h, "width": lambda: w,
        "original_size": lambda: meta(1, 2), "target_size": lambda: meta(1, 2), "crop_coords": lambda: meta(1, 2),
        "visual_rope_pos": lambda: [torch.arange(k, device=control) for k in (f, h, w)],
        "text_rope_pos": lambda: torch.arange(text, device=control),
        "added_cond_kwargs": lambda: _added(cfg, meta),
        # LTX-2's connectors: what every layer of the text encoder said, side by side
        "text_encoder_hidden_states": lambda: meta(1, text, _int(cfg.get("caption_channels"), width), _int(cfg.get("text_proj_in_factor"))),
        "prior_token_id": lambda: count(1, n), "prior_token_drop": lambda: torch.zeros(1, device=control, dtype=torch.bool),
    }
    needed = {  # optional elsewhere, and then about something else (a mask over the picture)
        "attention_mask": lambda: torch.ones(1, text, device=control, dtype=torch.long),
    }
    out: dict[str, Any] = {}
    for name, p in list(inspect.signature(type(model).forward).parameters.items())[1:]:
        if name in ("hidden_states", "sample", "x"):
            out[name] = picture
        elif name in ("timestep", "timesteps", "t"):
            out[name] = torch.zeros(1, device="meta", dtype=torch.long if "Long" in str(p.annotation) else dtype)
        elif name in known:
            v = known[name]()
            if v is not None:
                out[name] = v
        elif name in needed and p.default is inspect.Parameter.empty:
            out[name] = needed[name]()
        elif p.default is inspect.Parameter.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            raise TypeError(f"no dummy value for the argument '{name}'")
    if "return_dict" in inspect.signature(type(model).forward).parameters:
        out["return_dict"] = False
    return out


def _added(cfg: dict, meta) -> dict[str, Any] | None:
    if cfg.get("addition_embed_type") == "text_time":  # SDXL: pooled prompt + six sizes
        ids = 6 * _int(cfg.get("addition_time_embed_dim"), 256)
        return {"text_embeds": meta(1, _int(cfg.get("projection_class_embeddings_input_dim"), 2816) - ids), "time_ids": meta(1, 6)}
    if "use_additional_conditions" in cfg:  # PixArt
        return {"resolution": None, "aspect_ratio": None}
    return None


def ways_to_run(model, cfg: dict, seq_len: int) -> Iterator[tuple[str, Any]]:
    """(what the picture looked like, a callable that runs the forward), most
    likely first; the caller keeps the first that finishes."""
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    if hasattr(model, "decode") and hasattr(model, "encode"):  # an autoencoder: only its decoder makes the picture
        z = _int(_first(cfg, "latent_channels", "z_dim", default=4))
        for shape in ((1, z, _H, _W), (1, z, _F, _H, _W)):
            yield "a picture decoded from latents", lambda s=shape: model.decode(torch.zeros(s, device="meta", dtype=dtype))
        return
    if "ocoder" in type(model).__name__:  # a spectrogram in, a waveform out
        c = _int(_first(cfg, "in_channels", default=128))
        for shape in ((1, 2, _W, c // 2), (1, _W, c), (1, c, _W)):  # stereo first: LTX-2 hears two channels
            yield "a spectrogram", lambda s=shape: model(torch.zeros(s, device="meta", dtype=dtype))
        return

    def run(picture, grid, control):
        kwargs = _arguments(model, cfg, picture, grid, seq_len, control, dtype)
        if control == "meta":
            return model(**kwargs)
        with _RepeatByCount(), _MetaWins():
            return model(**kwargs)

    for control in ("meta", "cpu"):
        for name, picture, grid in _layouts(cfg, dtype):
            yield name, lambda a=(picture, grid, control): run(*a)
