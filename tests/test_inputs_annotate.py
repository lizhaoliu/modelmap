import torch
from torch import nn

from modelmap.annotate import annotate, register_annotator
from modelmap.inputs import build_dummy_inputs, register_input_builder


class _Cfg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _M(nn.Module):
    main_input_name = "input_ids"


def test_seq2seq_gets_decoder_ids():
    kw, notes, name = build_dummy_inputs(_M(), _Cfg(is_encoder_decoder=True), 7)
    assert name == "text-seq2seq"
    assert set(kw) == {"input_ids", "decoder_input_ids"}
    assert kw["input_ids"].device.type == "meta" and kw["input_ids"].shape == (1, 7)


def test_speech_seq2seq_uses_mel_features():
    m = _M(); m.main_input_name = "input_features"
    kw, _, name = build_dummy_inputs(m, _Cfg(is_encoder_decoder=True, num_mel_bins=80, max_source_positions=1500), 5)
    assert name == "speech-seq2seq"
    assert tuple(kw["input_features"].shape) == (1, 80, 3000)
    assert "decoder_input_ids" in kw


def test_float_inputs_come_in_the_models_own_precision():
    """A checkpoint declared bf16 is built bf16, and a conv will not take
    float32 features: "Input type (float) and bias type (c10::BFloat16)
    should be the same" ended the trace of cohere_asr_v2 at step 0."""
    class Speech(_M):
        main_input_name = "input_features"

        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(80, 8, 3)

    m = Speech().to(torch.bfloat16)
    cfg = _Cfg(is_encoder_decoder=True, num_mel_bins=80, max_source_positions=1500)
    assert build_dummy_inputs(m, cfg, 5)[0]["input_features"].dtype == torch.bfloat16
    assert build_dummy_inputs(Speech(), cfg, 5)[0]["input_features"].dtype == torch.float32
    assert build_dummy_inputs(m, cfg, 5)[0]["decoder_input_ids"].dtype == torch.long

    class Vision(_M):
        main_input_name = "pixel_values"

        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, 8, 16)

    assert build_dummy_inputs(Vision().half(), _Cfg(image_size=32), 5)[0]["pixel_values"].dtype == torch.float16
    # a model with no parameters at all still gets inputs
    bare = _M(); bare.main_input_name = "input_values"
    assert build_dummy_inputs(bare, _Cfg(), 5)[0]["input_values"].dtype == torch.float32


def test_mel_features_take_the_layout_of_the_first_convolution():
    """Whisper opens with a Conv1d over (batch, mel, frames). Conformer-style
    encoders (Parakeet, Cohere ASR) add a channel axis and open with a
    one-channel Conv2d over (batch, frames, mel), and keep their mel count in
    a nested encoder config — fed Whisper's layout, their subsampler handed
    its Linear 96000 features where it takes 4096."""
    class Conformer(_M):
        main_input_name = "input_features"

        def __init__(self):
            super().__init__()
            self.subsample = nn.Sequential(nn.Conv2d(1, 4, 3, 2, 1), nn.Conv2d(4, 4, 3, 2, 1))
            self.linear = nn.Linear(4 * (128 // 4), 16)

        def forward(self, input_features, decoder_input_ids=None):
            h = self.subsample(input_features.unsqueeze(1))  # (B, C, T', F')
            b, c, t, f = h.shape
            return self.linear(h.transpose(1, 2).reshape(b, t, c * f))

    m = Conformer().to(device="meta", dtype=torch.bfloat16)
    cfg = _Cfg(is_encoder_decoder=True, encoder_config=_Cfg(num_mel_bins=128))
    kw, _, name = build_dummy_inputs(m, cfg, 5)
    assert name == "speech-seq2seq" and tuple(kw["input_features"].shape) == (1, 3000, 128)
    assert tuple(m(**kw).shape) == (1, 750, 16)  # and the forward runs
    # encoder-only (CTC) models of the same family get the same layout
    kw, _, name = build_dummy_inputs(m, _Cfg(encoder_config=_Cfg(num_mel_bins=128)), 5)
    assert name == "audio-features" and tuple(kw["input_features"].shape) == (1, 3000, 128)


def test_multimodal_takes_text_path():
    kw, notes, name = build_dummy_inputs(_M(), _Cfg(vision_config=object()), 7)
    assert name == "multimodal-text-path" and set(kw) == {"input_ids"}
    assert any("encoder towers traced separately" in n for n in notes)


def test_custom_builder_wins_when_first():
    @register_input_builder("custom", lambda m, c: getattr(c, "model_type", "") == "zzz", first=True)
    def _b(model, config, seq_len):
        return {"weird": torch.zeros((2, 2), device="meta")}

    kw, _, name = build_dummy_inputs(_M(), _Cfg(model_type="zzz"), 7)
    assert name == "custom" and "weird" in kw


def test_extra_repr_and_source_annotations():
    a = annotate("x", nn.Linear(4, 8, bias=False))
    assert a["in_features"] == "4" and a["out_features"] == "8" and a["bias"] == "False"
    assert a["_src"].startswith("torch/") and "github.com/pytorch/pytorch" in a["_src_url"]
    e = annotate("y", nn.Embedding(100, 16))
    assert e["num_embeddings"] == "100" and e["embedding_dim"] == "16"
    ln = annotate("z", nn.LayerNorm(16, eps=1e-6))
    assert ln["normalized_shape"] == "(16,)" and ln["eps"] == "1e-06"


def test_custom_annotator_merges_and_never_breaks():
    @register_annotator
    def _ok(name, module):
        return {"note": "hi"}

    @register_annotator
    def _boom(name, module):
        raise RuntimeError("annotators must not break extraction")

    assert annotate("q", nn.Identity())["note"] == "hi"
