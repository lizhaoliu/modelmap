"""The trending canary's own arithmetic (scripts/canary.py): what counts as
coverage, and the contract between the notes the extractor writes and the
reasons the canary reports — reword a note without updating the canary and
its "why not a full map" table silently turns into "(no note)"."""

import importlib.util
import sys
from pathlib import Path

import pytest

from modelmap import gguf
from modelmap.extract import _degrade_note

_spec = importlib.util.spec_from_file_location(
    "modelmap_canary", Path(__file__).resolve().parents[1] / "scripts" / "canary.py"
)
canary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(canary)


def test_coverage_counts_real_maps_over_everything_mappable():
    # the production sweep that motivated the metric: 3 full, 15 weights, 2 gated
    assert canary.coverage({"full": 3, "weights": 15, "gated": 2}) == pytest.approx(3 / 18)
    # structural is a real map; gated / unsupported / throttled rows say nothing about the extractor
    assert canary.coverage({"full": 6, "structural": 2, "weights": 9, "gated": 3}) == pytest.approx(8 / 17)
    assert canary.coverage({"full": 4, "unsupported": 5, "hub-limited": 1, "FAIL": 2}) == 1.0
    # nothing mappable in the sample: no number, rather than a misleading 0% or 100%
    assert canary.coverage({"gated": 4, "unsupported": 1}) is None
    assert canary.coverage({}) is None


def test_reasons_follow_the_notes_the_extractor_writes():
    unknown = _degrade_note(ValueError(
        "The checkpoint you are trying to load has model type `qwen9` but Transformers does not "
        "recognize this architecture. You can update Transformers with the command …"
    ))
    assert canary.reason([unknown]) == "unknown model type `qwen9`"
    assert canary.reason([_degrade_note(ValueError("requires trust_remote_code=True"))]) == "custom code (trust_remote_code)"
    assert canary.reason([_degrade_note(OSError("org/model does not appear to have a file named config.json"))]) == (
        "no transformers config"
    )
    # extract.py prefixes these two itself
    assert canary.reason(["could not instantiate architecture: KeyError: 'vision_config'"]) == "could not instantiate"
    assert canary.reason(["traced forward faulted after 12 steps: RuntimeError: shape mismatch"]) == "trace faulted"


def test_reasons_name_an_unmapped_gguf_architecture():
    with pytest.raises(gguf.GGUFError) as e:
        gguf.config_from_header(gguf.GGUFHeader(version=3, kv={"general.architecture": "qwen4exp"}, tensors=[]))
    assert canary.reason([f"{e.value} — weights view from the GGUF tensor table"]) == "GGUF architecture `qwen4exp`"


def test_a_base_model_that_disagrees_is_not_blamed_on_the_architecture():
    """Four Muse-Glimmer rows read "GGUF architecture `muse-glimmer`", as if
    upstream had to add it. The base was mapped in full; the bug was here."""
    unmapped = "no config mapping for GGUF architecture 'muse-glimmer' — weights view from the GGUF tensor table"
    said = "the model card names org/Base-30B as the model quantized here, but "
    assert canary.reason([said + "the file does not match it (26.51B parameters vs 27.85B in the file)", unmapped]) == (
        "OURS? built from `org/Base-30B`, disagrees with the file"
    )
    assert canary.reason([said + "it could not be built (AutoModel: AssertionError)", unmapped]) == (
        "OURS? base `org/Base-30B` could not be built"
    )
    # a base nobody may read is not
    assert canary.reason([said + "its config could not be used (gated)", unmapped]) == "GGUF architecture `muse-glimmer`"


def test_a_gguf_that_names_no_architecture_has_a_reason_too():
    # a later shard of a split model, picked on its own: the header is all tensors
    with pytest.raises(gguf.GGUFError) as e:
        gguf.config_from_header(gguf.GGUFHeader(version=3, kv={"split.no": 1, "split.count": 2}, tensors=[]))
    assert canary.reason([f"{e.value} — weights view from the GGUF tensor table"]) == "GGUF without an architecture"


def test_a_fallback_nobody_taught_the_canary_is_quoted_not_blank():
    # the row that prompted this read "(no note)" in the weekly report
    odd = "the tensor table is encrypted — weights view from what the header lists, which is very little indeed, as it turns out"
    said = canary.explain(["Q4_K_M: 2 shards", odd])
    assert said.startswith("unrecognized: the tensor table is encrypted — weights view") and len(said) < 100
    # a recognized note still wins, and notes that announce no fallback stay out of it
    assert canary.explain([odd, "repo requires trust_remote_code; refused — weights view only"]) == "custom code (trust_remote_code)"
    assert canary.explain(["vision tower traced with a shallow CPU twin"]) == ""
    assert canary.explain(None) == ""


def test_first_recognized_note_wins_and_unknown_notes_stay_quiet():
    notes = ["UD-Q4_K_XL: 2 shards", "repo requires trust_remote_code; refused — weights view only", "traced forward faulted after 3 steps"]
    assert canary.reason(notes) == "custom code (trust_remote_code)"
    assert canary.reason(["vision tower traced with a shallow CPU twin"]) == ""
    assert canary.reason([]) == "" and canary.reason(None) == ""


def _run(monkeypatch, tmp_path, answers: dict, argv: list[str]) -> tuple[int, dict]:
    """Run the canary's main() against canned Hub/server answers."""
    import json

    def fake_get(url, timeout=240.0):
        if "huggingface.co/api/models" in url:
            return 200, [{"id": m} for m in answers]
        if url.endswith("/api/health"):
            return 200, {"ok": True, "extractor": {"modelmap": "9.9.9", "transformers": "5.26.0"}}
        if "/api/graph/" in url:
            return 200, {"nodes": [{"id": "model"}]}
        mid = url.split("/api/summary/", 1)[1]
        from urllib.parse import unquote

        return answers[unquote(mid)]

    monkeypatch.setattr(canary, "_get", fake_get)
    monkeypatch.setattr(canary.time, "sleep", lambda s: None)
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["canary.py", "--limit", str(len(answers)), "--json", str(out), *argv])
    code = 0
    try:
        canary.main()
    except SystemExit as e:
        code = int(e.code or 0)
    return code, json.loads(out.read_text()) if out.exists() else {}


_FULL = (200, {"fidelity": "full", "params_total": 8.19e9, "notes": []})
_FALLBACK = (200, {"fidelity": "weights", "params_total": 2.7e10, "notes": [
    "model type `inkling2` isn't in transformers 5.26.0 — either brand-new, or loadable only through the vendor's own code — weights view only",
]})
_GATED = (403, {"detail": "'x/y' is a gated repo — accept its terms"})


def test_a_quiet_fallback_day_is_a_red_run_only_below_the_floor(monkeypatch, tmp_path, capsys):
    answers = {"a/full": _FULL, "b/weights": _FALLBACK, "c/weights": _FALLBACK, "d/weights": _FALLBACK, "e/gated": _GATED}
    # no floor asked for: fallbacks alone never fail the run
    code, report = _run(monkeypatch, tmp_path, answers, [])
    assert code == 0
    assert report["coverage"] == pytest.approx(0.25)
    assert report["counts"] == {"full": 1, "weights": 3, "gated": 1}
    assert report["why"] == {"unknown model type `inkling2`": 3}
    assert report["extractor"]["transformers"] == "5.26.0"
    # at the floor passes; under it exits 2 and says which transformers to look at
    assert _run(monkeypatch, tmp_path, answers, ["--min-coverage", "0.25"])[0] == 0
    capsys.readouterr()
    assert _run(monkeypatch, tmp_path, answers, ["--min-coverage", "0.5"])[0] == 2
    assert "transformers" in capsys.readouterr().err


def test_a_broken_row_outranks_the_coverage_floor(monkeypatch, tmp_path):
    answers = {"a/full": _FULL, "b/boom": (500, {"detail": "Internal Server Error"})}
    code, report = _run(monkeypatch, tmp_path, answers, ["--min-coverage", "0.9"])
    assert code == 1
    assert report["counts"] == {"full": 1, "FAIL": 1}


def test_hub_throttling_is_waited_out_once_and_never_fails_the_run(monkeypatch, tmp_path):
    throttled = (503, {"detail": "the Hugging Face Hub is rate-limiting this server's requests right now (shared IP); try again in about 45 s"})
    code, report = _run(monkeypatch, tmp_path, {"a/full": _FULL, "b/slow": throttled}, ["--min-coverage", "0.5"])
    assert code == 0
    assert report["counts"] == {"full": 1, "hub-limited": 1}
    assert report["coverage"] == 1.0


def test_a_map_only_python_can_read_is_a_failure(monkeypatch):
    """A bare Infinity: the summary said "structural", every browser refused the map."""
    with pytest.raises(ValueError):
        canary.parse('{"time_step_limit":[0.0,Infinity]}')
    answers = {"summary": (200, {"fidelity": "structural", "params_total": 31.6e9, "notes": []}), "graph": (0, None)}
    monkeypatch.setattr(canary, "_get", lambda url, **k: answers["graph" if "/api/graph/" in url else "summary"])
    assert canary.probe("https://x", "nvidia/N")[0] == "FAIL"
    answers["graph"] = (200, {"nodes": [{"id": "model"}]})
    assert canary.probe("https://x", "nvidia/N")[0] == "structural"
