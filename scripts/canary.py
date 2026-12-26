#!/usr/bin/env python3
"""Trending-coverage canary (design doc §29): can modelmap map what the Hub's
front page is showing people *today*?

Pulls the Hub's trending list, asks the deployed server for each model's
summary, and buckets the outcome:

  full / structural  the real map (config instantiated, maybe traced)
  weights            header-only fallback — degraded but honest
  gated              needs a license click + token; expected, not a failure
  unsupported        no readable format (pickle-only, ONNX…); expected
  FAIL               anything else — a 5xx, a timeout, a masked error

A run with no FAIL rows can still be a bad day: the site answers, but with
the fallback view for most of the front page — which is what happens, quietly,
when the pinned transformers falls behind the architectures people are
shipping. So the canary also reports *coverage* — real maps over everything
mappable (full + structural + weights) — says why each fallback happened, and
with --min-coverage turns a drop below the floor into a red run.

Exit status: 1 on any FAIL row, 2 when coverage is under --min-coverage,
0 otherwise. Stdlib only; needs no token (and sends none).

  python scripts/canary.py [--base https://modelmap.cc] [--limit 20] [--md out.md]
                           [--min-coverage 0.25] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "modelmap-canary"}


def _refuse(word: str):
    raise ValueError(f"{word} is not JSON")


def parse(text: str) -> dict | list:
    """As strictly as a browser: Python alone reads a bare Infinity, which is
    how a map no visitor could open passed for "structural" for a week."""
    return json.loads(text, parse_constant=_refuse)


def _get(url: str, timeout: float = 240.0) -> tuple[int, dict | list | None]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
            return r.status, parse(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, None
    except Exception as e:
        print(f"  !! {url}: {e}", file=sys.stderr)
        return 0, None


def trending(limit: int) -> list[str]:
    st, body = _get(
        "https://huggingface.co/api/models?sort=trendingScore&limit="
        + str(limit + 10) + "&expand[]=trendingScore&expand[]=library_name"
    )
    if st != 200 or not isinstance(body, list):
        sys.exit(f"could not fetch the trending list (HTTP {st})")
    # keep repos of every library — the canary's whole point is seeing how the
    # site handles what's popular, not what it already supports
    return [m["id"] for m in body[:limit]]


# why a model got less than a full map, read off the document's own notes
# (extract.py / gguf.py / trace.py write them); first match wins
_REASONS: list[tuple[re.Pattern, str]] = [
    # a base model was found and ours did not come out like the file: that is a
    # bug on this side until shown otherwise, not an architecture nobody knows
    (re.compile(r"names (\S+) as the model quantized here, but the file does not match it"), "OURS? built from `{0}`, disagrees with the file"),
    (re.compile(r"names (\S+) as the model quantized here, but it could not be built"), "OURS? base `{0}` could not be built"),
    (re.compile(r"no description found matches the file"), "OURS? a config was found, disagrees with the file"),
    (re.compile(r"(\S+) is not on the map, nor in its totals"), "part `{0}` missing"),
    (re.compile(r"model type `([^`]+)` isn't in transformers"), "unknown model type `{0}`"),
    (re.compile(r"requires trust_remote_code"), "custom code (trust_remote_code)"),
    (re.compile(r"no config mapping for GGUF architecture '([^']+)'"), "GGUF architecture `{0}`"),
    (re.compile(r"transformers cannot build a '([^']+)' config"), "GGUF architecture `{0}`"),
    (re.compile(r"GGUF header has no general\.architecture"), "GGUF without an architecture"),
    (re.compile(r"could not instantiate architecture"), "could not instantiate"),
    (re.compile(r"not a transformers-loadable config"), "no transformers config"),
    (re.compile(r"traced forward faulted"), "trace faulted"),
]


def reason(notes: list) -> str:
    """One short phrase for why this isn't a full map ('' when no note says)."""
    for note in notes or []:
        for pat, label in _REASONS:
            m = pat.search(str(note))
            if m:
                return label.format(*m.groups())
    return ""


def explain(notes: list) -> str:
    """reason(), or — rather than nothing — the note that announces the
    fallback, quoted: a "(no note)" row in the weekly report sends its reader
    to the logs, and this sends them to `_REASONS`."""
    said = reason(notes)
    if said:
        return said
    for note in notes or []:
        if "weights view" in str(note):
            text = " ".join(str(note).split())
            return "unrecognized: " + (text if len(text) <= 80 else text[:79] + "…")
    return ""


def probe(base: str, mid: str) -> tuple[str, str, str]:
    """(bucket, detail, why) for one model against the deployed API; `why`
    explains a fallback view and is empty for everything else."""
    for attempt in (0, 1):
        st, body = _get(f"{base}/api/summary/{urllib.parse.quote(mid)}")
        detail = (body or {}).get("detail", "") if isinstance(body, dict) else ""
        if st == 200 and isinstance(body, dict):
            fid = body.get("fidelity", "?")
            # the summary is not what the page draws: open the map itself, too
            st, doc = _get(f"{base}/api/graph/{urllib.parse.quote(mid)}")
            if not (isinstance(doc, dict) and doc.get("nodes")):
                return "FAIL", f"the summary answers, the map does not open (HTTP {st})", ""
            n = body.get("params_total")
            p = f"{n / 1e9:.1f}B" if isinstance(n, (int, float)) and n else "?"
            return fid, f"{p} params", explain(body.get("notes") or []) if fid != "full" else ""
        if st == 403 and "gated" in detail:
            return "gated", detail[:80], ""
        if st == 422 and ("pickle checkpoints" in detail or "nothing modelmap can read" in detail):
            return "unsupported", detail[:80], ""
        # the Hub throttling the server's shared IP is the site being honest,
        # not broken: wait it out once, then report without failing the run
        if st == 503 and "rate-limiting" in detail:
            if attempt == 0:
                m = re.search(r"about (\d+) s", detail)
                time.sleep(min(int(m.group(1)) if m else 60, 240))
                continue
            return "hub-limited", detail[:80], ""
        break
    return "FAIL", f"HTTP {st}: {detail[:120]}", ""


def coverage(counts: dict[str, int]) -> float | None:
    """Real maps over everything that could have been one. Gated, unsupported
    and hub-limited rows say nothing about the extractor and are left out;
    None when nothing was mappable."""
    real = counts.get("full", 0) + counts.get("structural", 0)
    mappable = real + counts.get("weights", 0)
    return real / mappable if mappable else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://modelmap.cc")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--md", help="also write a markdown report (e.g. $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--json", help="also write the rows, counts and coverage as JSON")
    ap.add_argument(
        "--min-coverage", type=float, default=None,
        help="exit 2 when (full + structural) / (full + structural + weights) is below this (0–1)",
    )
    args = ap.parse_args()
    base = args.base.rstrip("/")

    # which transformers the deployment maps with — the first thing to look at
    # when coverage drops (older servers don't report it)
    st, health = _get(f"{base}/api/health", timeout=60)
    extractor = (health or {}).get("extractor") if st == 200 and isinstance(health, dict) else None
    tf = (extractor or {}).get("transformers", "?")

    rows: list[tuple[str, str, str, str]] = []
    for mid in trending(args.limit):
        bucket, detail, why = probe(base, mid)
        rows.append((mid, bucket, detail, why))
        print(f"{bucket:11s} {mid:55s} {detail}{'  ← ' + why if why else ''}")

    counts: dict[str, int] = {}
    for _, b, _, _ in rows:
        counts[b] = counts.get(b, 0) + 1
    summary = "  ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    cov = coverage(counts)
    cov_line = (
        f"coverage {cov:.0%} — {counts.get('full', 0) + counts.get('structural', 0)} real maps of "
        f"{counts.get('full', 0) + counts.get('structural', 0) + counts.get('weights', 0)} mappable"
        if cov is not None else "coverage n/a — nothing mappable in this sample"
    ) + f" (transformers {tf})"
    whys: dict[str, int] = {}
    for _, b, _, why in rows:
        if b in ("weights", "structural"):
            whys[why or "(no note)"] = whys.get(why or "(no note)", 0) + 1
    print(f"\n{len(rows)} trending models — {summary}\n{cov_line}")
    if whys:
        print("why not a full map:")
        for why, n in sorted(whys.items(), key=lambda kv: -kv[1]):
            print(f"  {n:2d}  {why}")

    if args.md:
        icon = {"full": "🟢", "structural": "🟢", "weights": "🟡", "gated": "🔒", "unsupported": "⚪", "hub-limited": "⏳", "FAIL": "🔴"}
        with open(args.md, "a") as f:
            f.write(f"## modelmap trending canary — {args.base}\n\n{summary}\n\n**{cov_line}**\n\n")
            if whys:
                f.write("| why not a full map | models |\n|---|---|\n")
                for why, n in sorted(whys.items(), key=lambda kv: -kv[1]):
                    f.write(f"| {why} | {n} |\n")
                f.write("\n")
            f.write("| model | outcome | detail |\n|---|---|---|\n")
            for mid, b, d, why in rows:
                f.write(
                    f"| [{mid}]({args.base}/m/{urllib.parse.quote(mid)}) | {icon.get(b, '')} {b} | "
                    f"{d}{' — ' + why if why else ''} |\n"
                )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({
                "base": args.base, "extractor": extractor, "counts": counts, "coverage": cov, "why": whys,
                "rows": [{"model": m, "bucket": b, "detail": d, "why": w} for m, b, d, w in rows],
            }, f, indent=1)

    fails = [(m, d) for m, b, d, _ in rows if b == "FAIL"]
    if fails:
        print("\nFAILures:", file=sys.stderr)
        for m, d in fails:
            print(f"  {m}: {d}", file=sys.stderr)
        sys.exit(1)
    if args.min_coverage is not None and cov is not None and cov < args.min_coverage:
        print(
            f"\ncoverage {cov:.0%} is under the {args.min_coverage:.0%} floor — the deployment's transformers "
            f"({tf}) is probably behind the architectures trending today; see the reasons above",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
