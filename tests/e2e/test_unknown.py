"""§36 acceptance: a model whose code nobody here has reads as one path, from
tokens to scores, not as loose boxes. The document is canned: what it stands
for (deepseek-ai/DeepSeek-V4.1-Flash-1214) will be known to transformers one day."""
import json

from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

M = "o/brand-new"


def node(nid, kind, params, weight=None):
    return {"id": nid, "kind": kind, "cls": "?", "parent": nid.rpartition(".")[0] or None, "depth": nid.count(".") + 1, "order": 0,
            "params": params, "dtype": "bf16", "weight_shapes": {"weight": weight} if weight else None, "attrs": None}


designs = [0, 1, 2, 3, 8, 9, 14, 15, 20, 21, 24, 25, 29, 33, 37]
nodes = [node("embed", "embedding", 662e6, [129280, 5120]), node("head", "head", 662e6, [129280, 5120]), node("norm", "norm", 5120, [5120]),
         *(node(f"image_{x}", "module", 5120) for x in ("start", "end", "newline")), node("layers", "container", 747e9),
         *(n for i in designs for n in (node(f"layers.{i}", "module", 13e9), node(f"layers.{i}.attn", "attention", 1e8, [8, 8]))),
         node("vision", "container", 412e6), node("vision.blocks", "container", 411e6), node("aligner", "container", 73e6), node("aligner.w1", "module", 73e6, [8, 8]),
         node("mtp", "container", 14e9), node("mtp.0", "module", 14e9, [8, 8])]
edges = [("embed", "layers"), ("layers", "norm"), ("norm", "head"), ("aligner", "layers"), ("vision", "aligner")]
doc = {
    "schema_version": 5, "model_id": M, "revision": "main", "fidelity": "weights", "architecture": None, "params_total": 763e9, "config": {}, "trace": [],
    "nodes": nodes, "notes": ["model type `new` isn't in transformers"], "path": ["embed", "layers", "norm", "head"],
    "repeats": [{"parent": "layers", "representative": f"layers.{i}", "count": 5, "signature": str(i), "members": [str(j) for j in range(i, i + 5)]} for i in (3, 9, 15)],
    "edges": [{"src": a, "dst": b, "kind": "flow"} for a, b in [*edges, *((f"layers.{a}", f"layers.{b}") for a, b in zip(designs, designs[1:]))]],
}

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    errors: list[str] = []

    def visit(**k):
        ctx = b.new_context(**k)
        ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/api/graph/o/brand-new**", lambda r: r.fulfill(json=doc))
        page.goto(f"{BASE}/m/{M}", wait_until="networkidle")
        page.wait_for_selector(".react-flow__node", timeout=60000)
        page.wait_for_timeout(700)
        return page

    page = visit(viewport={"width": 1470, "height": 950})
    drawn = set(page.evaluate("[...document.querySelectorAll('.react-flow__edge')].map((e) => e.dataset.id)"))
    check("the top level is connected", drawn == {f"{a}→{b}" for a, b in edges}, str(drawn))
    at = {n: page.locator(f".react-flow__node[data-id='{n}']").bounding_box() for n in ("vision", "aligner", "embed", "layers", "norm", "head", "mtp", "image_end")}
    check("it reads left to right", at["embed"]["x"] < at["layers"]["x"] < at["norm"]["x"] < at["head"]["x"] and at["vision"]["x"] < at["aligner"]["x"] < at["layers"]["x"], str(at))
    check("loose boxes come after it", min(at["mtp"]["y"], at["image_end"]["y"]) > max(at["head"]["y"], at["layers"]["y"], at["embed"]["y"]), str(at))
    check("forty layers are one box", page.locator(".react-flow__node").count() == 10 and "×21" not in page.inner_text(".react-flow__node[data-id='mtp']"), str(page.locator(".react-flow__node").count()))
    corner = page.locator(".mm-minimap").bounding_box()
    check("nothing is behind the small map", all(r["y"] + r["height"] <= corner["y"] or r["x"] + r["width"] <= corner["x"] for r in at.values()), str(corner))
    card = page.inner_text(".mm-answer")
    check("the card says the way through", "score for each of the 129,280 tokens" in card and "not how it works inside" in card, card[:300])
    check("the map says where its arrows come from", "names and sizes in the files" in page.inner_text(".mm-partslist"))
    page.screenshot(path=f"{SHOTS}/unknown.png")
    page.locator(".react-flow__node[data-id='layers'] .mm-badge").first.click()
    page.wait_for_timeout(900)
    check("the layers still open", page.locator(".react-flow__node[data-id='layers.14']").count() == 1)

    small = visit(**p.devices["iPhone 13"])
    check("phone: connected too", small.locator(".react-flow__edge").count() == len(edges))
    small.screenshot(path=f"{SHOTS}/unknown_phone.png")
    check("no page errors", not errors, str(errors)[:300])
    b.close()
finish()
