"""M3 acceptance: flow-mode replay on gpt2 (controls, HUD, stack counter, reduced motion)."""
from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    _ctx = b.new_context(viewport={"width": 1440, "height": 900})
    _ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = _ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    page.goto(f"{BASE}/m/openai-community/gpt2", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=60000)
    page.wait_for_timeout(600)

    page.locator(".mm-btn-flow").click()
    page.wait_for_selector(".mm-hud", timeout=5000)
    hud = page.locator(".mm-hud").inner_text()
    check("flow starts at wte", "wte" in hud, hud.replace("\n", " · ")[:90])
    check("HUD says it in plain words", "Turns each token into 768 numbers" in hud, hud)
    check("shapes wait until asked for", page.locator(".mm-hud-shapes").count() == 0 and "[1" not in hud)
    page.locator(".mm-flow-detail").click()
    hud = page.locator(".mm-hud").inner_text()
    check("details show labeled trace shapes", "[1 batch × 7 seq]" in hud and "768 hidden" in hud, hud)
    page.locator(".mm-flow-detail").click()
    check("url carries mode=flow", "mode=flow" in page.url)
    page.screenshot(path=f"{SHOTS}/flow-1-start.png")

    t1 = page.evaluate("document.querySelector('.mm-flow-pulse')?.style.transform")
    t2 = t1
    for _ in range(20):  # it waits at a stop for as long as the sentence takes to read
        page.wait_for_timeout(300)
        t2 = page.evaluate("document.querySelector('.mm-flow-pulse')?.style.transform")
        if t2 != t1:
            break
    check("pulse moves while playing", t1 is not None and t1 != t2, f"{t1} → {t2}")

    total = float(page.locator(".mm-flow-scrub").get_attribute("max"))
    check("replay duration ≈ design target", 8 <= total <= 25, f"{total:.1f}s")

    saw_counter = False
    for _ in range(40):
        m = page.locator(".mm-hud-member")
        if m.count() and "/ 12" in m.inner_text():
            saw_counter = True
            break
        page.wait_for_timeout(400)
    check("layer counter during ×12 stack", saw_counter)
    page.screenshot(path=f"{SHOTS}/flow-2-stack.png")

    page.keyboard.press(" ")
    page.wait_for_timeout(200)
    f1 = page.evaluate("document.querySelector('.mm-flow-pulse')?.style.transform")
    page.wait_for_timeout(400)
    f2 = page.evaluate("document.querySelector('.mm-flow-pulse')?.style.transform")
    check("space pauses the pulse", f1 == f2)

    b1 = page.locator(".mm-hud").inner_text()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(150)
    b2 = page.locator(".mm-hud").inner_text()
    check("arrow steps a beat", b1 != b2, f"{b1} → {b2}")

    # a range input only accepts values on its 0.01 step, spelled the way the
    # browser spells them — an arbitrary float ("14.270000000000001") is refused
    page.locator(".mm-flow-scrub").fill(f"{int(total * 100) / 100:.10g}")
    page.wait_for_timeout(250)
    check("scrub to end reaches lm_head", "lm_head" in page.locator(".mm-hud").inner_text())
    spent = page.locator(".mm-flow-spent").count()
    check("spent nodes marked", spent >= 4, f"{spent} spent")

    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    check("esc exits flow mode", page.locator(".mm-hud").count() == 0)
    check("mode param cleared", "mode=flow" not in page.url)

    # Qwen3-8B: design target ~15s, hidden-size narrative, /36 counter, reduced motion
    page.goto(f"{BASE}/m/Qwen/Qwen3-8B?mode=flow", wait_until="networkidle")
    page.wait_for_selector(".mm-hud", timeout=60000)
    total = float(page.locator(".mm-flow-scrub").get_attribute("max"))
    check("Qwen3-8B replay ≈ 15s design target", 9 <= total <= 20, f"{total:.1f}s")
    # what is lit is in sight, on every beat, and the map stays put
    lit = """() => { const n = document.querySelector('.react-flow__node.mm-flow-active'), w = document.querySelector('.mm-flowbar-wrap'), c = document.querySelector('.mm-canvas').getBoundingClientRect();
      if (!n || !w) return null; const r = n.getBoundingClientRect(), b = w.getBoundingClientRect();
      return { id: n.dataset.id, ok: r.top >= c.top - 1 && r.left >= c.left - 1 && r.right <= c.right + 1 && r.bottom <= b.top + 1, view: document.querySelector('.react-flow__viewport').style.transform, layer: document.querySelector('.mm-hud-member')?.innerText ?? '' } }"""
    page.wait_for_timeout(900)
    seen, hidden, views, layers = set(), set(), set(), set()
    for _ in range(60):
        s = page.evaluate(lit)
        if s:
            seen.add(s["id"]); views.add(s["view"]); layers.add(s["layer"])
            if not s["ok"]:
                hidden.add(s["id"])
        if "lm_head" in seen:
            break
        page.wait_for_timeout(250)
    check("replay reaches attention, the stack and the head", {"model.layers.0.self_attn", "model.layers", "lm_head"} <= seen, str(seen))
    check("the lit part is never behind the captions", not hidden, str(hidden))
    check("the camera stays put when the whole map fits", len(views) == 1, str(len(views)))
    check("layer counter / 36", any("/ 36" in x for x in layers), str(layers)[:120])
    # the detail panel takes room: the opened stack still comes into sight in time
    page.locator(".mm-flow-detail").click()
    page.locator(".mm-flow-scrub").fill("8")
    if page.locator(".mm-flow-play").get_attribute("aria-label") == "Play":
        page.locator(".mm-flow-play").click()
    stack = []
    for _ in range(60):
        s = page.evaluate(lit)
        if s and s["id"] == "model.layers":
            stack.append(s["ok"])
        elif stack:
            break
        page.wait_for_timeout(100)
    check("with details on, the counted stack is in sight", len(stack) > 6 and all(stack[-6:]), str(stack))
    page.locator(".mm-flow-detail").click()
    page.locator(".mm-flow-scrub").fill("0")
    if page.locator(".mm-flow-play").get_attribute("aria-label") == "Play":
        page.locator(".mm-flow-play").click()
    page.emulate_media(reduced_motion="reduce")
    page.wait_for_timeout(200)
    vis = page.evaluate("getComputedStyle(document.querySelector('.mm-flow-pulse')).display")
    check("reduced motion hides the pulse", vis == "none", vis)
    h1 = page.locator(".mm-hud").inner_text()
    page.wait_for_timeout(1500)
    page.wait_for_timeout(3500)
    check("stepped narration continues without pulse", h1 != page.locator(".mm-hud").inner_text())

    # vision-language model: the vision tower is traced and replayed first
    page.goto(f"{BASE}/m/Qwen/Qwen2.5-VL-3B-Instruct?sel=model.visual.blocks.0.norm1&mode=flow", wait_until="networkidle")
    page.wait_for_selector(".mm-hud", timeout=120000)
    insp = page.locator(".mm-inspector").inner_text()
    check("VLM vision module has traced I/O", "input" in insp and "vision hidden" in insp)
    check("VLM replay starts in the vision tower", "patch_embed" in page.locator(".mm-hud-name").inner_text())
    check("patch count labeled", "patches" in insp)
    page.screenshot(path=f"{SHOTS}/flow-3-vlm.png")

    check("no page JS errors", not errors, "; ".join(errors[:2]))
    b.close()

finish()
