"""§31 acceptance: the panel opens with the two questions people arrive with —
how does it work, can I run it — and answers them without a detour, on a
desktop and on a phone."""
from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

OVERLAP = """(sel) => {
  const [a, b] = sel.map((q) => document.querySelector(q).getBoundingClientRect())
  return Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left)) * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top))
}"""
SEEN = """(q) => { const r = document.querySelector(q).getBoundingClientRect()
  return !!document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2)?.closest(q) }"""


def model(page, repo, q=""):
    page.goto(f"{BASE}/m/{repo}{q}", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=90000)
    page.wait_for_timeout(400)


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 1280, "height": 800})
    ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    verdict = page.locator(".mm-answer-verdict")
    hardware = page.locator(".mm-answer-hw select")

    # ---- first visit: no hardware is assumed, but the size is already there
    model(page, "Qwen/Qwen3-8B")
    story = page.inner_text(".mm-answer")
    check("says how it works in words", "36 layers of the same design" in story and "(attention)" in story, story[:200])
    check("asks for the hardware instead of assuming one", hardware.input_value() == "")
    check("says what it takes before anything is picked", "18 GB as published" in verdict.inner_text(), verdict.inner_text())

    # ---- a card that is too small: what is wrong, and the way out
    hardware.select_option("T4 16GB")
    check("says it is too big as published", "Too big as published" in verdict.inner_text(), verdict.inner_text())
    check("and finds the precision that fits", "Fits at int8" in verdict.inner_text(), verdict.inner_text())
    check("context stops at what the model was made for", "full 40,960-token context" in verdict.inner_text(), verdict.inner_text())
    page.locator(".mm-answer-switch").click()
    page.wait_for_selector(".mm-vrambar")
    page.wait_for_timeout(500)
    check("one click puts it on the map", "lens=vram" in page.url and "w=int8" in page.url and "gpu=T4" in page.url, page.url)
    check("the map agrees with the answer", "fits on 1× T4" in page.inner_text(".mm-vram-fit"), page.inner_text(".mm-vram-fit"))
    check("the strip leaves the module finder alone", page.evaluate(OVERLAP, [".mm-finder", ".mm-vrambar"]) == 0)
    check("the graph is framed below the strip", page.evaluate(OVERLAP, [".react-flow__node", ".mm-vrambar"]) == 0)
    page.screenshot(path=f"{SHOTS}/answer-1-switch.png")
    page.select_option("select[aria-label='weight precision']", "stored")
    page.locator(".mm-vram-switch").click()
    check("the strip offers the same way out", page.input_value("select[aria-label='weight precision']") == "int8")
    page.locator(".mm-vram-close").click()
    check("the strip closes from the strip", page.locator(".mm-vrambar").count() == 0 and "lens=" not in page.url, page.url)

    # ---- the planner is not covered by what floats on the map
    page.locator(".mm-btn-plan").click()
    page.locator(".mm-vram-more").click()
    page.wait_for_selector(".mm-plan-verdict")
    check("planner verdict is visible", page.evaluate(SEEN, ".mm-plan-verdict"))
    page.keyboard.press("Escape")
    check("Escape folds the planner, not the settings", page.locator(".mm-planner").count() == 0 and page.locator(".mm-vrambar").count() == 1)

    # ---- the choice is remembered; far too big gets a count, or a bigger Mac
    model(page, "deepseek-ai/DeepSeek-V3.1")
    check("hardware is remembered across models", hardware.input_value() == "T4 16GB", hardware.input_value())
    hardware.select_option("RTX 4090 24GB")
    check("too big for one: says how many", "16× RTX 4090 would do it at int4" in verdict.inner_text(), verdict.inner_text())
    hardware.select_option("Mac 64GB")
    check("Macs get a bigger Mac, not a pile of them", "Mac 512GB" in verdict.inner_text() and "×" not in verdict.inner_text(), verdict.inner_text())
    page.locator(".mm-btn-plan").click()
    page.locator(".mm-vram-more").click()
    page.wait_for_selector(".mm-planner code")
    check("the CLI command names no device the CLI lacks", "--gpu-memory 48" in page.inner_text(".mm-planner code") and '--gpu "' not in page.inner_text(".mm-planner code"), page.inner_text(".mm-planner code"))
    page.keyboard.press("Escape")

    # ---- watch it run
    model(page, "Qwen/Qwen3-8B")
    page.locator(".mm-answer-watch").click()
    page.wait_for_selector(".mm-hud", timeout=5000)
    check("the replay starts from the answer", "mode=flow" in page.url, page.url)
    ctx.close()

    # ---- phone: the same two answers, one tap away
    ctx = b.new_context(**p.devices["iPhone 13"])
    ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    model(page, "Qwen/Qwen3-8B")
    check("phone: the closed sheet says what is in it", "can I run it?" in page.inner_text(".mm-sheet-handle"))
    page.locator(".mm-sheet-handle").tap()
    page.wait_for_timeout(400)
    page.locator(".mm-answer-hw select").select_option("T4 16GB")
    page.screenshot(path=f"{SHOTS}/answer-2-phone.png")
    page.locator(".mm-answer-switch").tap()
    page.wait_for_selector(".mm-vrambar")
    page.wait_for_timeout(800)
    check("phone: the sheet steps aside for the map", page.locator(".mm-sheet.is-open").count() == 0)
    check("phone: the strip fits the screen", page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"))
    check("phone: the graph is framed below the strip", page.evaluate(OVERLAP, [".react-flow__node", ".mm-vrambar"]) == 0)
    page.screenshot(path=f"{SHOTS}/answer-3-phone-map.png")

    check("no page errors", not errors, str(errors)[:300])
    b.close()

finish()
