"""M2 acceptance: landing → load gpt2 → expand stack → inspect → deep link → search."""
from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    _ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    _ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = _ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    page.goto(BASE, wait_until="networkidle")
    check("landing renders wordmark", page.locator(".mm-wordmark").count() == 1)
    page.wait_for_selector(".mm-card", timeout=20000)
    check("landing has gallery cards", page.locator(".mm-card").count() >= 5)
    check("dark theme by default", page.evaluate("document.documentElement.dataset.theme") == "dark")

    page.locator(".mm-card-main", has_text="openai-community/gpt2").click()
    page.wait_for_selector(".react-flow__node", timeout=60000)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(800)
    n_nodes = page.locator(".react-flow__node").count()
    check("graph renders nodes", n_nodes >= 6, f"{n_nodes} nodes")
    check("url updated", "/m/openai-community/gpt2" in page.url, page.url)
    check("stack badge ×12 visible", page.locator(".mm-badge", has_text="×12").count() == 1)
    check("fidelity full (in the model chip title; the chip only shows when degraded)", "fidelity full" in (page.locator(".mm-model-chip").get_attribute("title") or "") and page.locator(".mm-fidelity").count() == 0)
    page.screenshot(path=f"{SHOTS}/explore-1-default.png")

    # the first view already answers "what is inside a block": the ×12 stack
    # is open onto its representative, attention and MLP on screen
    check("first view opens one block of the stack",
          page.locator(".react-flow__node[data-id='transformer.h.0.attn']").count() == 1
          and page.locator(".react-flow__node[data-id='transformer.h.0.mlp']").count() == 1, f"{n_nodes} nodes")
    check("'1 of 12' marker shown", page.locator(".mm-badge", has_text="1 of 12").count() >= 1)
    check("first view stays a glance", n_nodes <= 20, f"{n_nodes} nodes")
    check("nodes carry their parameter share", page.locator(".react-flow__node .mm-share").count() >= 3)
    # collapse the stack from its header, then open it again from the ×12 badge
    page.locator(".react-flow__node[data-id='transformer.h'] .mm-container-head .mm-chevron").click()
    page.wait_for_timeout(900)
    n_closed = page.locator(".react-flow__node").count()
    check("stack collapses", n_closed < n_nodes, f"{n_nodes} → {n_closed}")
    page.locator(".mm-badge", has_text="×12").click()
    page.wait_for_timeout(900)
    n_after = page.locator(".react-flow__node").count()
    check("stack expands", n_after > n_closed, f"{n_closed} → {n_after}")
    page.keyboard.press("0")
    page.wait_for_timeout(600)
    page.screenshot(path=f"{SHOTS}/explore-2-expanded.png")

    page.locator(".react-flow__node", has_text="ln_1").first.click()
    page.wait_for_timeout(300)
    insp = page.locator(".mm-inspector").inner_text()
    check("inspector shows path", "transformer.h.0.ln_1" in insp)
    check("inspector shows params share", "of model" in insp)
    check("inspector shows labeled I/O shapes", "input" in insp and "768 hidden" in insp)
    check("inspector shows module attrs + source link", "eps" in insp and page.locator(".mm-src a").count() == 1)
    check("url carries selection", "sel=" in page.url, page.url)
    check("breadcrumb shows path", "ln_1" in page.locator(".mm-crumbs").inner_text())

    page.goto(f"{BASE}/m/openai-community/gpt2?sel=transformer.wte", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=60000)
    page.wait_for_timeout(600)
    insp = page.locator(".mm-inspector").inner_text()
    check("deep link restores selection", "wte" in insp and "embedding" in insp)

    page.locator(".mm-search input").first.fill("qwen3")
    page.wait_for_selector(".mm-search-results li", timeout=15000)
    check("search returns hits", page.locator(".mm-search-results li").count() >= 3)
    page.keyboard.press("Escape")

    page.evaluate("document.documentElement.dataset.theme = 'dark'")
    page.wait_for_timeout(300)
    page.screenshot(path=f"{SHOTS}/explore-3-dark.png")

    check("no page JS errors", not errors, "; ".join(errors[:3]))
    browser.close()

finish()
