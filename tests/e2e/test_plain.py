"""§32 acceptance: a module says what it does before it shows its facts, and
everything about running and costing a model sits behind one button."""
from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, color_by, finish

RESTING = """() => [...document.querySelectorAll('.mm-topbar button, .mm-topbar select, .mm-topbar input')]
  .filter((e) => e.getBoundingClientRect().width > 0).map((e) => (e.innerText || e.placeholder || e.title).trim())"""


def model(page, path):
    page.goto(f"{BASE}/m/{path}", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=90000)
    page.wait_for_timeout(400)


def says(page, path, module):
    model(page, f"{path}?sel={module}")
    page.wait_for_selector(".mm-says", timeout=10000)
    return page.inner_text(".mm-says")


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    # ---- words first
    t = says(page, "Qwen/Qwen3-8B", "model.layers.0.self_attn")
    check("attention: what it does", "looks back at the ones before it" in t, t)
    check("attention: how often, and what that adds up to", "Each of the 36 layers has one" in t and "18%" in t, t)
    top = page.evaluate("document.querySelector('.mm-says').getBoundingClientRect().top < document.querySelector('.mm-inspector .mm-kv').getBoundingClientRect().top")
    check("words come before the facts", top)
    page.screenshot(path=f"{SHOTS}/plain-1-attention.png")
    page.locator(".react-flow__node[data-id='model.layers.0.mlp'] .mm-node").first.click()
    page.wait_for_timeout(200)
    t = page.inner_text(".mm-says")
    check("clicking another module changes the words", "by itself" in t and "4,096 numbers to 12,288" in t, t)
    t = says(page, "google-bert/bert-base-uncased", "bert.encoder.layer.0.attention")
    check("a model that reads everything at once is not said to look back", "all the others" in t, t)
    t = says(page, "deepseek-ai/DeepSeek-V3.1", "model.layers.3.mlp")
    check("experts: how many there are and how many run", "256 small ones" in t and "goes through 8" in t and "58 of the 61 layers" in t, t)

    # ---- one button, and everything behind it
    model(page, "Qwen/Qwen3-8B")
    bar = page.evaluate(RESTING)
    check("one way to ask about running it", sum("run it" in x for x in bar) == 1 and not any(x in ("fit?", "vram", "kv") for x in bar), str(bar))
    page.locator(".mm-btn-plan").click()
    page.wait_for_selector(".mm-vrambar")
    check("no verdict for hardware nobody named", "takes about 18 GB" in page.inner_text(".mm-vram-fit"), page.inner_text(".mm-vram-fit"))
    page.select_option("select[aria-label='GPU']", "RTX 4090 24GB")
    check("the card in the panel follows", "Fits as published" in page.inner_text(".mm-answer-verdict"))
    for lens, word in (("params", "parameters"), ("compute", "per token"), ("memory", "activations"), ("kv", "KV cache")):
        color_by(page, lens)
        page.wait_for_timeout(150)
        r = page.inner_text(".mm-vram-readout")
        check(f"color by {lens}: still there, and says what it shows", word in r and f"lens={lens}" in page.url, r)
    color_by(page, "vram")
    page.locator(".mm-vram-more").click()
    page.locator(".mm-plan-tabs button", has_text="fine-tune").click()
    check("fine-tuning is still there", "trainable" in page.inner_text(".mm-planner").lower() and "QLoRA" in page.inner_text(".mm-planner"))
    page.screenshot(path=f"{SHOTS}/plain-2-settings.png")
    page.locator(".mm-plan-tabs button", has_text="serve").click()
    page.locator(".mm-plan-grid input[type=number]").first.fill("48")
    check("typed-in memory is called what it is", "48GB GPU" in page.inner_text(".mm-vram-fit"), page.inner_text(".mm-vram-fit"))
    page.locator(".mm-btn-plan").click()
    check("the same button closes it", page.locator(".mm-vrambar").count() == 0)
    page.goto(f"{BASE}/m/Qwen/Qwen3-8B?embed=1&lens=params", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=60000)
    check("an embedded map stays bare", page.locator(".mm-vrambar").count() == 0)
    ctx.close()

    # ---- phone: words in the sheet, and the far settings are reachable
    ctx = b.new_context(**p.devices["iPhone 13"])
    ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    model(page, "Qwen/Qwen3-8B")
    page.locator(".react-flow__node", has_text="embed_tokens").first.tap()
    page.wait_for_timeout(500)
    check("phone: tapping a module explains it", "looking up its row" in page.inner_text(".mm-sheet .mm-says"))
    page.locator(".mm-sheet-handle").tap()
    page.wait_for_timeout(300)
    page.locator(".react-flow__pane").tap(position={"x": 8, "y": 300})
    page.wait_for_timeout(300)
    page.locator(".mm-sheet-handle").tap()
    page.wait_for_timeout(400)
    page.locator(".mm-answer-foot .mm-link").tap()
    page.wait_for_selector(".mm-vrambar")
    page.wait_for_timeout(500)
    page.locator(".mm-vram-more").tap()
    page.wait_for_timeout(300)
    inside = page.evaluate("(() => { const s = document.querySelector('.mm-vrambar').getBoundingClientRect(), c = document.querySelector('.mm-canvas').getBoundingClientRect(); return s.bottom <= c.bottom + 1 && s.right <= innerWidth + 1 })()")
    check("phone: GPUs & fine-tuning open inside the map", inside and page.locator(".mm-planner").count() == 1)
    page.screenshot(path=f"{SHOTS}/plain-3-phone.png")

    check("no page errors", not errors, str(errors)[:300])
    b.close()

finish()
