"""§34 acceptance: a model that makes pictures or video is one connected map,
whichever library its parts come from, and is never spoken of as if it wrote
text. Desktop and phone."""
from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

SPILL = """() => [...document.querySelectorAll('.react-flow__node')].filter((n) => { const t = n.querySelector('.mm-name'); if (!t) return false
  const a = t.getBoundingClientRect(), b = n.getBoundingClientRect(); return a.right > b.right + 1 }).map((n) => n.dataset.id)"""


def model(page, repo, q=""):
    page.goto(f"{BASE}/m/{repo}{q}", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=90000)
    page.wait_for_timeout(500)


def arrows(page) -> set[str]:
    return set(page.evaluate("() => [...document.querySelectorAll('.react-flow__edge')].map((e) => e.dataset.id)"))


def has(ids, a, b) -> bool:
    return any(a in i and b in i and i.index(a) < i.rindex(b) for i in ids)


with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 1500, "height": 900})
    ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    nodes = lambda: page.evaluate("() => [...document.querySelectorAll('.react-flow__node')].map((n) => n.dataset.id)")  # noqa: E731

    # ---- a whole pipeline: text encoder from transformers, the rest from diffusers
    model(page, "Qwen/Qwen-Image-2.1")
    ids, on = arrows(page), nodes()
    check("all parts are on the first screen", {"text_encoder", "transformer", "vae"} <= set(on), str(on[:20]))
    check("and connected, in the order they run", has(ids, "text_encoder", "transformer") and has(ids, "transformer", "vae"), str(sorted(ids))[:300])
    check("one layer is open", "transformer.transformer_blocks.0.attn" in on)
    story = page.inner_text(".mm-answer")
    check("says how it works, start to end", "reads the prompt" in story and "pure noise" in story and "full-size pixels" in story, story[:300])
    check("and speaks of no tokens", "token" not in story.lower(), story[:400])
    check("no title runs out of its box", page.evaluate(SPILL) == [], str(page.evaluate(SPILL)))
    page.screenshot(path=f"{SHOTS}/generator.png")

    page.locator(".mm-answer-hw select").select_option("RTX 4090 24GB")
    verdict = page.inner_text(".mm-answer-verdict")
    check("too big at once, fits when the parts take turns", "Too big as published" in verdict and "take turns" in verdict and "text_encoder" in verdict, verdict)
    page.locator(".mm-btn-plan").click()
    page.wait_for_selector(".mm-vrambar")
    bar = page.inner_text(".mm-vrambar")
    check("the settings ask about memory, not about context", "context" not in bar and "KV" not in bar and "weights" in bar, bar[:300])
    check("and offer only colors that mean something here", page.locator("select[aria-label='color the map by'] option").count() == 2)
    page.locator(".mm-vram-close").click()

    # ---- the panel speaks of what this part does
    page.locator(".react-flow__node[data-id='vae']").click()
    page.wait_for_selector(".mm-says")
    check("a part says what it is for", "full-size picture" in page.inner_text(".mm-says"), page.inner_text(".mm-says"))
    page.keyboard.press("Escape")

    # ---- the replay goes from prompt to pixels
    page.locator(".mm-btn-flow").click()
    page.wait_for_timeout(1200)
    check("the replay starts with the prompt", "Reads the prompt" in page.inner_text("body"))
    page.screenshot(path=f"{SHOTS}/generator_flow.png")
    page.keyboard.press("Escape")

    # ---- a link made for a language model does not break it
    model(page, "Qwen/Qwen-Image-2.1", "?lens=kv&T=4096")
    check("colors it has not are turned off", "lens=kv" not in page.url and page.locator(".mm-vrambar").count() == 0, page.url)

    # ---- one part, quantized, described by a config next to it (the model that was reported)
    model(page, "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized")
    if page.locator(".mm-partslist").count():  # an older cached map: refreshed behind the first answer
        page.wait_for_timeout(9000)
        model(page, "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized")
    ids = arrows(page)
    check("no longer a parts list", page.locator(".mm-partslist").count() == 0)
    check("picture and words go into the layers side by side",
          has(ids, "img_in", "transformer_blocks") and has(ids, "txt_in", "transformer_blocks") and not has(ids, "img_in", "txt_in"), str(sorted(ids))[:300])
    check("says it is one part, and what else it takes", "one part of a picture generator" in page.inner_text(".mm-answer"))
    page.screenshot(path=f"{SHOTS}/generator_gguf.png")

    # ---- a U-Net, and a phone
    model(page, "stabilityai/stable-diffusion-xl-base-1.0")
    check("both text encoders lead to the U-Net", has(arrows(page), "text_encoder_2", "unet") and "U-Net" in page.inner_text(".mm-answer"))
    phone = b.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    phone.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
    small = phone.new_page()
    small.on("pageerror", lambda e: errors.append("phone: " + str(e)))
    model(small, "Qwen/Qwen-Image-2.1")
    wide = small.evaluate("() => document.documentElement.scrollWidth - innerWidth")
    check("fits a phone", wide <= 0 and small.locator(".react-flow__node").count() >= 3, f"{wide}px too wide")
    small.screenshot(path=f"{SHOTS}/generator_phone.png")
    check("no page errors", not errors, str(errors)[:300])
    b.close()
finish()
