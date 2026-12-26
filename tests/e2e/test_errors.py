"""§35 acceptance: a message about something that failed can be closed, leaves
by itself when there is a map to go back to, and never leaves a visitor
without a way on. The search asks the Hub from the visitor's browser."""
import json

from playwright.sync_api import sync_playwright

from _common import BASE, SHOTS, check, finish

HIT = [{"id": "someone/found-by-the-browser", "downloads": 12, "likes": 1, "pipeline_tag": "text-generation"}]

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)

    def visitor(**k):
        ctx = b.new_context(**({"viewport": {"width": 1280, "height": 800}} | k))
        ctx.add_init_script("localStorage.setItem('mm-autoflow-done','1')")
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/api/graph/no-such/**", lambda r: r.fulfill(status=503, content_type="application/json", body=json.dumps({"detail": "the Hub is rate-limiting this server"})))
        return page

    errors: list[str] = []
    page = visitor()
    note = page.locator(".mm-error")

    # ---- a link that fails, with nothing behind it
    page.goto(f"{BASE}/m/no-such/model", wait_until="networkidle")
    note.wait_for()
    check("says what went wrong", "rate-limiting" in note.inner_text() and note.locator(".mm-error-retry").count() == 1)
    check("and leaves a search box to go on with", page.locator(".mm-landing input").first.is_visible())
    page.screenshot(path=f"{SHOTS}/error_landing.png")
    page.locator(".mm-error-close").click()
    check("× closes it", note.count() == 0)
    check("and the address no longer names the failed model", page.url.rstrip("/") == BASE.rstrip("/"), page.url)

    # ---- a search that fails, on top of a map
    page.goto(f"{BASE}/m/Qwen/Qwen3-8B", wait_until="networkidle")
    page.wait_for_selector(".react-flow__node", timeout=60000)

    def fail():
        box = page.locator(".mm-topbar input").first
        box.fill("no-such/other")
        box.press("Enter")
        note.wait_for()

    page.clock.install()
    fail()
    check("the map stays", page.locator(".react-flow__node").count() > 3 and page.url.endswith("/m/Qwen/Qwen3-8B"))
    page.screenshot(path=f"{SHOTS}/error_map.png")
    page.keyboard.press("Escape")
    check("Esc closes it", note.count() == 0)
    fail()
    page.clock.run_for(5000)
    check("it can be read in peace", note.count() == 1)
    page.clock.run_for(8000)
    check("then it leaves by itself", note.count() == 0)
    fail()
    note.hover()
    page.clock.run_for(60000)
    check("but not from under the mouse", note.count() == 1)
    page.mouse.move(5, 700)
    page.clock.run_for(13000)
    check("and does once the mouse is gone", note.count() == 0)

    # ---- phone: the × is big enough for a finger
    small = visitor(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    small.goto(f"{BASE}/m/no-such/model", wait_until="networkidle")
    box = small.locator(".mm-error-close").bounding_box()
    check("phone: × is 44 px", box is not None and min(box["width"], box["height"]) >= 44, str(box))
    small.screenshot(path=f"{SHOTS}/error_phone.png")
    small.locator(".mm-error-close").tap()
    check("phone: and closes", small.locator(".mm-error").count() == 0)

    # ---- comparing
    page.goto(f"{BASE}/compare/no-such/a...no-such/b", wait_until="networkidle")
    note.wait_for()
    page.locator(".mm-error-close").click()
    check("a failed comparison closes to the landing page", page.locator(".mm-landing").count() == 1 and "/compare" not in page.url, page.url)

    # ---- search on a hosted site: from the browser (a name that is not localhost, same server)
    hosted = BASE.replace("127.0.0.1", "modelmap.localhost").replace("//localhost", "//modelmap.localhost")
    page = visitor()
    asked: list[str] = []
    page.on("request", lambda r: asked.append(r.url) if "/api/search" in r.url or "huggingface.co/api" in r.url else None)
    page.route("https://huggingface.co/api/models?**", lambda r: r.fulfill(json=HIT, headers={"access-control-allow-origin": "*"}))
    page.goto(hosted, wait_until="networkidle")
    page.locator(".mm-landing input").first.fill("found")
    page.wait_for_selector(".mm-search-results li")
    check("search asks the Hub from the browser", "someone/found-by-the-browser" in page.inner_text(".mm-search-results") and not any("/api/search" in u for u in asked), str(asked))
    page.unroute("https://huggingface.co/api/models?**")
    page.route("https://huggingface.co/api/models?**", lambda r: r.fulfill(status=429, body="", headers={"access-control-allow-origin": "*"}))
    page.route("**/api/search?**", lambda r: r.fulfill(status=503, json={"detail": "busy"}))
    page.locator(".mm-landing input").first.fill("found again")
    page.wait_for_selector(".mm-search-busy")
    check("and says so when nobody answers", "isn’t answering" in page.inner_text(".mm-search-busy") and any("/api/search" in u for u in asked))
    page.screenshot(path=f"{SHOTS}/search_busy.png")
    check("no page errors", not errors, str(errors)[:300])
    b.close()
finish()
