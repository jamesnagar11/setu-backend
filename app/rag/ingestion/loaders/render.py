from urllib.parse import urlsplit

from playwright.async_api import async_playwright

from .html import extract_html


async def render_tabs(url, fetcher):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", headless=True)
        try:
            context = await browser.new_context(
                service_workers="block", accept_downloads=False
            )

            async def route(req):
                target = req.request.url
                if (
                    req.request.method != "GET"
                    or urlsplit(target).hostname != urlsplit(url).hostname
                ):
                    return await req.abort()
                try:
                    await fetcher.allowed(target)
                    return await req.continue_()
                except Exception:
                    return await req.abort()

            await context.route("**/*", route)
            page = await context.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            title, blocks, links = extract_html(await page.content(), url)
            for select in await page.locator("main select, article select").all():
                for opt in (await select.locator("option").all())[:40]:
                    val = await opt.get_attribute("value")
                    label = (await opt.text_content() or "").strip()
                    if not val:
                        continue
                    await select.select_option(val, timeout=3000)
                    _, extra, newlinks = extract_html(await page.content(), page.url)
                    seen = {b["text"] for b in blocks}
                    blocks.extend(
                        dict(b, path=[label, *b["path"]])
                        for b in extra
                        if b["text"] not in seen
                    )
                    links.extend(newlinks)
            return title, blocks, links
        finally:
            await browser.close()
