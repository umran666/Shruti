"""Verify the deployed private UI using auth headers, without putting tokens in JavaScript."""

import json
import time
from pathlib import Path

from huggingface_hub import get_token
from playwright.sync_api import sync_playwright

ORIGIN = "https://umranz-shruti-soft-chat.hf.space"
ROOT = Path(__file__).resolve().parents[1]


def main():
    token = get_token()
    if not token:
        raise RuntimeError("Sign in locally before the private browser check.")
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})

        def authenticate(route):
            # Only this exact private origin receives authorization. CDN requests do not.
            headers = dict(route.request.headers)
            headers["authorization"] = f"Bearer {token}"
            route.continue_(headers=headers)

        context.route(ORIGIN + "/**", authenticate)
        page = context.new_page()
        page.goto(ORIGIN, wait_until="domcontentloaded", timeout=90000)
        page.locator("#name-input").fill("Pilot")
        page.locator("#name-input").press("Enter")
        page.locator("#screen-chat").wait_for(state="visible")
        replies = page.locator('[data-role="assistant"]:not([data-kind="welcome"]) .bot-bubble')
        results = []
        for index, message in enumerate([
            "My favourite flower is marigold. Please acknowledge in a short sentence.",
            "Which flower did I mention? Answer with its name.",
        ]):
            started = time.monotonic()
            page.locator("#chat-input").fill(message)
            page.locator("#send-btn").click()
            replies.nth(index).wait_for(state="visible", timeout=120000)
            first_text = time.monotonic() - started
            page.locator("#model-status").filter(has_text="Ready ·").wait_for(timeout=120000)
            results.append({"reply": replies.nth(index).text_content(),
                            "first_text_seconds": first_text,
                            "total_seconds": time.monotonic() - started})
        if "marigold" not in results[-1]["reply"].lower():
            raise RuntimeError("The browser's second turn did not recall the flower.")
        if token in page.content():
            raise RuntimeError("A credential unexpectedly appeared in the page HTML.")
        page.screenshot(path=str(artifacts / "deployed-desktop.png"))
        page.set_viewport_size({"width": 390, "height": 844})
        if page.evaluate("document.documentElement.scrollWidth > innerWidth"):
            raise RuntimeError("The mobile page overflows horizontally.")
        page.screenshot(path=str(artifacts / "deployed-mobile.png"))
        page.locator("#menu-reset").click()
        page.locator("#screen-welcome").wait_for(state="visible")
        if page.locator(".message-wrapper").count():
            raise RuntimeError("New Chat left old messages behind.")
        report = {"private_browser_auth": "Authorization header restricted to Space origin",
                  "browser": "Chrome headless", "two_turn_memory_passed": True,
                  "native_gpu_turns": results, "mobile_overflow": False,
                  "new_chat_cleared": True}
        (artifacts / "browser-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        context.close()
        browser.close()


if __name__ == "__main__":
    main()
