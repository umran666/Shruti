"""Exercise real frontend assets with synthetic replies; no model or visitor writes."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        for width, height in [(1280, 800), (390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height})

            def assets(route):
                path = route.request.url.split("?", 1)[0].removeprefix("http://shruti.test")
                if path == "/api/visitors":
                    route.fulfill(json={"visitors": 123})  # Synthetic fixture only.
                elif path == "/":
                    route.fulfill(path=ROOT / "static/index.html", content_type="text/html")
                elif path.startswith("/static/"):
                    route.fulfill(path=ROOT / path.lstrip("/"))
                else:
                    route.abort()

            page.route("**/*", lambda route: assets(route) if route.request.url.startswith(
                "http://shruti.test") else route.abort())
            page.goto("http://shruti.test", wait_until="load")
            page.evaluate("state.userName = 'Layout test'; goToScreen('chat', true)")
            page.add_style_tag(content="*,*::before,*::after {animation:none!important;transition:none!important}")
            samples = [
                "A long companion reply with many words and sentences. " * 180,
                "\n".join(f"Line {i}: I'm listening and glad you told me." for i in range(65)),
                "long_unbroken_text_" * 160,
            ]
            for sample in samples:
                page.evaluate("text => addMessage(text, 'assistant')", sample)
            page.evaluate("addMessage('x'.repeat(500), 'user')")
            page.wait_for_timeout(500)
            geometry = page.evaluate("""() => {
                const chat = document.getElementById('chat-messages');
                const bounds = chat.getBoundingClientRect();
                const bubbles = [...chat.querySelectorAll('.message-bubble')].map(b => {
                    const r = b.getBoundingClientRect();
                    const range = document.createRange(); range.selectNodeContents(b);
                    const radius = Math.min(parseFloat(getComputedStyle(b).borderRadius), r.width/2, r.height/2);
                    function inside(x, y) {
                        const dx = Math.max(radius-x, 0, x-(r.width-radius));
                        const dy = Math.max(radius-y, 0, y-(r.height-radius));
                        return dx*dx + dy*dy <= radius*radius + 1;
                    }
                    const textInside = [...range.getClientRects()].every(t =>
                        [[t.left-r.left,t.top-r.top],[t.right-r.left,t.bottom-r.top]].every(([x,y]) => inside(x,y)));
                    const avatar = b.parentElement.querySelector('.bot-avatar-dot')?.getBoundingClientRect();
                    return {textInside, horizontalFit:r.left>=bounds.left && r.right<=bounds.right,
                        noInnerScroll:b.scrollHeight<=b.clientHeight+1,
                        avatarAtTop:!avatar || Math.abs(avatar.top-r.top)<1};
                });
                const composer = document.querySelector('.input-section').getBoundingClientRect();
                return {bubbles, transcriptScrolls:chat.scrollHeight>chat.clientHeight,
                    noHorizontalOverflow:chat.scrollWidth<=chat.clientWidth,
                    composerVisible:composer.top>=0 && composer.bottom<=innerHeight};
            }""")
            assert all(all(bubble.values()) for bubble in geometry["bubbles"]), geometry
            assert all(geometry[key] for key in (
                "transcriptScrolls", "noHorizontalOverflow", "composerVisible")), geometry

            # Drive the actual streaming/Stop/reset path, replacing only transport.
            page.evaluate("""() => {
                handleReset(); state.userName='Layout test'; goToScreen('chat', true);
                let wake; const events=[];
                window.layoutJob={
                    cancelled:false, [Symbol.asyncIterator]() {return this},
                    next() {return events.length ? Promise.resolve(events.shift()) : new Promise(r=>wake=r)},
                    push(text) {const e={value:{type:'data',data:[text]},done:false};
                        if(wake){const r=wake;wake=null;r(e)}else events.push(e)},
                    cancel() {this.cancelled=true;return Promise.resolve()},
                    return() {if(wake){wake({done:true});wake=null}return Promise.resolve({done:true})}
                };
                connectModel=async()=>({submit:()=>layoutJob,close(){}});
                void sendMessage('I need someone to listen.');
            }""")
            page.wait_for_function("state.active?.job === layoutJob")
            text = samples[0]
            page.evaluate("text => layoutJob.push(text)", text)
            page.wait_for_function("document.querySelectorAll('.bot-bubble').length === 1")
            page.wait_for_timeout(300)
            assert page.evaluate("chatMessages.scrollHeight-chatMessages.clientHeight-chatMessages.scrollTop < 2")
            page.evaluate("""async () => {
                let text=state.active.reply;
                for(let i=0;i<12;i++) {
                    text+='word '.repeat(20); layoutJob.push(text);
                    await new Promise(resolve=>setTimeout(resolve,10));
                }
            }""")
            page.wait_for_timeout(300)
            assert page.evaluate("state.followOutput && chatMessages.scrollHeight-chatMessages.clientHeight-chatMessages.scrollTop < 2"), "Burst output detached following"
            page.locator("#chat-messages").evaluate("el => el.scrollTop = 0")
            page.wait_for_function("state.followOutput === false")
            for index in range(4):
                text += "\n" + samples[1]
                page.evaluate("text => layoutJob.push(text)", text)
            page.wait_for_timeout(250)
            assert page.evaluate("chatMessages.scrollTop < 2"), "Streaming moved the reader away from old messages"
            page.locator("#chat-messages").evaluate("el => el.scrollTop = el.scrollHeight")
            page.wait_for_function("state.followOutput === true")
            page.evaluate("text => layoutJob.push(text + '\\n' + text)", text)
            page.wait_for_timeout(250)
            assert page.evaluate("chatMessages.scrollHeight-chatMessages.clientHeight-chatMessages.scrollTop < 2")
            page.locator("#stop-btn").click()
            page.wait_for_function("state.active === null && layoutJob.cancelled")
            assert page.evaluate("state.history.length === 2 && state.history[1].content.length > 0")
            page.locator("#menu-reset").click()
            assert page.locator(".message-wrapper").count() == 0
            page.wait_for_function("state.currentScreen === 'welcome'")
            reports.append({"viewport": [width, height], "geometry": geometry,
                            "stream_follow_stop_reset": "passed", "data": "synthetic fixtures"})
            page.close()
        browser.close()
    print(json.dumps(reports))


if __name__ == "__main__":
    main()
