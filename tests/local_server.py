"""Local integration fixture. Never included in the Space upload."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import ROOT, create_app  # noqa: E402

fixture_state = {"active": 0, "closed": 0}


def fixture_reply(message: str, user_name: str, history: list[dict[str, str]]):
    fixture_state["active"] += 1
    try:
        if message == "fixture:error":
            raise ValueError("Fixture generation error")
        if message == "fixture:prefill":
            time.sleep(0.5)
        words = (f"Hello {user_name}. Received {message}. Previous turns: {len(history) // 2}.").split()
        if message == "fixture:slow":
            words *= 100
        reply = ""
        for word in words:
            reply += word + " "
            yield reply
            time.sleep(0.1)
    finally:
        fixture_state["active"] -= 1
        fixture_state["closed"] += 1


app = create_app(engine=object(), runner=fixture_reply)


@app.get("/fixture/state")
def state():
    return dict(fixture_state)


app.launch(server_name="127.0.0.1", server_port=7860, share=False,
           run_history=False, ssr_mode=False, blocked_paths=[str(ROOT)])
