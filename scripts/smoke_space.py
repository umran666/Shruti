"""Verify public access; optionally spend caller quota on two short native GPU turns."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from huggingface_hub import HfApi, get_token

# Support both direct script execution and importing it for local verification.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_core import MODEL_ID, MODEL_REVISION  # noqa: E402

REPO = "Umranz/Shruti-Soft-Chat"
ORIGIN = "https://umranz-shruti-soft-chat.hf.space"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Run two short GPU turns.")
    args = parser.parse_args()
    # Explicitly bypass any locally cached token when proving public access.
    api = HfApi(token=False)
    info = api.space_info(REPO)
    runtime = api.get_space_runtime(REPO)
    if (info.private is not False or runtime.requested_hardware != "zero-a10g"
            or runtime.hardware not in (None, "zero-a10g")):
        raise RuntimeError("The Space must remain public and configured for ZeroGPU.")
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo": REPO, "private": info.private, "commit": info.sha,
        "stage": runtime.stage, "requested_hardware": runtime.requested_hardware,
    }
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        anonymous = client.get(ORIGIN + "/health")
        report["anonymous_health_status"] = anonymous.status_code
        anonymous.raise_for_status()
        if anonymous.status_code != 200:
            raise RuntimeError("Anonymous /health must return HTTP 200.")
        report["health"] = anonymous.json()
    if report["health"].get("model_loaded") is not True:
        raise RuntimeError("The model is not loaded.")
    if (report["health"].get("model") != MODEL_ID
            or report["health"].get("revision") != MODEL_REVISION):
        raise RuntimeError("The loaded model does not match the pinned Shruti checkpoint.")

    if args.generate:
        from gradio_client import Client
        # Use the caller's existing login for their quota if present; public
        # readiness above never needs a token and no token enters page JavaScript.
        client = Client(REPO, token=get_token(), verbose=False)
        history = []
        results = []
        prompts = [
            "Remember the codeword marigold. Reply only: noted.",
            "What codeword did I give you? Reply with just that word.",
        ]
        for message in prompts:
            start = time.monotonic()
            first = None
            reply = ""
            job = client.submit(message=message, user_name="Pilot", history=history,
                                api_name="/chat")
            try:
                for output in job:
                    if isinstance(output, (list, tuple)) and len(output) == 1:
                        output = output[0]
                    if not isinstance(output, str):
                        raise RuntimeError("Unexpected native reply type.")
                    reply = output
                    if reply.strip() and first is None:
                        first = time.monotonic() - start
                job.result(timeout=90)
            finally:
                if not job.done():
                    job.cancel()
            if not reply.strip():
                raise RuntimeError("Native inference returned no text.")
            results.append({"reply": reply, "first_text_seconds": first,
                            "total_seconds": time.monotonic() - start})
            history.extend([{"role": "user", "content": message},
                            {"role": "assistant", "content": reply}])
        report["native_gpu_turns"] = results
        report["two_turn_memory_passed"] = "marigold" in results[-1]["reply"].lower()
        print(json.dumps(report, ensure_ascii=False))
        if not report["two_turn_memory_passed"]:
            raise RuntimeError("The second reply did not recall the codeword.")
    else:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
