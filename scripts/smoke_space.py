"""Verify public access; optionally wait for target commit and run GPU smoke gates."""

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from huggingface_hub import HfApi, get_token

# Support both direct script execution and importing it for local verification.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from chat_core import MODEL_ID, MODEL_REVISION  # noqa: E402

REPO = "Umranz/Shruti-Soft-Chat"
ORIGIN = "https://umranz-shruti-soft-chat.hf.space"
NON_PAUSED_ERROR_STAGES = frozenset({"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"})
TERMINAL_ERROR_STAGES = NON_PAUSED_ERROR_STAGES | {"PAUSED"}
TRANSIENT_HEALTH_STATUSES = frozenset({502, 503, 504})


def _domains_ready(raw_runtime: object) -> bool:
    """Return True unless runtime.raw lists domain stages that are not READY."""
    if not isinstance(raw_runtime, dict):
        return True
    domains = raw_runtime.get("domains")
    if not isinstance(domains, list) or not domains:
        return True
    domain_stages = [d.get("stage") for d in domains if isinstance(d, dict) and "stage" in d]
    if not domain_stages:
        return True
    return all(stage == "READY" for stage in domain_stages)


def wait_for_space_running(
    api,
    repo: str = REPO,
    expected_commit: str | None = None,
    timeout: float = 360.0,
    poll_interval: float = 5.0,
):
    """Poll Space metadata and runtime until expected_commit reaches RUNNING or raise on error/timeout."""
    deadline = time.monotonic() + max(0.0, timeout)
    last_sha = None
    last_runtime_sha = None
    last_stage = None
    while True:
        info = api.space_info(repo)
        runtime = api.get_space_runtime(repo)
        last_sha = getattr(info, "sha", None)
        last_stage = getattr(runtime, "stage", None)
        raw_runtime = getattr(runtime, "raw", None)
        last_runtime_sha = raw_runtime.get("sha") if isinstance(raw_runtime, dict) else None
        info_matches = expected_commit is None or last_sha == expected_commit
        runtime_sha_matches = (
            expected_commit is None
            or last_runtime_sha is None
            or last_runtime_sha == expected_commit
        )
        if info_matches:
            if last_stage == "PAUSED" or (last_stage in NON_PAUSED_ERROR_STAGES and runtime_sha_matches):
                raise RuntimeError(
                    f"Space {repo} entered terminal stage {last_stage} at commit {last_sha} "
                    f"(runtime_sha={last_runtime_sha})."
                )
            if last_stage == "RUNNING" and runtime_sha_matches and _domains_ready(raw_runtime):
                return info, runtime
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Timed out waiting for Space {repo} "
                f"(expected_commit={expected_commit}, current_commit={last_sha}, "
                f"runtime_sha={last_runtime_sha}, stage={last_stage})."
            )
        time.sleep(min(poll_interval, remaining))


def _fetch_health_with_retry(
    client: httpx.Client,
    wait_timeout: float,
    poll_interval: float,
) -> httpx.Response:
    """Fetch /health once when wait_timeout <= 0, or retry transient 502/503/504 and TransportError."""
    url = ORIGIN + "/health"
    if wait_timeout <= 0:
        return client.get(url)
    deadline = time.monotonic() + min(30.0, wait_timeout)
    sleep_step = min(max(poll_interval, 0.0), 2.0)
    while True:
        try:
            resp = client.get(url)
        except httpx.TransportError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(sleep_step, remaining))
            continue
        if resp.status_code in TRANSIENT_HEALTH_STATUSES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return resp
            time.sleep(min(sleep_step, remaining))
            continue
        return resp


def _verify_security_headers(client: httpx.Client) -> dict:
    """Verify Referrer-Policy: no-referrer and /api/image/intent behavior on the live Space."""
    home = client.get(ORIGIN + "/")
    if home.status_code != 200:
        raise RuntimeError(f"GET / returned HTTP {home.status_code} (expected 200).")
    if home.headers.get("referrer-policy", "").lower() != "no-referrer":
        raise RuntimeError("GET / missing Referrer-Policy: no-referrer header.")

    amb_resp = client.post(ORIGIN + "/api/image/intent", json={"message": "photo?", "history": []})
    if amb_resp.status_code != 200:
        raise RuntimeError(f"POST /api/image/intent (ambiguous) returned HTTP {amb_resp.status_code}.")
    if amb_resp.headers.get("referrer-policy", "").lower() != "no-referrer":
        raise RuntimeError("POST /api/image/intent (ambiguous) missing Referrer-Policy: no-referrer header.")
    amb_data = amb_resp.json()
    if amb_data.get("is_explicit") is not False or amb_data.get("intent") != "ambiguous":
        raise RuntimeError(f"Unexpected ambiguous intent payload: {amb_data}")

    exp_resp = client.post(
        ORIGIN + "/api/image/intent",
        json={"message": "Send me a selfie picture of yours on a store", "history": []},
    )
    if exp_resp.status_code != 200:
        raise RuntimeError(f"POST /api/image/intent (explicit) returned HTTP {exp_resp.status_code}.")
    if exp_resp.headers.get("referrer-policy", "").lower() != "no-referrer":
        raise RuntimeError("POST /api/image/intent (explicit) missing Referrer-Policy: no-referrer header.")
    exp_data = exp_resp.json()
    if exp_data.get("is_explicit") is not True:
        raise RuntimeError(f"Unexpected explicit intent payload: {exp_data}")

    return {
        "verified": True,
        "home_status": home.status_code,
        "ambiguous_intent": amb_data.get("intent"),
        "explicit_intent": exp_data.get("intent"),
    }


def _run_chat_smoke(gc_client) -> tuple[list[dict], bool]:
    """Run two-turn codeword recall verification over Gradio /chat."""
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
        job = gc_client.submit(
            message=message,
            user_name="Pilot",
            history=history,
            api_name="/chat",
        )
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
        results.append({
            "reply": reply,
            "first_text_seconds": first,
            "total_seconds": time.monotonic() - start,
        })
        history.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": reply},
        ])
    passed = "marigold" in results[-1]["reply"].lower()
    return results, passed


def _sanitize_image_result(img_result: dict) -> dict:
    """Redact raw capability and cancel tokens from emitted smoke report."""
    sanitized = {}
    for key, value in img_result.items():
        if key in ("token", "cancel_token"):
            sanitized[key] = "[redacted]"
        elif key == "url" and isinstance(value, str) and "/api/image/view/" in value:
            sanitized[key] = value.split("?", 1)[0]
        else:
            sanitized[key] = value
    return sanitized


def _run_image_smoke(gc_client) -> dict:
    """Run /generate_image and verify authorized Bearer image fetch."""
    img_start = time.monotonic()
    test_req_id = str(uuid.uuid4())
    test_sess_id = f"smoke-{uuid.uuid4().hex[:8]}"
    img_job = gc_client.submit(
        scene="wearing a green saree",
        user_name="Pilot",
        request_id=test_req_id,
        is_selfie=True,
        session_id=test_sess_id,
        api_name="/generate_image",
    )
    try:
        img_result = img_job.result(timeout=120)
    finally:
        if not img_job.done():
            img_job.cancel()
    if isinstance(img_result, (list, tuple)) and len(img_result) == 1:
        img_result = img_result[0]
    if not isinstance(img_result, dict):
        raise RuntimeError("Unexpected /generate_image result type.")
    status_val = str(img_result.get("status") or "").strip().lower()
    if status_val in ("cancelled", "failed"):
        raise RuntimeError(f"/generate_image ended in terminal status {img_result.get('status')}.")

    image_id = str(img_result.get("image_id") or "").strip()
    img_token = str(img_result.get("token") or "").strip()
    raw_url = str(img_result.get("url") or "").strip()
    is_private_path = (
        bool(image_id)
        or raw_url.startswith("/api/image/view/")
        or raw_url.startswith(f"{ORIGIN}/api/image/view/")
    )

    if is_private_path:
        if not image_id or not img_token:
            raise RuntimeError("Private /generate_image result missing image_id or capability token.")
        fetch_url = f"{ORIGIN}/api/image/view/{image_id}"
        fetch_headers = {"Authorization": f"Bearer {img_token}"}
    elif raw_url.startswith(("http://", "https://")):
        fetch_url = raw_url
        fetch_headers = {}
    else:
        raise RuntimeError("Image generation result missing image_id/token and fallback URL.")

    with httpx.Client(timeout=30, follow_redirects=False) as http_client:
        view_resp = http_client.get(fetch_url, headers=fetch_headers)
    if view_resp.status_code != 200:
        raise RuntimeError(f"Authorized image view returned HTTP {view_resp.status_code} (expected 200).")
    if is_private_path and view_resp.headers.get("referrer-policy", "").lower() != "no-referrer":
        raise RuntimeError("Authorized image view missing Referrer-Policy: no-referrer header.")
    if len(view_resp.content) <= 1024:
        raise RuntimeError(f"Authorized image view returned insufficient bytes ({len(view_resp.content)}).")

    return {
        "elapsed_seconds": time.monotonic() - img_start,
        "result": _sanitize_image_result(img_result),
        "view_status": view_resp.status_code,
        "view_content_type": view_resp.headers.get("content-type"),
        "view_bytes": len(view_resp.content),
        "referrer_policy": view_resp.headers.get("referrer-policy"),
    }


def _run_cancel_canary() -> dict:
    """Best-effort non-fatal async POST /api/image + cancel canary."""
    req_id = f"canary-{uuid.uuid4().hex[:12]}"
    sess_id = f"smoke-canary-{uuid.uuid4().hex[:8]}"
    try:
        with httpx.Client(timeout=15, follow_redirects=False) as client:
            submit_resp = client.post(
                f"{ORIGIN}/api/image",
                json={
                    "scene": "canary cancel check",
                    "user_name": "Pilot",
                    "request_id": req_id,
                    "session_id": sess_id,
                    "is_selfie": True,
                    "wait": False,
                },
            )
            if submit_resp.status_code != 200:
                return {
                    "status": "warning",
                    "stage": "submit",
                    "http_status": submit_resp.status_code,
                    "detail": submit_resp.text[:200],
                }
            submit_data = submit_resp.json()
            job_id = str(submit_data.get("job_id") or req_id).strip()
            cancel_token = str(submit_data.get("cancel_token") or "").strip()
            if not cancel_token:
                return {
                    "status": "warning",
                    "stage": "submit",
                    "detail": "Async /api/image response omitted cancel_token.",
                }
            cancel_resp = client.post(
                f"{ORIGIN}/api/image/cancel/{job_id}",
                headers={"x-cancel-token": cancel_token},
            )
            cancel_body = {}
            try:
                cancel_body = cancel_resp.json()
            except Exception:
                cancel_body = {}
            if cancel_resp.status_code == 200:
                return {
                    "status": "cancelled",
                    "http_status": 200,
                    "job_status": cancel_body.get("status"),
                }
            return {
                "status": "warning",
                "stage": "cancel",
                "http_status": cancel_resp.status_code,
                "job_status": cancel_body.get("status"),
            }
    except Exception as exc:
        return {"status": "warning", "detail": str(exc)}


def run_smoke(
    generate: bool = False,
    image: bool = False,
    expected_commit: str | None = None,
    wait_timeout: float = 0.0,
    poll_interval: float = 5.0,
    verify_security_headers: bool = False,
    canary_cancel: bool = False,
    token: str | None = None,
) -> dict:
    """Execute Space readiness and optional security, chat, image, and cancel checks."""
    # Explicitly bypass any locally cached token when proving public access.
    api = HfApi(token=False)
    if expected_commit is not None or wait_timeout > 0:
        info, runtime = wait_for_space_running(
            api,
            repo=REPO,
            expected_commit=expected_commit,
            timeout=wait_timeout,
            poll_interval=poll_interval,
        )
    else:
        info = api.space_info(REPO)
        runtime = api.get_space_runtime(REPO)
    if (
        info.private is not False
        or runtime.requested_hardware != "zero-a10g"
        or runtime.hardware not in (None, "zero-a10g")
    ):
        raise RuntimeError("The Space must remain public and configured for ZeroGPU.")
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo": REPO,
        "private": info.private,
        "commit": info.sha,
        "stage": runtime.stage,
        "requested_hardware": runtime.requested_hardware,
    }
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        anonymous = _fetch_health_with_retry(client, wait_timeout=wait_timeout, poll_interval=poll_interval)
        report["anonymous_health_status"] = anonymous.status_code
        anonymous.raise_for_status()
        if anonymous.status_code != 200:
            raise RuntimeError("Anonymous /health must return HTTP 200.")
        report["health"] = anonymous.json()
        if report["health"].get("model_loaded") is not True:
            raise RuntimeError("The model is not loaded.")
        if (
            report["health"].get("model") != MODEL_ID
            or report["health"].get("revision") != MODEL_REVISION
        ):
            raise RuntimeError("The loaded model does not match the pinned Shruti checkpoint.")
        if verify_security_headers:
            report["security_headers"] = _verify_security_headers(client)

    if generate or image:
        from gradio_client import Client

        # Use the caller's existing login for their quota if present; public
        # readiness above never needs a token and no token enters page JavaScript.
        auth_token = (get_token() if token is None else token) or None
        gc_client = Client(REPO, token=auth_token, verbose=False)
        try:
            if generate:
                results, passed = _run_chat_smoke(gc_client)
                report["native_gpu_turns"] = results
                report["two_turn_memory_passed"] = passed
                if not passed:
                    raise RuntimeError("The second reply did not recall the codeword.")
            if image:
                report["image_generation"] = _run_image_smoke(gc_client)
        finally:
            if hasattr(gc_client, "close"):
                gc_client.close()

    if canary_cancel:
        report["cancel_canary"] = _run_cancel_canary()

    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Run two short GPU turns.")
    parser.add_argument("--image", action="store_true", help="Run one on-demand image generation turn.")
    parser.add_argument("--expected-commit", default=None, help="Wait until Space reports this commit SHA.")
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for Space RUNNING stage before running HTTP checks.",
    )
    args = parser.parse_args()
    report = run_smoke(
        generate=args.generate,
        image=args.image,
        expected_commit=args.expected_commit,
        wait_timeout=args.wait_timeout,
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
