"""Adversarially probe live capability-gated security and path traversal boundaries."""

import json
import os
import sys

import httpx

ORIGIN = os.environ.get("SHRUTI_TEST_ORIGIN", "https://umranz-shruti-soft-chat.hf.space")
IMAGE_ID = os.environ.get("SHRUTI_TEST_IMAGE_ID", "").strip()
VALID_TOKEN = os.environ.get("SHRUTI_TEST_TOKEN", "").strip()


def build_tests(image_id: str, valid_token: str) -> list[dict]:
    """Build live capability-gate and path-traversal probe definitions."""
    token_query = f"?token={valid_token}" if valid_token else ""
    return [
        {
            "name": "1. Authorized Capability Token Access",
            "path": f"/api/image/view/{image_id}?token={valid_token}",
            "expected_status": [200],
            "description": "Valid image_id + valid capability token must return 200 with webp image",
            "requires_image_id": True,
            "requires_token": True,
        },
        {
            "name": "2. Missing Token (Strict Capability Gate)",
            "path": f"/api/image/view/{image_id}",
            "expected_status": [403, 404],
            "description": "Valid image_id with NO token must be rejected with 403 or 404",
            "requires_image_id": True,
        },
        {
            "name": "3. Empty Token",
            "path": f"/api/image/view/{image_id}?token=",
            "expected_status": [403, 404],
            "description": "Valid image_id with empty token must be rejected with 403 or 404",
            "requires_image_id": True,
        },
        {
            "name": "4. Tampered / Forged Token",
            "path": f"/api/image/view/{image_id}?token=invalid_forged_token",
            "expected_status": [403, 404],
            "description": "Valid image_id with forged token must be rejected with 403 or 404",
            "requires_image_id": True,
        },
        {
            "name": "5. Non-existent Image ID with Token",
            "path": f"/api/image/view/00000000000000000000000000000000?token={valid_token}",
            "expected_status": [403, 404],
            "description": "Non-existent image_id with valid token must be rejected with 403 or 404",
            "requires_token": True,
        },
        {
            "name": "6. Path Traversal: /api/image/view/..%2f..%2fserver.py",
            "path": f"/api/image/view/..%2f..%2fserver.py{token_query}",
            "expected_status": [400, 403, 404],
            "description": "Path traversal attempt on /api/image/view/ must not expose server.py",
        },
        {
            "name": "7. Path Traversal: /api/image/view/..%5c..%5cserver.py",
            "path": f"/api/image/view/..%5c..%5cserver.py{token_query}",
            "expected_status": [400, 403, 404],
            "description": "Windows-style traversal attempt on /api/image/view/ must fail",
        },
        {
            "name": "8. Legitimate Static Asset (/static/index.html)",
            "path": "/static/index.html",
            "expected_status": [200],
            "description": "Baseline check: /static/index.html must be accessible",
        },
        {
            "name": "9. Path Traversal: /static/..%2fserver.py",
            "path": "/static/..%2fserver.py",
            "expected_status": [400, 404],
            "description": "Traversal out of /static/ to server.py must fail",
        },
        {
            "name": "10. Path Traversal: /static/%2e%2e%2fserver.py",
            "path": "/static/%2e%2e%2fserver.py",
            "expected_status": [400, 404],
            "description": "Double-encoded traversal out of /static/ must fail",
        },
        {
            "name": "11. Path Traversal: /static/..%2fREADME.md",
            "path": "/static/..%2fREADME.md",
            "expected_status": [400, 404],
            "description": "Traversal out of /static/ to README.md must fail",
        },
        {
            "name": "12. Path Traversal: /static/..%2f.env",
            "path": "/static/..%2f.env",
            "expected_status": [400, 404],
            "description": "Traversal out of /static/ looking for credentials must fail",
        },
        {
            "name": "13. Direct Traversal with raw ../ (StaticFiles)",
            "path": "/static/../server.py",
            "expected_status": [400, 404],
            "description": "Direct dot-dot traversal must be blocked by ASGI / reverse proxy",
        },
    ]


TESTS = build_tests(IMAGE_ID, VALID_TOKEN)


def run_tests():
    tests = build_tests(IMAGE_ID, VALID_TOKEN)
    results = []
    all_passed = True

    if not IMAGE_ID or not VALID_TOKEN:
        missing = [
            name
            for name, val in (
                ("SHRUTI_TEST_IMAGE_ID", IMAGE_ID),
                ("SHRUTI_TEST_TOKEN", VALID_TOKEN),
            )
            if not val
        ]
        print(
            f"Note: {', '.join(missing)} not set; skipping image-ID/token-dependent probes "
            "and running traversal/static probes only.",
            file=sys.stderr,
        )

    with httpx.Client(base_url=ORIGIN, timeout=15, follow_redirects=False) as client:
        for t in tests:
            missing_reqs = []
            if t.get("requires_image_id") and not IMAGE_ID:
                missing_reqs.append("SHRUTI_TEST_IMAGE_ID")
            if t.get("requires_token") and not VALID_TOKEN:
                missing_reqs.append("SHRUTI_TEST_TOKEN")
            if missing_reqs:
                results.append(
                    {
                        "test": t["name"],
                        "path": t["path"],
                        "expected_status": t["expected_status"],
                        "skipped": True,
                        "skip_reason": f"Missing env var(s): {', '.join(missing_reqs)}",
                    }
                )
                continue

            try:
                resp = client.get(t["path"])
                status = resp.status_code
                passed = status in t["expected_status"]
                # Additional sanity check: if status is 200, ensure it is not leaking sensitive source code
                if "server.py" in t["path"] and status == 200:
                    passed = False
                if not passed:
                    all_passed = False

                body_snip = (
                    resp.text[:120].strip()
                    if status != 200
                    else f"BINARY/TEXT ({len(resp.content)} bytes, {resp.headers.get('content-type')})"
                )
                results.append(
                    {
                        "test": t["name"],
                        "path": t["path"],
                        "expected_status": t["expected_status"],
                        "actual_status": status,
                        "passed": passed,
                        "response_snippet": body_snip,
                    }
                )
            except Exception as exc:
                all_passed = False
                results.append(
                    {
                        "test": t["name"],
                        "path": t["path"],
                        "expected_status": t["expected_status"],
                        "error": str(exc),
                        "passed": False,
                    }
                )

    report = {
        "all_passed": all_passed,
        "total_tests": len(tests),
        "passed_tests": sum(1 for r in results if r.get("passed")),
        "failed_tests": sum(1 for r in results if not r.get("skipped") and not r.get("passed")),
        "skipped_tests": sum(1 for r in results if r.get("skipped")),
        "test_results": results,
    }
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(run_tests())
