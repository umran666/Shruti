"""Adversarially probe live capability-gated security and path traversal boundaries."""

import json
import sys

import httpx

ORIGIN = "https://umranz-shruti-soft-chat.hf.space"
IMAGE_ID = "1bca53f6c2e5483ba0b408c694c3c0b7"
VALID_TOKEN = "XNr_ElThg1AFTgJc8Xb0GxeHLwBsoaJ5wCp0mqIIvNQ"

TESTS = [
    {
        "name": "1. Authorized Capability Token Access",
        "path": f"/api/image/view/{IMAGE_ID}?token={VALID_TOKEN}",
        "expected_status": [200],
        "description": "Valid image_id + valid capability token must return 200 with webp image",
    },
    {
        "name": "2. Missing Token (Strict Capability Gate)",
        "path": f"/api/image/view/{IMAGE_ID}",
        "expected_status": [403, 404],
        "description": "Valid image_id with NO token must be rejected with 403 or 404",
    },
    {
        "name": "3. Empty Token",
        "path": f"/api/image/view/{IMAGE_ID}?token=",
        "expected_status": [403, 404],
        "description": "Valid image_id with empty token must be rejected with 403 or 404",
    },
    {
        "name": "4. Tampered / Forged Token",
        "path": f"/api/image/view/{IMAGE_ID}?token=invalid_forged_token",
        "expected_status": [403, 404],
        "description": "Valid image_id with forged token must be rejected with 403 or 404",
    },
    {
        "name": "5. Non-existent Image ID with Token",
        "path": f"/api/image/view/00000000000000000000000000000000?token={VALID_TOKEN}",
        "expected_status": [403, 404],
        "description": "Non-existent image_id with valid token must be rejected with 403 or 404",
    },
    {
        "name": "6. Path Traversal: /api/image/view/..%2f..%2fserver.py",
        "path": f"/api/image/view/..%2f..%2fserver.py?token={VALID_TOKEN}",
        "expected_status": [400, 403, 404],
        "description": "Path traversal attempt on /api/image/view/ must not expose server.py",
    },
    {
        "name": "7. Path Traversal: /api/image/view/..%5c..%5cserver.py",
        "path": f"/api/image/view/..%5c..%5cserver.py?token={VALID_TOKEN}",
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


def run_tests():
    results = []
    all_passed = True
    with httpx.Client(base_url=ORIGIN, timeout=15, follow_redirects=False) as client:
        for t in TESTS:
            try:
                resp = client.get(t["path"])
                status = resp.status_code
                passed = status in t["expected_status"]
                # Additional sanity check: if status is 200, ensure it is not leaking sensitive source code
                if "server.py" in t["path"] and status == 200:
                    passed = False
                if not passed:
                    all_passed = False

                body_snip = resp.text[:120].strip() if status != 200 else f"BINARY/TEXT ({len(resp.content)} bytes, {resp.headers.get('content-type')})"
                results.append({
                    "test": t["name"],
                    "path": t["path"],
                    "expected_status": t["expected_status"],
                    "actual_status": status,
                    "passed": passed,
                    "response_snippet": body_snip,
                })
            except Exception as exc:
                all_passed = False
                results.append({
                    "test": t["name"],
                    "path": t["path"],
                    "expected_status": t["expected_status"],
                    "error": str(exc),
                    "passed": False,
                })

    report = {
        "all_passed": all_passed,
        "total_tests": len(TESTS),
        "passed_tests": sum(1 for r in results if r.get("passed")),
        "failed_tests": sum(1 for r in results if not r.get("passed")),
        "test_results": results,
    }
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(run_tests())
