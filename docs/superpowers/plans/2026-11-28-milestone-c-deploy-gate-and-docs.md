# Milestone C Implementation Plan — Fail-Closed Deploy Gate & Documentation Alignment (#10, #11)

> **For agentic workers:** Use `superpowers:subagent-driven-development` (`self` implementers + `self` reviewers, `Model: "pro"`). Execute Task C1 -> review -> Task C2 -> review -> Whole-Branch Final Review -> live `deploy.py --publish` Gate C.

**Goal:** Make `scripts/deploy.py --publish` fail closed on local checks (`ruff`, `node --test`, `pytest`) and live Space verification (`/health`, `/chat`, `/generate_image` + `Bearer` image view) with automatic rollback on live smoke failure (#10), and rewrite `PROJECT.md` + `VERIFICATION.md` to accurately describe the current hardened `MOSS-Image-SFT` codebase and observed verification state (#11).

**Architecture:** Reuse `scripts/smoke_space.py` via a clean Python entry point (`run_smoke`) inside `scripts/deploy.py` rather than duplicating Hub/HTTP/Gradio logic. Preserve `scripts/smoke_space.py`'s existing anonymous `HfApi(token=False)` `/health` contract (verified by `tests/test_deployment.py` and `tests/test_v3_e2e.py`) while upgrading image verification to use `Authorization: Bearer <token>` and HTTP status enforcement.

---

### Task 1: Fail-Closed Pre-Upload & Live Post-Upload Deploy Gate (#10)

**Files:**
- Modify: `scripts/smoke_space.py`
- Modify: `scripts/deploy.py`
- Modify: `tests/test_deployment.py`

**Requirements:**
1. **Refactor `scripts/smoke_space.py` cleanly without breaking existing tests:**
   - Extract `wait_for_space_running(api, repo=REPO, expected_commit=None, timeout=360.0, poll_interval=5.0)` checking `api.space_info(repo)` and `api.get_space_runtime(repo)` until `(expected_commit is None or info.sha == expected_commit)` and `runtime.stage == "RUNNING"`. Raise `RuntimeError` immediately on terminal error stages (`BUILD_ERROR`, `RUNTIME_ERROR`, `CONFIG_ERROR`, `PAUSED`) or timeout.
   - Extract `run_smoke(generate=False, image=False, expected_commit=None, wait_timeout=0.0, poll_interval=5.0, verify_security_headers=False, canary_cancel=False, token=None) -> dict` called by `main()`:
     - When `expected_commit is not None` or `wait_timeout > 0`, call `wait_for_space_running(...)`.
     - Preserve `api = HfApi(token=False)` and single anonymous `GET {ORIGIN}/health` check inside `with httpx.Client(timeout=30, follow_redirects=False) as client:` (keeps `tests/test_deployment.py` lines 34-83 passing identically when `generate=False, image=False, verify_security_headers=False`).
     - When `verify_security_headers=True`: verify `GET /` (`200`, `Referrer-Policy: no-referrer`) and `POST /api/image/intent` (`"photo?"` -> `is_explicit=False`, `intent="ambiguous"`, `Referrer-Policy: no-referrer`; `"Send me a selfie picture of yours on a store"` -> `is_explicit=True`).
     - When `generate=True`: run two-turn `"marigold"` `/chat` test via `gradio_client.Client(REPO, token=auth_token, verbose=False)`, printing `report` only ONCE at the end of `run_smoke` / `main` (fixing the duplicate print in old line 91).
     - When `image=True`: run `/generate_image`, require `image_id` and `token` (unless external fallback without private path), fetch `f"{ORIGIN}/api/image/view/{image_id}"` with `headers={"Authorization": f"Bearer {img_token}"}` (NOT `?token=`), assert HTTP `200`, `Referrer-Policy: no-referrer`, and `len(view_resp.content) > 1024`.
     - When `canary_cancel=True`: run a non-fatal best-effort async `POST /api/image` + `POST /api/image/cancel/{job_id}` startup canary check and record `"cancel_canary": {"status": ...}` (warnings on quota/cold-start variance do NOT fail the smoke gate; deterministic `max_concurrent_dispatches == 1` stays hard-gated in `pytest tests/`).
   - Keep CLI `--generate`, `--image`, plus optional `--expected-commit` and `--wait-timeout`.
2. **Enforce fail-closed pre-upload tests + live smoke + rollback in `scripts/deploy.py`:**
   - Add `run_pre_upload_checks(root=ROOT, python_executable=sys.executable)`:
     - Sequentially execute:
       1. `[python_executable, "-m", "ruff", "check", "."]`
       2. `["node", "--test", "tests/frontend-lifecycle.mjs", "tests/multimodal-lifecycle.mjs"]`
       3. `[python_executable, "-m", "pytest", "tests/", "--tb=short", "-q"]`
     - Fail closed (`raise RuntimeError(...)`) on any non-zero exit code or missing runner before touching HF Hub. No bypass flag.
   - Add `rollback_space(api, repo_id=REPO_ID, previous_sha=None, failed_commit=None) -> dict`:
     - If `previous_sha` is present, download the prior Space snapshot via `huggingface_hub.snapshot_download(repo_id=repo_id, repo_type="space", revision=previous_sha)` into a temporary directory and upload it via `api.upload_folder(..., delete_patterns="*", ignore_patterns=[".git", ".git/**"], commit_message=f"Rollback failed deploy {failed_commit[:8]} to {previous_sha[:8]}")`. Catch rollback errors gracefully so the outer smoke error still aborts with manual rollback details.
   - Update `deploy(publish=False)`:
     - Keep `--check-only` (`publish=False`) strictly read-only without running tests.
     - In `--publish`: run `run_pre_upload_checks()` BEFORE `create_repo` / `upload_folder`; capture `previous_sha = getattr(info, "sha", None)` if `info is not None`; upload; run `smoke_space.run_smoke(generate=True, image=True, expected_commit=commit.oid, wait_timeout=360.0, verify_security_headers=True, canary_cancel=True)`; if live smoke fails, invoke `rollback_space(...)`, `emit(...)` failure + rollback status, and raise `RuntimeError(...)`; on pass, emit `"gpu_smoke_test": "passed"` alongside `live_smoke`.
3. **Add unit tests in `tests/test_deployment.py`:**
   - `run_pre_upload_checks` fails closed when `ruff`, `node --test`, or `pytest` returns non-zero (asserting `api.upload_folder` is never called).
   - `deploy(publish=True)` runs pre-upload checks before uploading, invokes live smoke on `commit.oid`, and emits `"gpu_smoke_test": "passed"`.
   - `deploy(publish=True)` triggers `rollback_space` with `previous_sha` and exits non-zero when live smoke fails (plus handles initial repo without `previous_sha` and rollback exception safely).
   - `smoke_space.run_smoke(..., image=True)` uses `Authorization: Bearer` (zero `?token=` query string) and fails closed on non-200 binary view.

**Verification:**
- `.\.venv\Scripts\python.exe -m ruff check scripts/deploy.py scripts/smoke_space.py tests/test_deployment.py`
- `.\.venv\Scripts\python.exe -m pytest tests/test_deployment.py tests/test_v3_e2e.py -k "PublicDeploymentTests or Feature10" -v`

---

### Task 2: Rewrite `PROJECT.md` & Update `VERIFICATION.md` (#11)

**Files:**
- Modify / Track: `PROJECT.md`
- Modify: `VERIFICATION.md`

**Requirements:**
1. Rewrite `PROJECT.md` to accurately reflect the shipped codebase on `codex/zerogpu-chat`:
   - Product & model positioning: AI companion/girlfriend chatbot (`Umranz/Shruti-Soft-2.6b` uncensored base with companion guardrails in `chat_core.py`) paired with uncensored on-demand image generation (`OpenMOSS-Team/MOSS-Image-SFT` via `MOSSImageProvider`, default `IMAGE_PROVIDER=moss`).
   - Identity modes: Free-Pose/Scene `prompt_only` default (`identity_mode="auto"`, requested scene ahead of `SHRUTI_IDENTITY_PROMPT`, DMDs + Realism + Beauty/NSFW/TOFU LoRAs), explicit opt-in `armV5` (`MOSSImageEditPatch` + `static/shruti_identity_facecrop.png`), plus opt-in `qwen`/`sd15` and strict test-only `MockImageProvider` (`IMAGE_FALLBACK_ENABLED=false` default).
   - Concurrency & cancellation: `SharedGPUScheduler` holding `_gpu_lock` across `worker_task` cleanup (`anyio.CancelScope(shield=True)`), per-call `pipe.scheduler.step` wrapper (`GenerationCancelled`), refcounted file-backed cancel flags across `@spaces.GPU` keyed by `(session_id, request_id)`, bounded `<= 512` job map eviction, thread-safe `ImageService.call_count`.
   - Auth, intent & frontend contracts: `POST /api/image`, `GET /api/image/{job_id}`, `POST /api/image/cancel/{job_id}` (per-job `cancel_token` + cross-site `Origin`/`Referer` + null-`Origin` `Sec-Fetch-Site` check), `GET /api/image/view/{image_id}` (`Authorization: Bearer` primary + `Cache-Control: private, no-store` + `Referrer-Policy: no-referrer` + deprecated `?token=`/`?session=` emitting `Deprecation: true`), `POST /api/image/intent` (with `2000`-char cap & `ImageIntent.AMBIGUOUS` clarification routing); `static/app.js` `Bearer` fetch + 20-cap `Blob` `Map` + `ObjectURL` revocation lifecycle + cue-gated `/api/image/intent`.
   - Release & CI gates: `scripts/deploy.py --publish` pre-upload local test gate (`ruff`, `node --test`, `pytest`), live Space `RUNNING` wait + `/health` + `/chat` + `/generate_image` (`Bearer` view) + rollback on failure.
2. Update `VERIFICATION.md` to reflect current Milestone A/B/C reality:
   - Replace stale SD1.5 + `?session=`/`prompt_anchor_fallback`/`93 tests` claims with accurate MOSS (`prompt_only` default, opt-in `armV5`) architecture, dual sliding-window rate limits (`5/60s` `(IP, session)` + `12/60s` `IP` with rightmost `X-Forwarded-For`), `Bearer`/Blob + deprecated `?token=`, `AMBIGUOUS` routing, `SharedGPUScheduler` + file-cancel lifecycle, exact post-Task-C1 local command outputs (`ruff`, `node --test`, `pytest`), and live HF Space Gate A/B observations (including the honest browser iframe turbo-redaction and anonymous ZeroGPU quota notes).
   - Every command, count, and SHA in `VERIFICATION.md` must match verified runs in this session (re-verify cleanly right after Task C1).

**Verification:**
- Confirm no stale incorrect defaults (`IMAGE_PROVIDER='sd15'` as production default, `?session=` primary auth, `GET /api/image/status/`, nonexistent `test_v4_requirements.py`) remain in `PROJECT.md` or `VERIFICATION.md`.
- Run full suite (`ruff check .`, `node --test`, `pytest tests/`) before Whole-Branch Final Review and Gate C live `deploy.py --publish`.
