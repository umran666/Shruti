# Milestone A Production Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Milestone A of the Shruti Soft Chat production hardening train (#1–#6, #8–#9, #13–#17): clean packaging/privacy defaults, real-IP dual-window rate limiting + per-job cancel tokens, true mid-step MOSS cancellation with shielded lock lifetime and canonical dispatch, restored `AMBIGUOUS`/personal-photo intent routing with length cap and clean English articles, and a 100% green `pytest tests/`, `ruff check .`, and JS test suite verified against the live ZeroGPU Space.

**Architecture:** Harden the server concurrency gate (`server.py` `SharedGPUScheduler`), REST/Gradio rate/origin/cancel guards, intent/article routing (`chat_core.py`), and `MOSSImageProvider` per-call scheduler cancellation wrapper (`image_backend.py`) across 5 ordered TDD tasks (`A1 -> A5`), keeping `image_backend.py` free of rewrites and preserving `?token=` URL compat until Milestone B. Baseline uncommitted spec/plan docs are committed before A1 so live smoke tests match the exact intended commit tree.

**Tech Stack:** Python 3.10, Gradio `6.31.0` (`gr.Server`, `gr.Request`), FastAPI/Starlette, `MOSS-Image-SFT` (`Diffusers`), ONNX Runtime (`Umranz/intent-classifier`), `pytest`, `ruff`, Node `node:test`.

**Spec:** [2026-11-25-production-hardening-design.md](file:///c:/Users/shaik/Shruti/docs/superpowers/specs/2026-11-25-production-hardening-design.md)

## Global Constraints
- `requirements.txt` pins `gradio==6.31.0` cleanly for fresh venv installation (`pip install -r requirements.txt && python server.py`).
- `ImageConfig.fallback_enabled` and `IMAGE_FALLBACK_ENABLED` default to `False`/`"false"` (third-party `image.pollinations.ai` requires explicit opt-in).
- Never pass `threading.Event`, `asyncio.Event`, or locks across `@spaces.GPU`; `generate_image_on_gpu` constructs its cancel adapter from `(session_id, request_id)` using `.cancel_<sha256(f"{session_id}\0{request_id}")>` under `PRIVATE_GENERATED_DIR`.
- Rate limiting enforces dual sliding windows (`SHRUTI_RATE_LIMIT_SESSION=5` per `(client_ip, session_id)`, `SHRUTI_RATE_LIMIT_IP=12` per `client_ip`, `SHRUTI_RATE_LIMIT_WINDOW=60`) on both `POST /api/image` and `@app.api(name="generate_image")`, using the **rightmost** `X-Forwarded-For` hop when present and capping maps at `<= 4096` keys.
- `cancel_token` returned at job creation lives ONLY on a transient response copy (`{**res, "cancel_token": ...}`), NEVER inside `record["result"]` exposed by `get_job_status`.
- Reject cross-site `Origin`/`Referer` (`403`) on `POST /api/image` and `POST /api/image/cancel/{job_id}`; allow missing `Origin`; allow `Origin: null` ONLY when `Sec-Fetch-Site` is `same-origin` or `same-site`.
- Classify intent in `< 0.10s` on 10k-character inputs via `_MAX_INTENT_CHARS = 2000` cap before regex/ONNX runs.
- Preserve existing explicit `armV5` opt-in, `?token=` URL view auth (until Milestone B), and companion safety boundaries.
- After Task 5, `pytest tests/` exits `0` (`0` failures), `ruff check .` exits `0`, `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs` exits `0`, and live Space `Umranz/Shruti-Soft-Chat` passes health, chat, image, and Space header/filesystem canary checks.

## Review Focus
1. **Gradio Stop cancels asyncio task directly without `cancel_job`**: Cancelling `schedule_image_generation`'s awaiting task while `_gpu_lock` is held must transition `record["state"]` to `CANCELLED`, set `completed_at`, create & unlink `.cancel_<sha256>`, and hold `_gpu_lock` until the worker thread exits (`max_concurrent == 1`) -> pinned in **Task 3**.
2. **Same `request_id` reused across sessions or retried after cancellation**: Cancelling `(sessA, req1)` must not cancel `(sessB, req1)`, and retrying `(sessA, req1)` after `GenerationCancelled` must clear stale cancel files and not hit a cached `CANCELLED` entry -> pinned in **Task 3**.
3. **Multi-hop `X-Forwarded-For` spoofing, `Origin: null` CSRF, & `cancel_token` oracle/leak**: Rate limiter uses rightmost `X-Forwarded-For` hop; `Origin: null` with `Sec-Fetch-Site: cross-site` fails `403`, whereas `same-origin` passes; `get_job_status()` omits `cancel_token` -> pinned in **Task 2**.
4. **Custom pipe without `.scheduler.step`**: `MOSSImageProvider.generate()` wraps `pipe.scheduler.step` per call only when present, restores in `finally`, and falls back to pre-call cancel check cleanly when `.scheduler.step` is absent -> pinned in **Task 3**.
5. **Article & pronoun edge cases on `_USER_OWN_PHOTO_RE` / `AMBIGUOUS` / `chat_core.py:446`**: `"I saw a photo exhibition"`, `"camera settings"`, `"photos are cool"` never generate; `"Send me a selfie picture of yours on a store"` yields `"in a retail store"` (`server.py` ack `"in a retail store"`); `"autumn leaves"` / `"poolside"` never get broken `"in a ..."` articles; `"holding a mug like yours in a garden"` preserves `"like yours"` -> pinned in **Task 4**.

---

### Task 0: Commit Finalized Spec & Plan Baseline Hygiene

**Files:**
- Commit: `docs/superpowers/specs/2026-11-25-production-hardening-design.md`, `docs/superpowers/plans/2026-11-26-milestone-a-production-hardening.md`

- [ ] **Step 1: Commit baseline spec and plan cleanly before Milestone A edits**

```powershell
git add docs/superpowers/specs/2026-11-25-production-hardening-design.md docs/superpowers/plans/2026-11-26-milestone-a-production-hardening.md
git commit -m "docs: add finalized production hardening spec and Milestone A plan"
```

---

### Task 1 (Step A1): Packaging Pin, Opt-In Fallback Default, & Repo/Token Hygiene (#5, #6, #14)

**Files:**
- Modify: `requirements.txt:1-18`
- Modify: `image_service.py:78-124`
- Modify: `scripts/test_live_security.py:1-55`
- Modify: `.gitignore:1-14`
- Remove: untracked scratch files `pytest_full.log`, `scratch_live_results.json`
- Test: `tests/test_image_service.py:23-53`, `tests/test_deployment.py`

**Interfaces:**
- Produces: `ImageConfig.fallback_enabled: bool = False` default in `image_service.py`; `requirements.txt` contains `gradio==6.31.0`; `scripts/test_live_security.py` reads `SHRUTI_TEST_IMAGE_ID` and `SHRUTI_TEST_TOKEN` from `os.environ` (skipping token-dependent test #1 or exiting `2` when unset unless explicit env vars provided, never storing live tokens).

- [ ] **Step 1: Write failing tests for fallback-off default, gradio pin, and zero hardcoded tokens in `tests/test_image_service.py` & `tests/test_deployment.py`**

Update `tests/test_image_service.py::TestImageService::test_default_config_loading` to assert `self.assertFalse(config.fallback_enabled)` when `os.environ` is cleared and add explicit `"IMAGE_FALLBACK_ENABLED": "true"` opt-in assertion; add assertions checking `"gradio==6.31.0"` in `requirements.txt` and verifying `scripts/test_live_security.py` contains no hardcoded token/image ID constants (`XNr_ElThg` / `1bca53f6c`).

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_image_service.py tests/test_deployment.py -v`
Expected: FAIL on `fallback_enabled` (`True != False`), missing `gradio==6.31.0` in `requirements.txt`, and hardcoded token check.

- [ ] **Step 3: Implement packaging, opt-in fallback default, and hygiene changes**
- Add `gradio==6.31.0` to `requirements.txt`.
- In `image_service.py`: change `ImageConfig.fallback_enabled` default to `False` and `fallback_str = os.environ.get("IMAGE_FALLBACK_ENABLED", "false").strip().lower()` (`fallback_enabled = fallback_str in ("1", "true", "yes")`).
- In `scripts/test_live_security.py`: read `ORIGIN` from `SHRUTI_TEST_ORIGIN` (default HF Space URL), `IMAGE_ID = os.environ.get("SHRUTI_TEST_IMAGE_ID", "")`, and `VALID_TOKEN = os.environ.get("SHRUTI_TEST_TOKEN", "")`; skip authenticated/image-ID-specific assertions with a clear message if env vars are unset (while still allowing traversal probes on `/static/`).
- Append `data/`, `outputs/`, `pytest_full.log`, `scratch_live_results.json`, `.agents/`, `.superpowers/` to `.gitignore`, and delete `pytest_full.log` and `scratch_live_results.json` from the working tree.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_image_service.py tests/test_deployment.py -v`
Expected: PASS (`0` failures).

- [ ] **Step 5: Commit Task 1**

```powershell
git add requirements.txt image_service.py scripts/test_live_security.py .gitignore tests/test_image_service.py tests/test_deployment.py
git commit -m "fix: pin gradio 6.31.0, default cloud fallback off, remove hardcoded token"
```

---

### Task 2 (Step A2): Dual-Window Rate Limiting, Origin/Cancel-Token Auth, Bounded Job Eviction, & Locked Counter (#4, #16, #17)

**Files:**
- Modify: `server.py:175-262`, `server.py:374-452`, `server.py:571-646`
- Modify: `image_service.py:146-156`, `image_service.py:210-216`
- Test: `tests/test_server.py`, `tests/test_challenger_v4_m1_empirical.py`, `tests/test_image_service.py`

**Interfaces:**
- Produces:
  - `_extract_client_ip(request: Any) -> str` (uses rightmost non-empty hop in `X-Forwarded-For`, else `request.client.host`, else `"unknown"`).
  - `_validate_request_origin(request: Any) -> None` (raises `HTTPException(403, ...)` when `Origin` or `Referer` is present and cross-site; allows missing `Origin`; allows `Origin == "null"` only when `Sec-Fetch-Site in ("same-origin", "same-site")`).
  - `SharedGPUScheduler.register_job(request) -> dict`: mints `cancel_token = secrets.token_urlsafe(24)` on `record` (kept out of `record["result"]`, returned only in transient response copy), evicts terminal jobs across **all** keys then oldest entries when `len(self._jobs) >= 512`.
  - `SharedGPUScheduler.cancel_job(job_id_or_request_id: str, cancel_token: str | None = None) -> dict` (validates `cancel_token` when provided; HTTP `POST /api/image/cancel/{job_id}` validates origin AND requires matching `cancel_token` via `X-Cancel-Token`, JSON body, or `?cancel_token=` -> `403` if missing or invalid).
  - Dual sliding window helper checked in `_run_image_request(body, request=None)`: `5/60s` per `(client_ip, session_id)` and `12/60s` per `client_ip` (env-configurable `SHRUTI_RATE_LIMIT_SESSION`, `SHRUTI_RATE_LIMIT_IP`, `SHRUTI_RATE_LIMIT_WINDOW`), pruning stale keys and capping maps at `4096` entries; wired into both `POST /api/image` (`request: Request`) and `@app.api(name="generate_image")` (`request: gr.Request = None`).
  - `ImageService.call_count` incremented safely under `self._cache_lock`.

- [ ] **Step 1: Write failing tests covering all Review Focus #3 edge cases and A2 contracts**
Add unit tests in `tests/test_server.py` (and `tests/test_challenger_v4_m1_empirical.py` + `tests/test_image_service.py` for concurrent `call_count`):
- `test_dual_window_rate_limit_blocks_rotated_sessions_and_gradio_endpoint`: rotates `session_id` 13 times from one `X-Forwarded-For` IP (and verifies rightmost hop `X-Forwarded-For: 1.2.3.4, 9.9.9.9` is keyed by `9.9.9.9`) across both `POST /api/image` and `/generate_image`, asserting 12 succeed and 13th raises `429` / `gr.Error` while stale rate-limit keys are pruned and dict length stays bounded.
- `test_origin_and_cancel_token_guards_and_status_does_not_leak_token`: verifies `Origin: https://evil.example` -> `403`, `Origin: null` + `Sec-Fetch-Site: cross-site` -> `403`, `Origin: null` + `Sec-Fetch-Site: same-origin` -> `200`, `POST /api/image` returns `cancel_token`, `GET /api/image/status/{id}` omits `cancel_token`, `POST /api/image/cancel/{id}` without/with wrong `cancel_token` -> `403`, valid `cancel_token` -> `200` `CANCELLED`.
- `test_scheduler_job_map_bounded_with_all_active_first_128`: registers 600 active/terminal jobs and asserts `len(scheduler._jobs) <= 512`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py -v`
Expected: FAIL on missing per-IP 12/min limit, `cancel_token`, origin rejection, and unbounded `512+` job retention.

- [ ] **Step 3: Implement rate limit, origin/cancel_token guards, full job eviction, and locked `call_count`**
- Update `image_service.py` (`with self._cache_lock: self.call_count += 1` inside `ImageService.generate`).
- Update `server.py`:
  - Add `_extract_client_ip(request)` (rightmost `X-Forwarded-For` hop, else `request.client.host`, else `"unknown"`) and `_validate_request_origin(request)`.
  - Update `SharedGPUScheduler.register_job()` to prune all terminal entries when `len(self._jobs) >= 512` and then pop oldest entries to stay `<= 512`; mint `cancel_token = secrets.token_urlsafe(24)` on `record`. Ensure `schedule_image_generation()` returns `cancel_token` on a shallow copy `{**res, "cancel_token": record["cancel_token"]}` and NEVER writes `cancel_token` into `record["result"]` (`get_job_status` stays clean).
  - Update `SharedGPUScheduler.cancel_job(job_id_or_request_id, cancel_token=None)` to reject mismatched `cancel_token` when provided, and require `cancel_token` on `POST /api/image/cancel/{job_id}` (accepting `?cancel_token=`, header `X-Cancel-Token`, or optional JSON `{ "cancel_token": ... }`, raising `HTTPException(403)` if missing or mismatched; validate origin cleanly first).
  - Replace single `rate_limits` dict in `create_app()` with `(session_rate_limits, ip_rate_limits)` protected by `rate_lock`, pruning empty keys and capping each dict at `4096` entries; accept `request: Request` on `@app.post("/api/image")`, `request: Request` on `@app.post("/api/image/cancel/{job_id}")`, and `request: gr.Request = None` on `@app.api(name="generate_image")` (default `None` so direct Python test calls still work cleanly).
- Update `tests/test_challenger_v4_m1_empirical.py::test_cancel_unknown_job_returns_not_found` so missing-token HTTP cancel asserts `403`, bogus-token HTTP cancel asserts `403`, and direct `scheduler.cancel_job("non_existent_job_123")` asserts `"NOT_FOUND"`.

- [ ] **Step 4: Run targeted & multi-session rate tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_adversarial_v3_m2.py tests/test_challenger_m4_empirical.py tests/test_image_service.py -v`
Expected: PASS (multi-session tests stay compatible with `5/(IP,session)` & `12/IP` dual window; new server/eviction/counter tests pass).

- [ ] **Step 5: Commit Task 2**

```powershell
git add server.py image_service.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py
git commit -m "fix: enforce dual-window IP/session rate limits, origin & cancel tokens, bounded jobs"
```

---

### Task 3 (Step A3): Mid-Step MOSS Abort, Shielded Lock Join, File-Backed ZeroGPU Cancel, & Canonical Dispatch (#3, #8)

**Files:**
- Modify: `image_backend.py` (add `GenerationCancelled`, wrap `pipe.scheduler.step` per call in `MOSSImageProvider.generate()`, uncached partial cleanup in `ImageRuntime.generate()`)
- Modify: `server.py` (`generate_image_on_gpu`, `SharedGPUScheduler.schedule_image_generation` / `cancel_job` / `register_job`, `_dispatch_image`)
- Test: `tests/test_moss_provider.py`, `tests/test_server.py`, `tests/test_challenger_v4_m1_empirical.py`

**Interfaces:**
- Produces:
  - `class GenerationCancelled(RuntimeError)` exported in `image_backend.py`.
  - `_cancel_flag_path(session_id: str, request_id: str) -> Path`: returns `PRIVATE_GENERATED_DIR / f".cancel_{hashlib.sha256(f'{clean_sess}\0{clean_req}'.encode('utf-8')).hexdigest()}"` (returns `None` when `request_id` is empty).
  - `_FileCancelToken`: lightweight local adapter with `.is_set()` polling optional `threading.Event` and `cancel_path.is_file()`.
  - Canonical dispatch in `_dispatch_image`:
    - When calling `generate_image_on_gpu(...)`, passes **ONLY** `(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, **safe_kwargs)` — **no** `cancel_token` across `@spaces.GPU`! Inside `generate_image_on_gpu`, constructs `_FileCancelToken(cancel_path=_cancel_flag_path(session_id, request_id))` and passes `cancel_token=...` to `image_runtime.generate(...)`.
    - When calling in-process `image_runner` or `image_backend.generate`, passes `(scene=scene, user_name=user_name, request_id=request_id, is_selfie=is_selfie, session_id=session_id, cancel_token=cancel_token, **kwargs)` directly without `inspect.signature` probing.

- [ ] **Step 1: Write failing tests covering Review Focus #1, #2, #4 and A3 contracts**
- In `tests/test_moss_provider.py`:
  - `test_moss_prompt_only_scheduler_step_abort_and_uncached_cleanup`: builds a fake 8-step `scheduler.step` + callable pipe, cancels `cancel_token` after step 2 inside `step()`, asserts `GenerationCancelled` is raised, **`steps_executed == 2`** (not 8), no partial `.webp` file exists in `PRIVATE_GENERATED_DIR`, `pipe.scheduler.step` is restored in `finally`, and a subsequent retry with the same `(session_id, request_id)` is NOT poisoned by `_idempotency_cache`.
  - `test_moss_custom_pipe_without_scheduler_step_graceful`: asserts custom pipe lacking `.scheduler.step` succeeds normally (and obeys pre-call cancel check cleanly).
- In `tests/test_challenger_v4_m1_empirical.py` & `tests/test_server.py`:
  - `test_cancel_running_job_holds_gpu_lock_until_worker_exits`: blocks `job1` on a worker `threading.Event`, starts `job2` (`wait=False`), calls `cancel_job("job1")`, asserts `job2` does **not** enter while `job1` is still running (`max_concurrent_dispatches == 1`), releases `job1`, and confirms `job2` proceeds to `COMPLETED`.
  - `test_task_cancel_gradio_stop_transitions_cancelled_and_holds_lock`: calls `task.cancel()` directly on an awaiting `schedule_image_generation` task while `job1` is blocked inside `to_thread`, asserts `_gpu_lock` remains locked until worker exits, `record["state"] == ImageJobState.CANCELLED`, `record["completed_at"]` is set, `.cancel_<sha256>` file is unlinked on exit, and a retry of the same `(session_id, request_id)` completes instead of falsely aborting.
  - `test_cancel_file_isolated_by_session_id`: cancels `(sessA, req1)` and confirms `(sessB, req1)` does NOT see a cancelled token.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_moss_provider.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py -v`
Expected: FAIL on missing `GenerationCancelled`, 8 steps executed instead of 2, `_gpu_lock` released before worker exit, `RUNNING` state after `task.cancel()`, and un-hashed/shared cancel paths.

- [ ] **Step 3: Implement mid-step abort, lock join, hashed cancel files, and canonical dispatch**
- In `image_backend.py`:
  - Define `class GenerationCancelled(RuntimeError): pass` near top/constants.
  - In `MOSSImageProvider.generate()` `prompt_only` branch (around lines 3408–3413): check `if cancel_token is not None and cancel_token.is_set(): raise GenerationCancelled("Diffusion generation cancelled")`; if `hasattr(getattr(self.pipe, "scheduler", None), "step")`, wrap `self.pipe.scheduler.step` per call (`orig_step = ...`), raise `GenerationCancelled` if `cancel_token.is_set()` before calling `orig_step`, and always restore `self.pipe.scheduler.step = orig_step` in `finally`.
  - In `ImageRuntime.generate()`: also handle `except GenerationCancelled:` cleanly before generic `except Exception:` -> `output_path.unlink(missing_ok=True)`, do NOT insert into `self._idempotency_cache[cache_key]` or `self._image_registry` (nor persist failed cache entry), and re-raise cleanly.
- In `server.py`:
  - Add `_cancel_flag_path(session_id, request_id)` using `hashlib.sha256(f"{clean_sess}\0{clean_req}".encode("utf-8")).hexdigest()` under `PRIVATE_GENERATED_DIR`, plus `_FileCancelToken(event=None, cancel_path=None)`.
  - Update `register_job()` (clear any pre-existing stale `cancel_path`), `cancel_job()` (create `cancel_path` atomically when `request_id` present), and `schedule_image_generation()`:
    - On queued-cancel early return AND in `finally`: always unlink `cancel_path` cleanly (`unlink(missing_ok=True)`).
    - Wrap `worker_task = asyncio.create_task(asyncio.to_thread(...))` inside `async with self._gpu_lock:`, handle `except asyncio.CancelledError:` -> set `cancel_event.set()`, create `cancel_path`, transition `record["state"] = ImageJobState.CANCELLED`, `record["status"] = "CANCELLED"`, `record["completed_at"] = time.time()`, and inside `try ... finally` under `with anyio.CancelScope(shield=True):` join `await _join_thread_task(worker_task)` **before** releasing `self._gpu_lock` and re-raising `CancelledError`.
    - Also map `GenerationCancelled` in `except Exception` cleanly to `CANCELLED` with `completed_at = time.time()`!
  - In `generate_image_on_gpu(...)`: remove nothing unsafe, inspect `(session_id, request_id)` and construct local `cancel_token = _FileCancelToken(cancel_path=_cancel_flag_path(session_id, request_id))` to pass to `image_runtime.generate(...)`.
  - In `_dispatch_image(...)`: remove `inspect.signature` completely! Pass canonical kwargs cleanly: `generate_image_on_gpu` gets NO `cancel_token`, whereas `image_runner` and `image_backend.generate` get `cancel_token`. (Check and ensure any `Mock` image services in tests accept `**kwargs` — `test_server.py`, `test_challenger_v4_m1_empirical.py`, etc. already declare `**kwargs`!).

- [ ] **Step 4: Run tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_moss_provider.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py -v`
Expected: PASS (`0` failures).

- [ ] **Step 5: Commit Task 3**

```powershell
git add image_backend.py server.py tests/test_moss_provider.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py
git commit -m "fix: add MOSS mid-step cancel wrapper, shielded lock join, hashed cancel files"
```

---

### Task 4 (Step A4): Intent Ambiguity, False-Positive Filtering, 2k Input Cap, & Location Articles (#2, #9, #13)

**Files:**
- Modify: `chat_core.py:114-185`, `chat_core.py:347-468`
- Modify: `server.py:501-555`
- Modify: `tests/test_onnx_intent_classifier.py`, `tests/test_server.py`, `tests/test_v3_e2e.py`, `tests/test_adversarial_intent.py`, `tests/test_on_demand_images.py`, `tests/test_adversarial_v3_m2.py`

**Interfaces:**
- Produces:
  - `_MAX_INTENT_CHARS = 2000` constant applied at entry of `classify_image_intent` and `ONNXIntentClassifier.classify` BEFORE regex evaluation and ONNX tokenization.
  - `_format_location_phrase(location: str) -> str`: formats `"retail store"` -> `"in a retail store"`, `"grocery store"` -> `"in a grocery store"`, `"shopping mall"` -> `"in a shopping mall"`, `"office meeting room"` -> `"in an office meeting room"`, `"cozy bedroom"` -> `"in a cozy bedroom"`, `"library"` -> `"in a library"`, `"cafe"` -> `"at a cafe"`, `"kitchen"` -> `"in a kitchen"`, `"gym"` -> `"in a gym"`, `"car interior"` -> `"in a car interior"`, `"studio"` -> `"in a studio"`, `"poolside"` -> `"by the poolside"`, `"autumn leaves"` -> `"among autumn leaves"`, leaving multi-word/prepositioned scenes idiomatic.
  - `classify_image_intent` returns `ImageIntent.NONE` for expanded `_USER_OWN_PHOTO_RE` / archival mentions (`"I need to print out some photos from my family vacation."`, `"I saw a photo exhibition today"`, `"photo album"`, `"photographer"`, `"photography"`, `"camera settings"`), returns `ImageIntent.AMBIGUOUS` (`is_explicit=False`) when a photo noun is present without an explicit request verb or companion possessive (e.g. `"photo?"`, `"selfies"`, `"do you like taking photos?"`, `"what kind of pictures do you have?"`, `"photos are cool"`, `"take a portrait photo"`, `"quick selfie in bedroom"`), sets `is_selfie=True` for `"picture/photo of yourself"`, and canonicalizes `"Send me a selfie picture of yours on a store"` to `scene="in a retail store"`.

- [ ] **Step 1: Inspect and write/run failing tests verifying Review Focus #5 and A4 contracts**
Verify existing failing assertions across `tests/test_adversarial_intent.py` (`test_ambiguous_prompts_clarification`, `test_edge_case_dispatch_examples_detailed_behavior` `"send a picture of yourself standing in rain"`), `tests/test_on_demand_images.py` (`test_ambiguous_image_requests_prompt_clarification_with_zero_api_calls`), `tests/test_adversarial_v3_m2.py` (`"I need to print out some photos from my family vacation."`), and `tests/test_v3_e2e.py` (`test_f4_b2_extreme_length_message_no_redos` `< 0.10s`). Also add article-edge assertions (`"autumn leaves"`, `"poolside"`, `"on a store"` -> `"in a retail store"`) in `tests/test_onnx_intent_classifier.py`.

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_on_demand_images.py tests/test_v3_e2e.py -k "ambiguous or extreme_length" -v`
Expected: FAIL on ambiguous returning `none`/`explicit` and 10k-char exceeding `0.10s`.

- [ ] **Step 2: Implement length cap, `AMBIGUOUS` / personal-photo routing, and location article helper**
- In `chat_core.py`:
  - Truncate raw input cleanly to `_MAX_INTENT_CHARS = 2000` in both `classify_image_intent` and `ONNXIntentClassifier.classify` before normalization/regexes/tokenization.
  - Expand `_USER_OWN_PHOTO_RE` and `classify_image_intent` personal/third-person photo filter to cover `"print out some photos"`, `"photos from my ..."`, `"photo album"`, `"photo glass"`, `"photo exhibition"`, `"photographer"`, `"photography"`, `"camera settings"` -> return `ImageIntent.NONE`.
  - Add clean `_has_explicit_request(text)` check alongside `_AMBIGUOUS_PHOTO` BEFORE letting ONNX force `IMAGE_GENERATION`: when a bare/ambiguous photo noun appears without explicit second-person/request intent (such as `"photo?"`, `"selfies"`, `"do you like taking photos?"`, `"what kind of pictures do you have?"`, `"photos are cool"`, `"take a portrait photo"`, `"quick selfie in bedroom"`, without negative/boundary/followup/personal ownership), return `IntentResult(ImageIntent.AMBIGUOUS, "", False, is_followup=False, is_selfie=("selfie" in text))`. (Carefully ensure real casual explicit prompts like `"I want to see your dress"`, `"Kaisi lag rahi ho aaj, pic dikhao"`, `"Can you take a selfie for me? 💕"` still pass 100%!)
  - In `_EXPLICIT_SCENE_REQUEST` handling (`chat_core.py:408-420`): normalize `"picture/photo of yourself"` -> `is_selfie = True` (`"selfie" in matched_str or "yourself" in matched_str` unless `"portrait"` in `matched_str`); when the captured clause reduces cleanly to an everyday location without custom modifiers (e.g., `"on a store"` -> `parse_structured_scene` finds `location="retail store"` and `residual_attributes is None`), canonicalize `scene = _format_location_phrase(struct.location)` (`"in a retail store"`) so `"holding a mug like yours in a garden"` keeps `"holding a mug like yours in a garden"` untouched while `"on a store"` becomes `"in a retail store"`.
  - Replace `f"in {struct.location}"` at `chat_core.py:446` with `_format_location_phrase(struct.location)`.
- In `server.py` (line 501–555): ensure `/chat` ack uses `scene_desc` cleanly (`"Taking that photo in a retail store for you right now... 📸✨"` — verify no `"in in a"`, `"in on a"`, or bare `"in retail store"`).

- [ ] **Step 3: Run targeted intent & timing tests to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_on_demand_images.py tests/test_adversarial_v3_m2.py tests/test_v3_e2e.py tests/test_challenger_m4_empirical.py tests/test_challenger_v4_m1_1_scene_parser.py -v`
Expected: PASS (`0` failures, `test_f4_b2_extreme_length_message_no_redos` well under `0.10s`).

- [ ] **Step 4: Commit Task 4**

```powershell
git add chat_core.py server.py tests/test_onnx_intent_classifier.py
git commit -m "fix: restore AMBIGUOUS intent, filter print/vacation mentions, cap input length, fix articles"
```

---

### Task 5 (Step A5 & Milestone A Hard Gate): Reconcile Stale Test Expectations, Fixtures, Ruff Cleanliness, & Live Verify (#1, #15)

**Files:**
- Modify: `tests/test_adversarial_intent.py:85-95`, `tests/test_adversarial_intent.py:140-150`, `tests/test_adversarial_intent.py:185-205`
- Modify: `tests/test_adversarial_scene_composition.py:199-265`
- Modify: `tests/test_adversarial_v3_m1_2.py:25-40`
- Modify: `tests/test_server.py:173-190`, `tests/test_onnx_intent_classifier.py:120-135`, `tests/multimodal-lifecycle.mjs:205-225` (if keeping store scene canonicalized)
- Modify: `tests/conftest.py` (or module fixtures in `tests/test_onnx_intent_classifier.py` and `tests/test_structured_scene.py`)
- Modify/Clean: lint fixes in `tests/test_challenger_v4_m1_1_scene_parser.py`, `tests/test_challenger_v4_m1_empirical.py`, and `scripts/*.py` (so `ruff check .` = `0`)

- [ ] **Step 1: Fix stale prompt assertions, AST line-order bug, and store expectations in test suites**
- Update `tests/test_adversarial_intent.py` & `tests/test_adversarial_scene_composition.py`: change `'one arm extended holding the phone'` -> `'arm extended holding the phone'` and `'natural candid portrait'` -> `'candid portrait'`.
- Update `tests/test_adversarial_v3_m1_2.py::_extract_first_import`: inspect imports sorted by `node.lineno` rather than BFS `ast.walk()` order so `try: import spaces` (line 6) resolves before top-level `import asyncio` (line 32).
- Update `tests/test_server.py:177` and `tests/test_onnx_intent_classifier.py:125` to expect canonical `"in a retail store"` (and ack `"I'd love to! Taking that photo in a retail store for you right now... 📸✨"`). (Check `tests/multimodal-lifecycle.mjs` so Milestone A keeps JS tests green until Milestone B replaces the JS classifier.)

- [ ] **Step 2: Add singleton/cache-reset fixtures (#15)**
Add `tests/conftest.py` (or reset fixture) resetting `chat_core._GLOBAL_INTENT_CLASSIFIER = None` / provider cache cleanly around mocked/test boundaries without hurting module-scoped ONNX warmup performance inside `test_onnx_intent_classifier.py`. Verify running `test_onnx_intent_classifier.py` & `test_structured_scene.py` both standalone and inside full `pytest tests/`.

- [ ] **Step 3: Resolve all 26 `ruff check .` errors**
Fix import sorting, unused imports, and ambiguous `l` variables across `tests/test_challenger_v4_m1_1_scene_parser.py`, `tests/test_challenger_v4_m1_empirical.py`, and `scripts/*.py` (via `ruff check --fix` + manual cleanup for `F841`/`E741`/`E402`).

- [ ] **Step 4: Run Full Milestone A Local Hard Gate**
Run:
```powershell
.\.venv\Scripts\python.exe -m ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m pytest tests/ --tb=short
```
Expected:
- `ruff check .` -> `All checks passed!` (exit `0`)
- JS tests -> all pass (exit `0`)
- `pytest tests/` -> **0 failures** (`100%` green!)

- [ ] **Step 5: Commit Task 5 and Publish Milestone A to `Umranz/Shruti-Soft-Chat`**
Stage only Milestone A files cleanly (check `git status -s` so unrelated untracked files like `PROJECT.md` / `TEST_INFRA.md` / `TEST_READY.md` wait for Milestone C / `.gitignore`):
```powershell
git add tests/ scripts/*.py .gitignore
git commit -m "test: make full pytest suite and ruff check cleanly green for Milestone A"
.\.venv\Scripts\python.exe scripts/deploy.py --publish
```
Wait for HF Space build (`stage == RUNNING` on new commit SHA).

- [ ] **Step 6: Run Milestone A Live Space Verification & Canary Checks**
Verify on `https://umranz-shruti-soft-chat.hf.space`:
1. `GET /health` -> `ready`, text + image models loaded.
2. Live text `/chat` turn (`"Hey, how was your day?"`), ambiguous turn (`"photo?"` -> clarification, 0 image dispatch), personal-photo turn (`"I need to print out some photos from my family vacation."` -> normal chat), and explicit store turn (`"Send me a selfie picture of yours on a store"` -> `"in a retail store"` ack).
3. Live `/generate_image` produces a fresh valid image (`832x1216`, visually inspected via `read_file`), and live `/api/image` rate/origin/cancel checks (`cancel_token` required -> `403` without token; rightmost `X-Forwarded-For`; ZeroGPU `.cancel_<sha256>` filesystem canary status logged accurately).

---

*Note: Once Milestone A clears Step 5 & Step 6, write and execute dedicated Milestone B (#7, #12) and Milestone C (#10, #11) plans cleanly before each PR.*
