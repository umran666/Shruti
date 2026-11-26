# Production Hardening Design — Shruti Soft Chat

**Date**: 2026-11-25
**Baseline Commit**: `10d4b71` (live Space commit `a975c1648720fbbd06d6e58bc99e09116700872e`)
**Target Repository**: `c:\Users\shaik\Shruti` / Hugging Face Space `Umranz/Shruti-Soft-Chat`

---

## 1. Intent & Positioning

Shruti Soft Chat is an AI companion / girlfriend chatbot with uncensored on-demand image generation (`MOSS-Image-SFT` default + NSFW/beauty/TOFU LoRAs), not a general uncensored text-roleplay app. The base text model is wrapped in strict companion guardrails (`chat_core.py`).

This design addresses all 17 audit findings to graduate the codebase from a working prototype to a reliable, secure, cleanly tested production service—without rewriting `image_backend.py` or introducing an external queue/database.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Correct concurrency & real cancellation**: Hold the GPU lock until worker threads exit; signal active GPU denoising to abort cleanly across ZeroGPU without crashing IPC.
2. **Accurate intent & natural copy**: Restore `ImageIntent.AMBIGUOUS` clarification guidance for bare/ambiguous photo nouns, eliminate unsolicited generation on personal-photo mentions (e.g. family vacation prints), enforce an input length cap against CPU DoS, and fix missing articles (`"in a retail store"`) in fallback scene synthesis.
3. **Hardened defaults, rate limits, & auth boundaries**: Pin `gradio==6.31.0`; default third-party Pollinations cloud fallback to off; remove hardcoded live tokens and ignore scratch/dataset artifacts; enforce client-address-keyed rate limits and bounded job eviction; transition browser image loads from `?token=` URLs to `Authorization: Bearer` + `Blob` URLs with `Referrer-Policy: no-referrer`.
4. **Green test suite & automated deploy gate**: Achieve 100% pass across `pytest tests/`, `ruff check`, and Node JS tests; remove JS/Python intent duplication; require test and live smoke verification in `scripts/deploy.py`; sync `PROJECT.md` and `VERIFICATION.md`.

### Non-Goals
- No architectural rewrite of `image_backend.py` (~4,500 lines) — changes to `image_backend.py` are strictly surgical: per-call `pipe.scheduler.step` cancellation wrapper in `MOSSImageProvider`, dedicated `GenerationCancelled` uncached cleanup in `ImageRuntime`, `"in a retail store"` article fix in scene synthesis, and cache/registry test hygiene.
- No Redis, SQLite queue, or external broker for cancellation/rate-limit state (in-process synchronization + local container cache file flag is sufficient for a single Space).
- Do not break explicit `armV5` opt-in or existing SFW/NSFW/TOFU LoRA selection.

### Anti-Goals
- **Unpicklable ZeroGPU crash**: Never pass `threading.Event`, `asyncio.Event`, or locks across `@spaces.GPU` IPC boundaries.
- **Third-party iframe breakage**: Never depend on `SameSite` auth cookies inside Hugging Face's cross-origin Space `<iframe>`.
- **Browser memory leaks**: Retain image `Blob`s keyed by `image_id` (capped at 20), mint fresh ObjectURLs per render, revoke on element unmount/replacement and completely in `handleReset()`.
- **Silent client breakage**: Keep `?token=` query auth on `/api/image/view/{image_id}` deprecated (with `Deprecation: true` header) for one transitional release before removing it in a later follow-up once access logs confirm zero script clients.

---

## 3. Approaches Considered

| Approach | Summary | Trade-off | Decision |
|---|---|---|---|
| **Option 1: Single big-bang PR for all 17 items** | Edit backend, JS iframe image loader/intent flow, deploy scripts, and docs at once | Large blast radius; hard to isolate ZeroGPU IPC vs browser iframe regressions | Rejected |
| **Option 2: Must-Fix only (items 1–6)** | Fix green suite, intent, lock, rate limit, Gradio pin, and fallback only | Leaves query-string tokens, JS/Python regex drift, un-gated deploys, and stale docs | Rejected |
| **Option 3: One release train, three gated milestones (A → B → C)** | **A** (server, intent, runtime, tests) → **Gate** → **B** (iframe Bearer/Blob + unified `/api/image/intent`) → **Gate** → **C** (deploy gate + docs) → **Gate** | Incremental verification: locally testable backend hardening lands cleanly before browser-verified UI auth/intent changes and CI process gates | **Selected** |

---

## 4. Technical Architecture & Milestone Design

### Hard Verification Gate (Required After Every Milestone A, B, and C)
1. `pytest tests/` exits `0` (**zero failures**; skipped tests documented if GPU-only).
2. `ruff check .` exits `0`.
3. `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs` exits `0`.
4. **Deterministic cancellation non-overlap test** (local `pytest`): block `job1` dispatch on an event, start `job2`, cancel `job1`, assert `job2` does **not** enter while `job1` is still running (`max_concurrent_dispatches == 1`), release `job1`, and assert `job2` proceeds cleanly.
5. **Live verification on `Umranz/Shruti-Soft-Chat`**:
   - `GET /health` reports `ready` and loaded text + image runtimes.
   - One live `/chat` turn succeeds cleanly.
   - One live `/generate_image` (and UI flow in Milestone B) produces a valid image.
   - Live shared-filesystem cancellation probe & proxy header inspect (`X-Forwarded-For`, `Origin`, `Sec-Fetch-Site`): recorded as a startup canary / warning (not a hard deploy failure due to queue/cold-start variance).

---

### Milestone A: Server Reliability, Security, Intent, & Green Suite (5 Ordered Steps)

#### Step A1 — Packaging, Privacy Default, & Hygiene (#5, #6, #14)
- **#5 (`requirements.txt`)**: Add `gradio==6.31.0` (verified installed version) alongside existing FastAPI/Starlette/Uvicorn pins so `pip install -r requirements.txt && python server.py` works in a clean virtualenv.
- **#6 (`image_service.py`)**: Change `ImageConfig.fallback_enabled` dataclass default to `False` and env default in `ImageConfig.from_env()` from `"true"` to `"false"`, enabling third-party `image.pollinations.ai` fallback **only** when `IMAGE_FALLBACK_ENABLED` is explicitly set to `"1"` / `"true"` / `"yes"`. Update any unit tests asserting fallback behavior to pass `fallback_enabled=True` or env opt-in explicitly.
- **#14 (`scripts/test_live_security.py`, `.gitignore`, workspace cleanup)**:
  - Replace hardcoded `IMAGE_ID` and `VALID_TOKEN` constants in `scripts/test_live_security.py` with `os.environ.get("SHRUTI_TEST_IMAGE_ID")` / `os.environ.get("SHRUTI_TEST_TOKEN")` (failing cleanly with instructions when unset unless running public path-traversal-only probes).
  - Add `data/`, `outputs/`, `pytest_full.log`, `scratch_live_results.json`, `.agents/`, `.superpowers/` to `.gitignore`, and delete untracked scratch files `pytest_full.log` and `scratch_live_results.json` (leave user datasets in `data/` / `outputs/` ignored on disk without deleting user local data unless empty scratch).

#### Step A2 — Rate Limiting, Job Map Eviction, & Locked Metrics (#4, #16, #17)
- **#4 (`server.py` dual-window rate limit + origin/token guards)**:
  - **Dual sliding-window rate limit** across **both** `POST /api/image` (FastAPI `Request`) and `@app.api(name="generate_image")` (`gr.Request`):
    - **5 requests / 60s per `(client_ip, session_id)`** (preserves existing multi-session isolation tests unchanged).
    - **12 requests / 60s per `client_ip`** (env-configurable `SHRUTI_RATE_LIMIT_SESSION=5`, `SHRUTI_RATE_LIMIT_IP=12`, `SHRUTI_RATE_LIMIT_WINDOW=60`), preventing a single client rotating `session_id` from draining the Space GPU quota while sparing NAT users on separate sessions. Add a regression test rotating `session_id` 13 times from one IP and asserting HTTP `429` (or Gradio error) on the 13th.
    - Extract real client IP cleanly (inspect HF proxy `X-Forwarded-For` handling on live Space to confirm overwrite vs append). Prune expired timestamps & empty keys on every check, and cap both rate-limit maps (`<= 4096` keys, oldest-first eviction).
  - **Origin check on `POST /api/image` & `/api/image/cancel/{job_id}`**:
    - Validate browser `Origin`/`Referer` when present: reject cross-site origins with `403`. Keep **missing-`Origin`** REST calls (`curl`, scripts, `TestClient`) allowed in prod (`rate_limit` + `/generate_image` remain the quota controls).
    - **Live embedded iframe check (minor adjustment baked in)**: Test the HF Space iframe's actual `Origin` header on live requests; if browsers emit `Origin: null` inside sandboxed iframes, allow `Origin: null` **only** when `Sec-Fetch-Site` is `same-origin` or `same-site` (reject otherwise with `403`).
  - **Per-job `cancel_token` on `/api/image/cancel/{job_id}`**:
    - Mint a random per-job `cancel_token = secrets.token_urlsafe(24)` in `SharedGPUScheduler.register_job()` (never exposed as derived IP/session state) and return `cancel_token` **only** on a transient response copy (`{**res, "cancel_token": record["cancel_token"]}`) from `register_job()` / `schedule_image_generation()` — **never** store `cancel_token` inside `record["result"]` because `get_job_status()` merges `record["result"]` and would leak the token to any caller with a `job_id`.
    - Require matching `cancel_token` (query param, JSON body, or `X-Cancel-Token` header, compared via `secrets.compare_digest`) on `POST /api/image/cancel/{job_id}` (`403` on missing/mismatched token). Note: update existing cancel unit tests to pass the returned `cancel_token`.
- **#16 (`server.py` `SharedGPUScheduler.register_job`)**:
  - When `len(self._jobs) >= 512`, scan **all** entries in `_jobs` to purge terminal states (`COMPLETED`, `FAILED`, `CANCELLED`). If still `>= 512`, evict oldest entries so `_jobs` stays strictly bounded at `<= 512`.
- **#17 (`image_service.py` `ImageService.call_count`)**:
  - Protect `self.call_count` updates cleanly under `self._cache_lock` (or `itertools.count()` + property) so concurrent requests never lose counts.

#### Step A3 — True Mid-Step GPU Cancellation, Lock Preservation, & Dispatch Cleanup (#3, #8)
- **#3 (`server.py` + `image_backend.py` mid-step abort + lock join)**:
  - **Verified prerequisite**: Upstream `OpenMOSS-Team/MOSS-Image-SFT` `pipeline_moss_image.py` lines 409–425 resolve `self.scheduler.step(...)` dynamically inside every loop iteration (no bound-method caching or loop compilation), enabling safe per-call wrapping.
  - **Per-call `pipe.scheduler.step` wrapper in `MOSSImageProvider.generate()`** (`image_backend.py`):
    - Introduce `class GenerationCancelled(RuntimeError): pass` exported cleanly from `image_backend.py`.
    - For each `self.pipe(**call_kwargs)` invocation on the `prompt_only` path (NOT at `__init__`), save `orig_step = self.pipe.scheduler.step`, wrap `self.pipe.scheduler.step` to check `cancel_token is not None and cancel_token.is_set()` **before** delegating to `orig_step(...)` and raise `GenerationCancelled("Diffusion generation cancelled")` if set, and always restore `self.pipe.scheduler.step = orig_step` in `finally`. If a custom mock/pipe has no `.scheduler.step` attribute, fall back gracefully to the pre-pipeline check only.
    - Add an offline 8-step fake-scheduler unit test in `tests/test_moss_provider.py` that triggers `cancel_token` after step 2 and asserts **only 2 steps executed**, `GenerationCancelled` is raised, and **no output file exists** on disk.
  - **Uncached cleanup in `ImageRuntime.generate()`** (`image_backend.py`):
    - Catch `GenerationCancelled` separately from generic exceptions: `output_path.unlink(missing_ok=True)` to delete any partial file, record nothing in `self._idempotency_cache[cache_key]` or `self._image_registry` (do not cache aborted runs), and re-raise cleanly so `SharedGPUScheduler` / status endpoints report `ImageJobState.CANCELLED`.
  - **Lock lifetime & Gradio Stop state transition in `SharedGPUScheduler.schedule_image_generation`** (`server.py`):
    - Wrap `worker_task = asyncio.create_task(asyncio.to_thread(...))` inside `async with self._gpu_lock:`, matching `schedule_text_generation`: catch `asyncio.CancelledError`, set `record["state"] = ImageJobState.CANCELLED`, `record["status"] = ImageJobState.CANCELLED.value`, `record["completed_at"] = time.time()`, set `cancel_event`, create the cancel flag file, join `await _join_thread_task(worker_task)` inside `anyio.CancelScope(shield=True)` **before** releasing `self._gpu_lock`, and re-raise `CancelledError` (covers Gradio `turn.job.cancel()` Stop which cancels the asyncio task without calling `cancel_job`).
    - Add a deterministic test cancelling the asyncio task directly (`task.cancel()`), in addition to the REST `cancel_job` overlap test.
  - **File-backed cancel flag across `@spaces.GPU`**:
    - Do **not** pass `threading.Event` across `@spaces.GPU` IPC. Derive `cancel_path = PRIVATE_GENERATED_DIR / f".cancel_{hashlib.sha256(f'{clean_sess}\\0{clean_req}'.encode('utf-8')).hexdigest()}"` (keyed on both `session_id` and `request_id` because two sessions may share a `request_id`).
    - Clear any stale `cancel_path` at job registration/start (`register_job()` / pre-dispatch before checking pre-existing cancellation on the same `job_id`), touch it when `cancel_job` or `CancelledError` triggers, and unlink `cancel_path` in **every** exit path (`finally`), including the queued-cancel early return.
    - Inside `generate_image_on_gpu(...)` (already receiving `session_id: str` and `request_id: str` without any `cancel_token` argument), build a lightweight local adapter checking `cancel_path.is_file()` and pass it as `cancel_token` to `image_runtime.generate(...)`. For in-process mock `image_runner` / `image_backend.generate` hooks, pass a combined token checking `cancel_event.is_set() or cancel_path.is_file()` so `threading.Event` mocks work seamlessly.
    - **Canary check (non-fatal during deploy)**: Confirm on live `Umranz/Shruti-Soft-Chat` whether `@spaces.GPU` worker shares container `PRIVATE_GENERATED_DIR`; if isolated, #3 cleanly falls back to lock-hold + discard-result without claiming mid-step abort.
- **#8 (`server.py` `_dispatch_image`)**:
  - Delete all `inspect.signature` probing across `image_runner`, `generate_image_on_gpu`, and `image_backend.generate`. Use explicit canonical dispatch calls: in-process `image_runner` and `image_backend.generate` receive `(scene=..., user_name=..., request_id=..., is_selfie=..., session_id=..., cancel_token=..., **kwargs)`, whereas `@spaces.GPU` `generate_image_on_gpu` receives `(scene=..., user_name=..., request_id=..., is_selfie=..., session_id=..., **kwargs)` **without** `cancel_token` (constructing its own file-backed token from `(session_id, request_id)`). Update any test stub in `tests/` whose signature omitted canonical parameters or `**kwargs`.

#### Step A4 — Intent Routing Ambiguity, False Positives, Length Cap, & Parser Article (#2, #9, #13)
- **#13 (`chat_core.py` length cap)**:
  - Enforce a `2000`-character truncation (`_MAX_INTENT_CHARS = 2000`) on normalized input inside `classify_image_intent` and `ONNXIntentClassifier.classify` BEFORE running regexes and ONNX tokenization so 10,000-character inputs classify well under `0.10s` (`test_f4_b2_extreme_length_message_no_redos`). Verify `validate_conversation`'s existing `500`-char chat limit remains intact.
- **#2 (`chat_core.py` `ImageIntent.AMBIGUOUS` & personal-photo false positives)**:
  - Extend `_USER_OWN_PHOTO_RE` and `classify_image_intent` personal-photo filter to reject third-person / archival / user-owned photo statements including `"print out some photos"`, `"photos from my family vacation"`, `"photo exhibition"`, `"camera settings"`, `"photo album"`, `"photographer"`, `"photography"`, returning `ImageIntent.NONE` (`is_explicit=False`).
  - Restore **`ImageIntent.AMBIGUOUS`**: when `_AMBIGUOUS_PHOTO` matches (`photo`, `selfie`, `picture`, `pic`, `snap`, `tasveer`, `portrait`), AND it is **not** a negation, boundary, personal-photo ownership mention, follow-up, slash command, or explicit request (i.e. lacking an explicit request verb / second-person possessive like `"of you"` / `"of yours"` / `"of shruti"` / `"your selfie"` / Hindi `"apni"` request — matching e.g. `"photo?"`, `"selfies"`, `"do you like taking photos?"`, `"what kind of pictures do you have?"`, `"photos are cool"`, `"take a portrait photo"`, `"quick selfie in bedroom"`), return `IntentResult(ImageIntent.AMBIGUOUS, "", is_explicit=False, is_followup=False, is_selfie=("selfie" in text))` cleanly BEFORE calling/accepting ONNX `IMAGE_GENERATION`, so `validate_conversation` (lines 573–578) activates its clarification prompt (`"asking for clarification"`) and zero images are generated.
  - Also reconcile `"send a picture of yourself standing in rain"` -> `"selfie"` vs `"picture of yourself"` `is_selfie` consistency cleanly (`picture/photo/selfie of yourself` with `"yourself"` defaults `is_selfie=True` unless `"portrait"` is stated — matching `test_adversarial_intent.py:343`!).
- **#9 (`chat_core.py` article synthesis & `server.py` ack grammar)**:
  - Fix `chat_core.py:446` (`f"in {struct.location}"`) using an article helper (e.g., `"in a retail store"`, `"in a grocery store"`, `"in a shopping mall"`, `"in an office meeting room"` while leaving `"poolside"` / `"autumn leaves"` cleanly phrased), normalize `"on a store"` -> `"in a retail store"`, and align `server.py` `/chat` & exception ack templates (`test_server.py:177` & `test_onnx_intent_classifier.py:125` updated in A5 to expect `"in a retail store"`).

#### Step A5 — Green Test Suite, Lint Clean, & Cache-Reset Fixtures (#1, #15)
- **#1 (`tests/` stale expectations + `ruff check .` = 0)**:
  - Reconcile stale SD1.5-era assertions across `tests/test_adversarial_intent.py` and `tests/test_adversarial_scene_composition.py` (`'one arm extended holding the phone'` -> `'arm extended holding the phone'`, `'natural candid portrait'` -> `'candid portrait'`) to match canonical runtime prompts while keeping semantic assertions intact, and update `test_server.py:177` + `test_onnx_intent_classifier.py:125` for canonical `"in a retail store"`.
  - Fix AST import check in `tests/test_adversarial_v3_m1_2.py::_extract_first_import` to sort statements by `lineno` across `Try`/top-level nodes so `try: import spaces` at line 5 of `server.py` is recognized as the first import cleanly.
  - Fix or exclude any remaining `ruff check .` lint issues across `scripts/` and tests so `ruff check .` exits `0`.
- **#15 (`tests/test_onnx_intent_classifier.py`, `tests/test_structured_scene.py`, `conftest.py`)**:
  - Add clean cache/singleton reset helpers or `autouse`/targeted fixtures resetting `_GLOBAL_INTENT_CLASSIFIER` and provider/registry caches between tests so tests are strictly order-independent both standalone and in full `pytest tests/`.
- **Run Milestone A Hard Gate**.

---

### Milestone B: Browser Auth Transport & Single-Source Intent (#7, #12)

#### Step B1 — Deprecate URL `?token=`, Add `Authorization: Bearer` + `Blob` Rendering (#7)
- **Server (`server.py` `view_authorized_image`)**:
  - Accept capability token via `Authorization: Bearer <token>` header FIRST, falling back to deprecated `?token=` / `?session=` query parameters for **one transitional release** (allowing existing external scripts to continue working).
  - Set `Referrer-Policy: no-referrer` on all responses serving/referencing private images (plus `Cache-Control: private, no-store` on image binary responses), and emit `Deprecation: true` (RFC 8594 header) when query-param `?token=` auth is used, logging token-transport counts (without logging secrets) so access logs can confirm script usage before Milestone B-followup / C removal.
  - Note: Keep `url` + explicit `token` field in `/api/image` & `/generate_image` JSON responses.
- **Frontend (`static/app.js`)**:
  - Load private `/api/image/view/{image_id}` images via `fetch('/api/image/view/' + image_id, { headers: { Authorization: 'Bearer ' + data.token } })` -> `await res.blob()`.
  - **Blob retention lifecycle (minor call)**: Keep fetched `Blob`s stored cleanly in a bounded `Map` keyed by `image_id` (capped at `20` entries, matching `state.gallery`, revoking/dropping the oldest entry when evicted) rather than retaining server-URL strings that expire after server TTL (`7200s`). Mint a fresh `URL.createObjectURL(blob)` per render target (`chat <img>`, `lightboxImg`, `memoriesGrid`), revoke each ObjectURL strictly on element unmount / replacement (`closeLightbox`, `closeMemories`, retry replacement), download **directly from the `Blob`** on `⬇ Save` (one temporary ObjectURL revoked right after click), and clear + revoke all blobs in `handleReset()`.
  - Fall back to `img.src = data.url` ONLY for external HTTP fallback URLs (when `IMAGE_FALLBACK_ENABLED` is explicitly enabled).
  - Verify visually in a real browser against the live HF Space iframe (confirming zero mixed-content/cookie issues and zero `?token=` requests from browser clients).

#### Step B2 — Remove Duplicated JS Intent Regexes, Use Server `/api/image/intent` (#12)
- **Frontend (`static/app.js`)**:
  - Delete the duplicated regex classifier block (`classifyUserImageIntent` regex forest for `photoNegative`, `hindiNegative`, `sceneMatch`, `englishPortrait`, `englishSelfie`, `hindiSelfie`).
  - Keep a tiny, fail-closed **pre-filter cue** (e.g., `/^(?:\/(?:selfie|imagine|photo|pic)\b)/i` or cheap keyword/photo-cue regex matching `photo|selfie|pic|picture|snap|portrait|tasveer|image|look like|undress|naked|bikini|lingerie|...` plus follow-up phrases) so ordinary text chats make **zero** `/api/image/intent` calls.
  - Only when the cheap pre-filter matches (or follow-up matches with recent photo history), call `POST /api/image/intent` (with `{ message, history }`) **failing closed** (`{ is_explicit: false }` on HTTP error/timeout/non-JSON) and use the server's exact `intent`, `is_explicit`, `scene`, and `is_selfie` for photo dispatch!
  - Update `tests/multimodal-lifecycle.mjs` to mock/verify the cheap cue gate + `/api/image/intent` fetch fail-closed path rather than duplicated regex tables.
- **Run Milestone B Hard Gate + live browser verification**.

---

### Milestone C: Release Process Gate & Documentation Accuracy (#10, #11)

### Step C1 — Fail-Closed Deployment Verification Gate (`scripts/deploy.py`, #10)
- Update `scripts/deploy.py --publish` to enforce:
  1. **Pre-upload local gate**: run `ruff check .`, `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs`, and `pytest tests/` via subprocess before uploading; abort (`sys.exit(1)`) on any failure (no silent bypass).
  2. **Post-upload live smoke gate**: wait for target SHA to reach `RUNNING`, hard-gate on `GET /health`, one live `/chat` turn, and one live `/generate_image` request + authorized fetch, failing closed (`return 1`) instead of logging `gpu_smoke_test="not performed by deployment script"`. Treat live cross-process ZeroGPU file-cancel probe as an informative startup canary/warning (since cold-start queue timing varies), while the deterministic `max_concurrent_dispatches == 1` cancellation overlap gate is strictly enforced locally in `pytest tests/`.

#### Step C2 — Align Documentation (`PROJECT.md`, `VERIFICATION.md`, #11)
- Rewrite `PROJECT.md` to accurately reflect `IMAGE_PROVIDER='moss'` (`OpenMOSS-Team/MOSS-Image-SFT`), Free-Pose `prompt_only` default, opt-in `armV5`, companion guardrails around an uncensored base + uncensored image LoRAs, current branch/Space flow, file-backed cancel + client-IP rate limiting, and verified green test counts.
- Update `VERIFICATION.md` to match the live `MOSS-Image-SFT` architecture, Bearer/Blob + deprecated `?token=` capability security, `AMBIGUOUS` clarification behavior, and post-Milestone-C live benchmark/test results.
- **Run Milestone C Hard Gate**.

---

## 5. Calls Made & Open Live-Space Checks
- **Verified locally**: Inspected cached `OpenMOSS-Team/MOSS-Image-SFT` `pipeline_moss_image.py` lines 409–425: confirmed `self.scheduler.step(...)` is looked up dynamically on every loop iteration (not bound/cached or compiled), making per-call scheduler wrapping viable for mid-step cancellation on `prompt_only`.
- **Minor call settled — `Blob` lifetime (B1)**: Retain fetched `Blob`s in a 20-item `Map` keyed by `image_id`, mint fresh ObjectURLs per render target, revoke on unmount/replacement/`handleReset()`, and download directly from the `Blob` on Save.
- **Minor call settled — Cancel gate split (A Gate / C1)**: Enforce `max_concurrent_dispatches == 1` deterministically in local `pytest`; run live `/health`, `/chat`, and `/generate_image` as hard deploy gates and live shared-filesystem cancellation as a warning/canary.
- **#4**: Use **rightmost** `X-Forwarded-For` hop when present (HF reverse proxies append the true client hop), falling back to `request.client.host`. Verify live HF proxy headers during Milestone A smoke.
- **C1 rollback**: Note that post-upload live smoke runs *after* `api.upload_folder`; C1 either records/restores the previous Space SHA on live smoke failure or fails closed with explicit manual rollback command.
