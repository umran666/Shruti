# Milestone B Production Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver Milestone B of the Shruti Soft Chat production hardening train (`#7`, `#12`, plus the two parked Milestone A review items and `AMBIGUOUS` prompt tightening): replace query-string `?token=` image URLs in the browser with `Authorization: Bearer` + bounded `Blob` / ObjectURL rendering and `Referrer-Policy: no-referrer`, deprecate `?token=` cleanly (`Deprecation: true`) for one transitional release, replace duplicated JS intent regexes with a cheap pre-filter cue + fail-closed `POST /api/image/intent`, and verify the live HF Space `<iframe>` flow in a real browser.

**Architecture:** Harden backend token/header/refcount handling (`server.py`, `image_service.py`, `chat_core.py`) first so both legacy script clients (`?token=`, emitting `Deprecation: true`) and browser `Bearer` `fetch` callers work cleanly while closing Milestone A's parked cancel-refcount and custom-header wrapper edge cases. Next, upgrade `static/index.html` and `static/app.js` to load private images via `Bearer` + 20-entry `Blob` cache + strict ObjectURL lifecycle revocation and delegate photo intent classification to `POST /api/image/intent`, then verify locally and inside the live Hugging Face Space `<iframe>`.

**Tech Stack:** Python 3.10, Gradio `6.31.0`, FastAPI/Starlette, Vanilla ES Browser JS (`fetch`, `Blob`, `URL.createObjectURL`, `URL.revokeObjectURL`, `AbortController`), Node `node:test`, `pytest`, `ruff`.

**Spec:** [2026-11-25-production-hardening-design.md](file:///c:/Users/shaik/Shruti/docs/superpowers/specs/2026-11-25-production-hardening-design.md)

## Global Constraints
- `spaces` MUST remain imported before `torch`/`transformers`/`diffusers`/`gradio` in `server.py` and `image_backend.py`.
- Keep `?token=` / `?session=` query authentication working on `GET /api/image/view/{image_id}` for this transitional release while prioritizing `Authorization: Bearer <token>`, emitting `Deprecation: true` (RFC 8594) and logging transport usage (without logging tokens) whenever query auth is used.
- Emit `Referrer-Policy: no-referrer` on `GET /`, `GET /api/image/view/{image_id}` (alongside `Cache-Control: private, no-store`), and `/api/image*` JSON responses, plus `<meta name="referrer" content="no-referrer" />` in `static/index.html`.
- Never depend on `SameSite` cookies inside Hugging Face's cross-origin Space `<iframe>`.
- Retain fetched image `Blob`s in a bounded `Map` keyed by `image_id` (`<= 20` entries, FIFO/oldest eviction), mint fresh ObjectURLs per render target (`chat <img>`, `lightboxImg`, `memoriesGrid`), revoke ObjectURLs strictly on retry replacement, `closeLightbox()`, `closeMemories()`, and `handleReset()`, and download directly from the `Blob` on `⬇ Save` without exposing `?token=` in DOM `src`/`href`.
- Delete duplicated JS intent classifier regexes in `static/app.js`; call `POST /api/image/intent` ONLY when a tiny pre-filter cue matches (zero extra requests for normal chat) and fail closed (`{ is_explicit: false }`) on network error, timeout, or non-JSON/error status.
- Preserve synchronous `finishTurn()` state updates (`state.history`, `state.active = null`, `updateControls()`) for Stop/Reset lifecycle safety while running the async `/api/image/intent` check against prior turn history and `state.epoch`.
- Milestone B hard gate: `pytest tests/` exits `0`, `ruff check .` exits `0`, `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs` exits `0`, live Space passes health/chat/image checks, and a real browser check inside `Umranz/Shruti-Soft-Chat` confirms `Authorization: Bearer` `Blob` image loads, zero `?token=` image requests, and working `/api/image/intent` flow.

---

### Task 1 (Step B1): Server Bearer Auth, Deprecation/Referrer Headers, & Parked Fixes (#7 + Ledger Rulings)

**Files:**
- Modify: `server.py:308-336`, `server.py:475-525`, `server.py:628-738`, `server.py:816-895`, `server.py:1040-1080`
- Modify: `image_service.py:299-368`, `image_service.py:397-410`
- Modify: `chat_core.py:720-728`
- Test: `tests/test_server.py`, `tests/test_challenger_v4_m1_empirical.py`, `tests/test_image_service.py`, `tests/test_on_demand_images.py`

**Interfaces:**
- Produces:
  - `GET /api/image/view/{image_id}` accepts `Authorization: Bearer <token>` first (`Bearer` takes precedence even if `?token=` is also present or invalid; if `Bearer` is malformed/empty, falls back cleanly or fails 403 without crashing), falls back to deprecated `?token=` / `?session=` with `Deprecation: true` response header + safe aggregate counter (`app.state.view_auth_counts = {"bearer": 0, "query_deprecated": 0}`) and info log (zero secret token values logged). All responses on `/`, `/api/image/view/{image_id}` (200, 403, 404), `/api/image`, `/api/image/status/{job_id}`, `/api/image/cancel/{job_id}` include `Referrer-Policy: no-referrer`; binary `200` view responses include `Cache-Control: private, no-store`.
  - `_save_private_image_bytes` in `image_service.py` returns `(image_id, private_url, capability_token)` or attaches `"token"` to `_generate_hf` / `_generate_custom` private image responses so all backend photo providers emit top-level `"token"` alongside `"image_id"` and `"url"`.
  - `_get_header()` (`server.py`) detects Gradio `Obj` (`type(headers).__name__ == "Obj"` & `gradio.route_utils` module) before callable `.items()`/`.get()` on generic non-`Mapping` `__dict__` objects, with final `vars(headers)` fallback.
  - `SharedGPUScheduler` uses thread-safe `_cancel_path_refs: dict[Path, int]` refcounting under a dedicated `threading.Lock` so queued-cancelled retry Attempt 2 never unlinks `.cancel_<sha256>` while Attempt 1 holds `_gpu_lock`, and final exit unlinks cleanly with zero orphan file.
  - `chat_core.py:721-726` strengthens `ImageIntent.AMBIGUOUS` system instruction with `"NEVER claim you just took, snapped, or sent a photo."` while keeping existing test phrases intact.

- [ ] **Step 1: Write failing tests covering #7 server headers/auth and parked fixes**
- In `tests/test_server.py`:
  - `test_view_authorized_image_bearer_auth_and_deprecated_query_headers`:
    - Verify `Authorization: Bearer <valid>` returns `200`, `Referrer-Policy: no-referrer`, `Cache-Control: private, no-store`, and NO `Deprecation` header (`app.state.view_auth_counts["bearer"] += 1`).
    - Verify wrong `Bearer` token returns `403` with `Referrer-Policy: no-referrer` (and even if `?token=<valid>`? Decide: explicit `Bearer` header takes priority if non-empty!).
    - Verify `?token=<valid>` returns `200` with `Deprecation: true` and `Referrer-Policy: no-referrer` (`query_deprecated += 1`).
    - Verify `GET /` (`homepage`), `POST /api/image`, `GET /api/image/status/{id}` emit `Referrer-Policy: no-referrer`.
  - Extend `test_get_header_and_rate_limit_handle_gradio_request_with_items_and_get_headers`: verify a custom non-`Mapping` class with `__dict__` AND callable `.items()` / `.get()` succeeds via `_get_header`.
- In `tests/test_challenger_v4_m1_empirical.py`:
  - `test_double_cancel_queued_retry_preserves_cancel_flag_for_inflight_worker_without_orphan`: Attempt 1 holds `_gpu_lock`, Attempt 2 registers same `(session_id, request_id)` in queue and is cancelled *before* Attempt 1 completes; verify `.cancel_<sha256>` remains on disk (`True`) until Attempt 1 exits, Attempt 1 sees `is_set() == True`, and `.cancel_<sha256>` is removed cleanly (`False`) once Attempt 1 exits (`_cancel_path_refs` reaches `0`). Also verify reverse completion order leaves zero orphan `.cancel_<sha256>`.
- In `tests/test_image_service.py` & `tests/test_on_demand_images.py`:
  - Verify `_save_private_image_bytes` / HF-Custom image responses include `"token"`, and `ImageIntent.AMBIGUOUS` prompt includes `"NEVER claim you just took, snapped, or sent a photo."`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py tests/test_on_demand_images.py -k "bearer_auth or custom_dict or double_cancel or _save_private or ambiguous" -v`
Expected: FAIL on missing `Bearer` support / missing `Deprecation` / missing `Referrer-Policy` / `_get_header` callable class / premature `.cancel_<sha256>` unlink / missing prompt guard.

- [ ] **Step 3: Implement Server Bearer Auth, Header Fixes, Refcounted Cancel Cleanup, & Prompt Guard**
- Update `server.py`, `image_service.py`, and `chat_core.py` minimally and cleanly.

- [ ] **Step 4: Run targeted tests & ruff to verify GREEN**

Run: `.\.venv\Scripts\python.exe -m ruff check server.py image_service.py chat_core.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py tests/test_on_demand_images.py; .\.venv\Scripts\python.exe -m pytest tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py tests/test_on_demand_images.py -v`
Expected: PASS (`0` errors, `0` failures).

- [ ] **Step 5: Commit Task B1**

```powershell
git add server.py image_service.py chat_core.py tests/test_server.py tests/test_challenger_v4_m1_empirical.py tests/test_image_service.py tests/test_on_demand_images.py
git commit -m "feat: add Bearer image view auth, Referrer-Policy/Deprecation headers, and cancel refcount"
```

---

### Task 2 (Step B2): Frontend Bearer + Blob Cache + Unified Server Intent (#7, #12)

**Files:**
- Modify: `static/index.html:1-20, 170-198`
- Modify: `static/app.js:30-45, 200-535, 640-675`
- Modify: `tests/multimodal-lifecycle.mjs`
- Modify/Verify: `tests/frontend-lifecycle.mjs`

**Interfaces:**
- Produces:
  - `static/index.html`: adds `<meta name="referrer" content="no-referrer" />`, updates `<script src="/static/app.js?v=20261126-b2" defer></script>`.
  - `static/app.js`:
    - `blobCache` (`Map<imageId, { blob, mimeType }>`) capped at `MAX_IMAGE_BLOBS = 20` (oldest entry deleted on overflow) + active ObjectURL tracking (`chatCardUrls`, `lightboxUrl`, `memoriesUrls`).
    - `fetchAuthorizedImageBlob(data)`: loads `/api/image/view/{id}` using `fetch(viewPath, { headers: { Authorization: 'Bearer ' + token }, referrerPolicy: 'no-referrer' })` -> `res.blob()`, storing in `blobCache` and returning an ObjectURL without ever putting `?token=` on an HTTP request or `<img>`/`<a>` DOM attribute; external HTTP URLs (`!/^\/api\/image\/view\//i.test(data.url)` when no capability token is needed) fall back directly to `data.url` with `referrerPolicy = 'no-referrer'`.
    - Strict ObjectURL lifecycle: revokes previous card ObjectURL on retry replacement; `openLightbox()` mints a fresh ObjectURL and `closeLightbox()` revokes it + clears `lightboxImg.src`; `updateMemoriesUI()` / `closeMemories()` mint per-render and revoke all drawer ObjectURLs on unmount/redraw; `lightboxDownload` click handler downloads directly from the stored `Blob` via one temporary ObjectURL revoked right after click (`href` remains `'#'`); `handleReset()` revokes every tracked ObjectURL and clears `blobCache`.
    - `hasPhotoIntentCue(message, history)`: tiny cheap pre-filter cue for slash commands and photo/appearance/NSFW keywords (+ follow-ups when recent history has a photo cue) so normal text turns send **0** `/api/image/intent` calls.
    - `async classifyUserImageIntent(message, history)`: returns `{ intent: 'none', is_explicit: false, scene: '', is_followup: false, is_selfie: false }` immediately when `hasPhotoIntentCue` is false; otherwise `POST /api/image/intent` with timeout/AbortController (`5000ms`), `referrerPolicy: 'no-referrer'`, and fail-closed fallback `{ is_explicit: false }` on any error/timeout/non-JSON response. Duplicated JS classifier regexes (`photoNegative`, `hindiNegative`, `followupPatterns`, `sceneMatch`, `englishPortrait`, `englishSelfie`, `hindiSelfie`) are deleted completely.
    - `finishTurn(turn, keepPartial)`: keeps synchronous `state.history` / `state.active = null` / `updateControls()` guarantees intact while scheduling async `classifyUserImageIntent(...)` when cue (or server ack fallback) matches, checking `state.epoch === turnEpoch` before dispatching `addPhotoMessage(...)`.

- [ ] **Step 1: Update JS tests first to capture #7 & #12 RED expectations**
- In `tests/multimodal-lifecycle.mjs`:
  - Replace duplicated regex-extraction tests with real `static/app.js` harness tests (mocking `fetch`, `URL.createObjectURL`, `URL.revokeObjectURL`, `Blob`, `DOM` via VM context like `frontend-lifecycle.mjs`):
    - Verify `hasPhotoIntentCue` / `classifyUserImageIntent`: ordinary messages (`"Hey, how was your day?"`, `"Hello Shruti, I love you so much!"`) trigger **0** `fetch('/api/image/intent')` calls.
    - Verify cue messages (`"Send me a selfie picture of yours on a store"`, `"photo?"`, `"I need to print out some photos from my family vacation."`, follow-up `"where is the photo?"` with photo history) call `POST /api/image/intent`, trust the server's response (`"in a retail store"` -> `is_explicit: true`, `"photo?"` -> `AMBIGUOUS`/`is_explicit: false` -> 0 photo cards), and **fail closed** (`is_explicit: false`, 0 cards) when `/api/image/intent` rejects or returns HTTP 500 or invalid JSON.
    - Verify deleted regex constants/functions no longer exist in `app.js` (`!/const\s+englishSelfie|const\s+hindiNegative|const\s+photoNegative/.test(jsContent)`).
    - Verify private image loading calls `fetch('/api/image/view/img_1', { headers: { Authorization: 'Bearer tok_1' } })` with **zero** `?token=` query string, caches up to `20` Blobs (evicting the oldest on the 21st), mints distinct ObjectURLs for chat card, lightbox, and Memories thumbnails, revokes ObjectURLs on retry replacement, `closeLightbox()`, `closeMemories()`, and `handleReset()`, and triggers Blob-backed download on `⬇ Save`.
    - Verify `New Chat` (`handleReset()`) cancels/ignores in-flight async `/api/image/intent` resolution from a previous epoch without adding a photo card.

- [ ] **Step 2: Run JS tests to verify RED**

Run: `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs`
Expected: FAIL on duplicated regexes, missing `Bearer` fetch / Blob cache / ObjectURL revocation / `/api/image/intent` call.

- [ ] **Step 3: Implement Milestone B frontend changes**
- Update `static/index.html` and `static/app.js` cleanly.

- [ ] **Step 4: Run JS + full Python tests & ruff to verify GREEN**

Run:
```powershell
.\.venv\Scripts\python.exe -m ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m pytest tests/ --tb=short
```
Expected: ALL pass (`0` errors, `0` JS failures, `0` pytest failures).

- [ ] **Step 5: Commit Task B2**

```powershell
git add static/index.html static/app.js tests/multimodal-lifecycle.mjs tests/frontend-lifecycle.mjs
git commit -m "feat: switch UI to Bearer blob image loading and unified /api/image/intent"
```

---

### Task 3 (Step B3 & Gate B): Final Review B, Publish, Live HF Iframe Browser Check, & Gate B

**Files:**
- Review package: `milestone-b-final-review.md` (`92ff447..HEAD`)
- Deploy & Live Verification: `Umranz/Shruti-Soft-Chat`

- [ ] **Step 1: Run Whole-Branch Final Review across Milestone B**
Generate review package from `92ff447..HEAD`, dispatch Milestone B Final Reviewer (`pro`), fix any findings in one wave + scoped re-review, re-run full local gate (`ruff check .`, `node --test`, `pytest tests/`).

- [ ] **Step 2: Publish Milestone B to `Umranz/Shruti-Soft-Chat`**
Run `.\.venv\Scripts\python.exe scripts/deploy.py --publish` and wait for target commit `stage == RUNNING`.

- [ ] **Step 3: Run HTTP API + Real Browser Live Verification (`browser` subagent)**
1. Verify `GET /`, `GET /api/image/view/{id}` (`Authorization: Bearer` 200 without `Deprecation`, `?token=` 200 with `Deprecation: true`, bad token 403, `Referrer-Policy: no-referrer`), `POST /api/image/intent`, and live `/health`.
2. Delegate to the `browser` subagent (`Model: "flash"`, escalating to user only if quota/login blocks) to open `https://huggingface.co/spaces/Umranz/Shruti-Soft-Chat` (or Space iframe + `https://umranz-shruti-soft-chat.hf.space`), inspect console & network requests, run `"Hey, how was your day?"` (0 `/api/image/intent` calls), `"photo?"` (0 photos), `"Send me a selfie picture of yours on a store"`, verify rendered photo `<img>` `src.startsWith('blob:')` (`naturalWidth > 0`, **0** `/api/image/view/...?token=` network URLs!), open Lightbox & Memories drawer, click Save, click `New Chat`, and verify screenshot visually.
3. Update ledger and report exact Gate B results before proceeding to Milestone C (`#10`, `#11`).
