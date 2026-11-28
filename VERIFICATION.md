# Verification — Shruti Soft Chat Production Hardening (MOSS-Image-SFT on ZeroGPU)

This document records the engineering verification state for `Umranz/Shruti-Soft-Chat` on branch `codex/zerogpu-chat`, covering Milestones A, B, and C (including the live Gate C fail-closed `deploy.py --publish` run).

---

## 1. ZeroGPU Dual-Model & Intent Architecture

- **Hardware & Runtime**: Hugging Face Space `Umranz/Shruti-Soft-Chat` configured for `zero-a10g` (`@spaces.GPU(size="large")` up to 48 GB VRAM) with `gradio==6.31.0` pinned in `requirements.txt`.
- **Model A (Text Companion)**: `Umranz/Shruti-Soft-2.6b` (pinned revision `357f92045a5cef5aa71b875e8f17e64bff37f320`), native LFM2 safetensors in `bfloat16` + SDPA, `MAX_CONTEXT = 4096`, `MAX_NEW_TOKENS = 256`, `GENERATION_SECONDS = 45` inside `@spaces.GPU(size="large", duration=60)`, wrapped in `chat_core.py` companion guardrails.
- **Model B (Production Image Default — `IMAGE_PROVIDER="moss"`)**: `OpenMOSS-Team/MOSS-Image-SFT` via `MOSSImageProvider` inside `@spaces.GPU(size="large", duration=120)`:
  - **Default Mode (`prompt_only`, `identity_mode="auto"`)**: Free-Pose/Scene `832x1216` generation with requested scene placed ahead of `SHRUTI_IDENTITY_PROMPT`, stacking DMD Turbo (`turbo_8step_latest_f32` default, 8 steps, `CFG=1.0`), `realism_enhancer`, `beauty` / `nsfw_uncensored`, and TOFU outfit LoRAs via `MOSSLoRALoader` (`MultiLoRALinear` FP32 accumulation).
  - **Identity-Locked Opt-In (`armV5`)**: Explicit `identity_mode="armV5"` / `"edit"` / `"identity_locked"` or `loras=["armV5"]` using `akhaliq/MOSS-Image-Edit-HQ` + `static/shruti_identity_facecrop.png` (`1024x1024`, mutually exclusive with `beauty`).
  - **VRAM Budget**: `34.30 GB` co-resident peak with `Umranz/Shruti-Soft-2.6b` on 48 GB ZeroGPU `large`, with `20.72 GB` `enable_model_cpu_offload()` fallback.
  - **Non-Default / Disabled Fallbacks**: `qwen` (`KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF`) and `sd15` (`SG161222/Realistic_Vision_V5.1_noVAE`) are opt-in only; `MockImageProvider` is strictly test/CI-only (`IMAGE_MOCK=true`); `IMAGE_FALLBACK_ENABLED` defaults to `"false"` (external Pollinations cloud fallback off by default).
- **CPU Intent Classifier**: `Umranz/intent-classifier` (`ONNXIntentClassifier`, CPU `ORT`, `CONFIDENCE_THRESHOLD = 0.85`, `_MAX_INTENT_CHARS = 2000`) preloaded at startup in `server.py`.

---

## 2. Concurrency, Shielded Lock Retention, & Mid-Step Cancellation

- **Shared GPU Serialization**: `/chat` and `/generate_image` share `concurrency_limit=1, concurrency_id="gpu_execution"`, coordinated with `POST /api/image` through `SharedGPUScheduler` and `gpu_gate` (`asyncio.Lock`).
- **Deterministic Cancellation Non-Overlap**:
  - Verified in `tests/test_challenger_v4_m1_empirical.py::test_cancel_running_job_holds_gpu_lock_until_worker_exits`: cancelling `job1` while `job2` is queued asserts `max_concurrent_dispatches == 1` (`job2` never enters until `job1`'s worker thread exits under `anyio.CancelScope(shield=True)`).
  - Direct asyncio task cancellation (`Gradio` Stop semantics) verified in `test_task_cancel_gradio_stop_transitions_cancelled_and_holds_lock`.
- **Mid-Step MOSS Cancellation & Uncached Cleanup**:
  - Verified in `tests/test_moss_provider.py::test_moss_prompt_only_scheduler_step_abort_and_uncached_cleanup`: an 8-step fake scheduler cancelled after step 2 executes only 2 steps, raises `GenerationCancelled`, leaves zero partial files on disk, and writes nothing to `_idempotency_cache` or `_image_registry`.
- **Cross-Process `@spaces.GPU` File Cancel & Bounded Registry**:
  - `_dispatch_image` strips unpicklable synchronization primitives before `@spaces.GPU` IPC; `server.py` signals cancellation via refcounted `.cancel_<sha256(session_id\0request_id)>` files under `PRIVATE_GENERATED_DIR` (`tests/test_server.py::test_cancel_file_isolated_by_session_id`, `tests/test_server.py::test_canonical_dispatch_omits_cancel_token_on_zerogpu_and_uses_file_flag`, `tests/test_challenger_v4_m1_empirical.py::test_double_cancel_queued_retry_preserves_cancel_flag_for_inflight_worker_without_orphan`).
  - `SharedGPUScheduler._jobs` is capped at `_MAX_SCHEDULER_JOBS = 512` (terminal-first eviction) and `ImageService.call_count` updates are protected by `_cache_lock`.

---

## 3. Auth Transport, Origin Guards, Rate Limiting, & Intent Accuracy

- **Private Image Access (`GET /api/image/view/{image_id}`)**:
  - Images are stored in unmounted `.cache/private_generated/` (`TTL_SECONDS = 7200`, `verify_image_output` > 1024 bytes `.webp`/`.png`).
  - Primary transport uses `Authorization: Bearer <token>` returning `200` with `Cache-Control: private, no-store` and `Referrer-Policy: no-referrer`.
  - Transitional `?token=` / `?session=` query authentication remains supported solely as a deprecated fallback emitting `Deprecation: true`; wrong or empty `Authorization: Bearer` headers are rejected with `403` without downgrading to `?token=` (`tests/test_server.py::test_view_authorized_image_bearer_auth_and_deprecated_query_headers`).
- **Browser Blob / ObjectURL Lifecycle (`static/index.html`, `static/app.js`)**:
  - `<meta name="referrer" content="no-referrer" />` and `app.js?v=20261126-b2` load private images via `fetchAuthorizedImageBlob()` (`Authorization: Bearer` + `referrerPolicy: 'no-referrer'`), retain up to `20` `Blob`s in `blobCache`, mint/revoke `ObjectURL`s on retry, `closeLightbox()`, `closeMemories()`, Blob download, and `handleReset()`, and never place `?token=` in DOM attributes or browser fetches (`tests/multimodal-lifecycle.mjs`).
- **Origin/CSRF & Per-Job `cancel_token` Guards**:
  - `POST /api/image` and `POST /api/image/cancel/{job_id}` enforce `_validate_request_origin()` (`403` on cross-site `Origin`/`Referer`/`Sec-Fetch-Site`; `Origin: null` allowed only when `Sec-Fetch-Site` is `same-origin` or `same-site` for sandboxed Space iframes; missing-`Origin` REST calls allowed).
  - `cancel_token` (`secrets.token_urlsafe(24)`) is required in constant time on `POST /api/image/cancel/{job_id}` (`403` invalid/missing, `409` on `COMPLETED`/`FAILED`, `200` `CANCELLED`) and stripped from `GET /api/image/status/{job_id}` (`tests/test_server.py::test_origin_and_cancel_token_guards_and_status_does_not_leak_token`).
- **Dual Sliding-Window Rate Limiting**:
  - Enforced across both `POST /api/image` and `@app.api(name="generate_image")`: `5 / 60s` per `(client_ip, session_id)` and `12 / 60s` per `client_ip` using the rightmost non-empty `X-Forwarded-For` hop, bounded to `<= 4096` keys (`tests/test_server.py::test_dual_window_rate_limit_blocks_rotated_sessions_and_gradio_endpoint`).
- **Single-Source Intent & Clarification Guard**:
  - `static/app.js` uses `hasPhotoIntentCue` + fail-closed `POST /api/image/intent` (0 intent calls on casual text; `2000`-char input cap in `chat_core.py`).
  - `ImageIntent.AMBIGUOUS` (`"photo?"`, `"selfies"`, etc.) routes to warm clarification without generating or falsely claiming a photo; personal/archival mentions (`"print out some photos"`, `"photos from my family vacation"`, `"photo exhibition"`, `"camera settings"`) return `ImageIntent.NONE`; store phrases normalize grammatically to `"in a retail store"` (`tests/test_onnx_intent_classifier.py`, `tests/test_server.py`).

---

## 4. Verification Matrix & Observed Evidence

### Local Suite Baseline (`codex/zerogpu-chat` — Milestone C Final Review Fix Wave)

| Check | Command | Observed Result |
|---|---|---|
| **Linter (`ruff`)** | `.\.venv\Scripts\python.exe -m ruff check .` | Exit `0` (`All checks passed!`) |
| **Frontend & Multimodal JS** | `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs` | Exit `0` (`27 pass, 0 fail`) |
| **Full Python Suite (`pytest`)** | `.\.venv\Scripts\python.exe -m pytest tests/ --tb=short -q` | Exit `0` (`592 passed, 2 skipped, 4 warnings, 576 subtests passed` in `231.80s`; the 2 pre-existing skips in `tests/test_adversarial_v3_m1.py` skip when optional local Qwen HF snapshot cache files are absent on disk) |
| **Deploy Gate Checks (`C1`)** | `.\.venv\Scripts\python.exe -m pytest tests/test_deployment.py tests/test_v3_e2e.py -v` | Exit `0` (`152 passed, 2 warnings, 28 subtests passed` covering pre-upload fail-closed gate, Windows `cp1252` UTF-8/ASCII fallback, `wait_for_space_running` + `runtime.raw["sha"]`/domain `READY`, transient `502`/`503`/`504` `/health` retry, `Bearer` image view verification + `cancel_token` redaction, empty auth-token normalization, cancel canary, and `rollback_space`) |
| **Preflight (`--check-only` @ `b90819c`)** | `.\.venv\Scripts\python.exe scripts/deploy.py --check-only` | Exit `0` (`mode="check-only"`, `published=false`, `stage="RUNNING"`) |

### Live Space Deployments (`Umranz/Shruti-Soft-Chat`, `zero-a10g`) Prior to Milestone C Publish

| Gate | Deployed Revision | Observed Live Evidence |
|---|---|---|
| **Gate A (Milestone A)** | Hub `1eeddbd4e667810621c0a3891b2bf1d691cfe4d6` (local `92ff447`) | Space `RUNNING` on `zero-a10g`; verified `GET /health`, `GET /api/image/config` (`moss`), `POST /api/image/intent` (`5/5`), `/chat`, `/generate_image` (`832x1216` `.webp`), CSRF `403`, completed-job cancel `409`, async cancel `200 CANCELLED`. |
| **Gate B (Milestone B — HTTP & Gradio)** | Hub `56d5c58690faa8725774d0c10481518c68a1b9b3` (local `0ad89bd`) | Space `RUNNING`; verified `GET /` (`Referrer-Policy: no-referrer`, `<meta name="referrer" content="no-referrer">`, `app.js?v=20261126-b2`), `/chat` `"photo?"` with no false photo claim, HF-authenticated `/generate_image` (`image_id: 904109a379b249adaf859383a33309d1`, `832x1216` `.webp`), `/api/image/view/` (`Authorization: Bearer` `200`, legacy `?token=` `200` + `Deprecation: true`, wrong/bare `Bearer` + valid `?token=` `403`), and `smoke_space.py --generate` (`marigold` two-turn recall passed). |
| **Gate B (Live Browser Scope)** | `https://umranz-shruti-soft-chat.hf.space` | Direct top-level browser run passed Steps 1–5 (`no-referrer`, `app.js?v=20261126-b2`, 0 console errors, 0 `?token=` leaks, 0 `/api/image/intent` calls on casual chat, `ambiguous` `"photo?"` with 0 photo cards, explicit selfie intent + clean `"ZeroGPU quota exceeded"` retry card on Step 6 under anonymous ZeroGPU quota). Embedded HF `<iframe>` inspection was blocked under browser Turbo `*` cross-site subframe redaction; full interactive `blob:`/`ObjectURL`/Lightbox/Memories/Download/Reset flows are verified in `tests/multimodal-lifecycle.mjs`. |
| **Gate C (Milestone C)** | Hub `56d5c58690faa8725774d0c10481518c68a1b9b3` (zero-manifest-diff from `4ff3745`) | `.\.venv\Scripts\python.exe scripts/deploy.py --publish` exited `0` (`"pre_upload_checks": "passed"`, `"gpu_smoke_test": "passed"`): pre-upload `ruff` (`0`), `node --test` (`27/27`), `pytest` (`592 passed, 2 skipped, 576 subtests passed`); Space `RUNNING` on `zero-a10g`; `anonymous_health_status: 200`; `security_headers` verified (`home_status: 200`, `ambiguous_intent: "ambiguous"`, `explicit_intent: "explicit_selfie"`); two-turn `marigold` `/chat` passed (`9.95s` / `1.61s` TTFT); `/generate_image` (`832x1216` `.webp`, `142,736` bytes, `Authorization: Bearer` view `200`, `Referrer-Policy: no-referrer`, `cancel_canary` non-fatal `409` warning). |

---

## 5. Automated Reproduction Commands

```powershell
# 1. Lint
.\.venv\Scripts\python.exe -m ruff check .

# 2. Frontend & multimodal JS lifecycle suite (27 tests)
node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs

# 3. Full Python suite
.\.venv\Scripts\python.exe -m pytest tests/ --tb=short -q

# 4. Read-only deployment preflight
.\.venv\Scripts\python.exe scripts/deploy.py --check-only

# 5. Fail-closed publish (runs lint + node tests + pytest, uploads, waits for RUNNING, runs live smoke, rolls back on failure)
.\.venv\Scripts\python.exe scripts/deploy.py --publish
```
