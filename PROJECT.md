# Project: Shruti Soft Chat — Hardened Multimodal AI Companion on ZeroGPU

## Positioning & Product Scope

Shruti Soft Chat is an AI companion / girlfriend chatbot paired with uncensored on-demand image generation, deployed to the public Hugging Face ZeroGPU Space `Umranz/Shruti-Soft-Chat` (`zero-a10g`) from branch `codex/zerogpu-chat`.

- **Conversational Core (`Umranz/Shruti-Soft-2.6b`)**: Built on an uncensored LFM2 merged checkpoint (`revision: 357f92045a5cef5aa71b875e8f17e64bff37f320`), wrapped in strict companion guardrails inside `chat_core.py` (`validate_conversation`, `select_tone`, `prepare_prompt`). Shruti stays within personal conversation, emotional support, everyday experiences, and non-graphic romance while warmly redirecting coding, debugging, homework, factual Q&A, translation, research, and work deliverables.
- **Image Core (`OpenMOSS-Team/MOSS-Image-SFT`)**: Production default `IMAGE_PROVIDER="moss"` (`MOSSImageProvider`), pairing Free-Pose/Scene generation (`prompt_only` default) with uncensored, beauty, realism, DMD Turbo, and TOFU outfit LoRAs, plus an explicit opt-in identity-locked reference edit mode (`armV5`).

---

## System Architecture

### 1. Decoupled Startup & Conversational Engine (`server.py`, `inference.py`, `chat_core.py`)
- **ZeroGPU Bootstrap**: `server.py` imports `spaces` before PyTorch, Transformers, or `inference`, configures logging (`httpx`/`httpcore` throttled to `WARNING` so ZeroGPU credential query parameters are never logged), and starts with `load_runtime()` followed by CPU `ONNXIntentClassifier` preloading and non-blocking `load_image_runtime(provider_name=provider)`. Chat remains operational even if image initialization fails, and `generate_image_on_gpu()` lazily initializes `image_runtime` if needed.
- **Merged LFM2 Loading (`inference.py`)**: Downloads pinned `MERGED_FILES` to `HF_HOME/shruti-merged/<MODEL_REVISION>`, rejects unexpected `adapter*` files, loads `AutoTokenizer` and `AutoModelForCausalLM` with `trust_remote_code=False`, `bfloat16`, `attn_implementation="sdpa"`, and `use_safetensors=True`, verifies `model.config.model_type == "lfm2"`, and moves the model to CUDA at startup.
- **Token Budgeting & Generation Limits (`chat_core.py`, `inference.py`)**:
  - User message limit: `1..500` characters (`#chat-input` `maxlength="500"` and `validate_conversation`).
  - Display name limit: `<= 30` characters.
  - History limit: up to `50` complete alternating user/assistant pairs (`<= 100` items, `<= 16384` chars per entry), retained in browser tab memory only.
  - Exact `4096`-token context budget (`MAX_CONTEXT = 4096`), reserving `256` new tokens (`MAX_NEW_TOKENS = 256`), `temperature=0.75`, `top_p=0.9`, `repetition_penalty=1.05`, and a `GENERATION_SECONDS = 45` wall-clock cap inside `@spaces.GPU(size="large", duration=60)`.
- **Tone & Companion Guardrails (`chat_core.py`)**: `select_tone()` derives `casual`, `affectionate`, `playful`, or `romantic` from the user message (ignoring quoted spans/code and respecting `_BOUNDARY` / `_LANGUAGE_TASK`), allowing short affirmations to inherit from at most `3` recent user turns; `prepare_prompt()` recomputes tone whenever oldest turns are trimmed for context fit.

### 2. Image Generation Engine & Identity Modes (`image_backend.py`, `image_service.py`)
- **Production Default — `MOSSImageProvider` (`IMAGE_PROVIDER="moss"`)**:
  - **Model & Placement**: Loads `OpenMOSS-Team/MOSS-Image-SFT` (`MOSSImageTransformer` BF16, `AutoencoderKLFlux2` FP32, `MOSSImageScheduler`, `MOSSImagePipeline`). `MOSS_OFFLOAD_MODE` (`auto` | `resident` | `cpu_offload`) places weights directly on GPU when `>= 40 GB` VRAM or ZeroGPU is active, falling back to `enable_model_cpu_offload()` on OOM or smaller GPUs (`34.30 GB` co-resident peak with `Umranz/Shruti-Soft-2.6b` on 48 GB ZeroGPU `large`, `20.72 GB` CPU-offload fallback).
  - **Free-Pose / Scene Default (`prompt_only`, `identity_mode="auto"`)**: Default for all automatic chat photos and selfies (`832x1216`). `build_moss_prompt()` places the requested scene ahead of `SHRUTI_IDENTITY_PROMPT` (`SHRUTI_CANONICAL_PROMPT` alias) without cloning a reference crop, strips close-up/blur constraints when a specific scene is requested, and resolves LoRAs via `MOSSLoRALoader` (`MultiLoRALinear` FP32 delta accumulation across 42 transformer layers, handling omitted Layer 22 and all 4 LoRA key schemas):
    - **DMD Turbo LoRAs**: `turbo_8step_latest_f32` default (`8` steps, `guidance_scale=1.0`, `scale=0.7`, empty negative prompt), plus `turbo_8step_dmd2_f32`, `turbo_4step_v2_f32`, and `turbo_4step_v2_bf16`.
    - **Realism & Style LoRAs**: `realism_enhancer` (`Moss-RealismEnhancer-V1`, `scale=0.75` or `0.45` in NSFW), `beauty` (`axiomofmind/Moss-image-beauty-lora`, trigger `moss_beauty_style`, `scale=0.6`), and `nsfw_uncensored` (`axiomofmind/Moss-image-nsfw-uncensored-lora`, trigger `moss_xvstyle`, `scale=0.9`).
    - **Sarcastic TOFU Outfit LoRAs**: `patakha_koli_dress`, `choli_and_saya`, `desi_sensual_vibes`, `desi_gajra_attire`.
    - **Opt-In Full DiT Checkpoints**: `refined_realism_8step_ckpt` (`3013588`, `8` steps, `CFG=3.0`) and `finalcut_fp16_ckpt` (`3015709`, `20` steps, `CFG=3.0`), both using `uncond_skip_layers=(22,)`.
    - **Graceful Civitai Degradation**: `resolve_moss_assets()` uses `CIVITAI_API_KEY` when present and degrades cleanly to Hugging Face-only assets when absent (unless `MOSS_REQUIRE_CIVITAI=true`).
  - **Identity-Locked Reference Mode (`armV5`, explicit opt-in)**: Activated explicitly via `identity_mode="armV5"` / `"edit"` / `"identity_locked"` or `loras=["armV5", ...]`. Uses `akhaliq/MOSS-Image-Edit-HQ` (`weights/armV5/armV5.safetensors`) with `static/shruti_identity_facecrop.png` (`get_reference_image_path()` prefers `shruti_identity_facecrop.png`, then `shruti_identity.png`, then `Shruti.jpeg`) via `MOSSImageEditPatch` (`1024x1024`, `Picture 1:` VLM conditioning + `ref_latents`). Mutually exclusive with the `beauty` LoRA.
- **Non-Default Opt-In & Test Providers**:
  - `QwenImage21Provider` (`IMAGE_PROVIDER="qwen"`): GGUF DiT (`KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF` — `qwen-image-2.1-UC-Q8_0.gguf`), BF16 VAE, and CPU-offloaded Qwen3-VL INT8 text encoder.
  - `RealisticVisionV51Provider` (`IMAGE_PROVIDER="sd15"` or `"realistic_vision"`): Legacy opt-in SD 1.5 FP16 (`SG161222/Realistic_Vision_V5.1_noVAE`) + `stabilityai/sd-vae-ft-mse` + optional IP-Adapter Plus Face fallback.
  - `MockImageProvider` (`IMAGE_PROVIDER="mock"` or `IMAGE_MOCK=true`): Strictly for offline CI/unit tests (`allow_synthetic_mock`), blocked in production (`SPACE_ID` / `PRODUCTION=true`) unless `TESTING` or `CI` is set.
- **Third-Party Cloud Fallback Disabled by Default**: `ImageConfig.fallback_enabled` and `IMAGE_FALLBACK_ENABLED` default to `False` / `"false"` so external `image.pollinations.ai` fallback never activates unless explicitly enabled.
- **Private Storage, Validation & Thread Safety**:
  - `ImageService.call_count` updates are serialized under `self._cache_lock`.
  - Generated images are written to unmounted `.cache/private_generated/` (`PRIVATE_GENERATED_DIR`, `TTL_SECONDS = 7200`), validated via `verify_image_output(..., min_size=1024)` (checking `PNG_MAGIC` or `WEBP_RIFF_MAGIC` + `WEBP_FORMAT_MAGIC`), tracked in `.cache/image_registry.json` via atomic file replacement, cached in a `256`-entry `(session_id:request_id)` idempotency cache, and protected by 256-bit `secrets.token_urlsafe(32)` capability tokens.

### 3. Shared GPU Concurrency & Cancellation (`server.py`, `image_backend.py`)
- **Serialization**: Both `@app.api(name="chat", concurrency_limit=1, concurrency_id="gpu_execution")` and `@app.api(name="generate_image", concurrency_limit=1, concurrency_id="gpu_execution")` plus `POST /api/image` share `gpu_gate` (`asyncio.Lock`) inside `SharedGPUScheduler`.
- **Shielded Worker Join & Lock Retention**: `SharedGPUScheduler` holds `self._gpu_lock` across `worker_task = asyncio.create_task(asyncio.to_thread(...))`. On `asyncio.CancelledError` (including Gradio Stop), it marks the job `ImageJobState.CANCELLED`, sets `cancel_event`, touches the cancel flag file, and joins `_join_thread_task(worker_task)` inside `anyio.CancelScope(shield=True)` before releasing `_gpu_lock`.
- **Mid-Step Diffusion Cancellation**:
  - `MOSSImageProvider.generate()` wraps `self.pipe.scheduler.step` per call (for `prompt_only`, restoring `orig_step` in `finally`), checking `cancel_token.is_set()` before every denoising step and raising `GenerationCancelled` (`MOSSImageEditPatch.generate()` checks `cancel_token` each timestep loop).
  - `ImageRuntime.generate()` handles `GenerationCancelled` in a dedicated `except` block: unlinks any partial file on disk and omits the aborted entry from `_idempotency_cache` and `_image_registry`.
- **Cross-Process `@spaces.GPU` Cancellation & Bounded Job Registry**:
  - `_dispatch_image` uses canonical parameter passing without `inspect.signature` probing and strips unpicklable objects (`cancel_token`, `threading.Event`, `asyncio.Event`, `asyncio.Lock`, `_FileCancelToken`) before crossing `@spaces.GPU` IPC.
  - `server.py` derives a hashed file path `_cancel_flag_path(session_id, request_id)` -> `PRIVATE_GENERATED_DIR / f".cancel_{sha256(f'{clean_sess}\\0{clean_req}')}"`, cleared only after acquiring `_gpu_lock`, refcounted via `_cancel_path_refs` under `_cancel_ref_lock` across overlapping/retried jobs, and read inside `generate_image_on_gpu()` through `_FileCancelToken`.
  - `SharedGPUScheduler.register_job()` bounds `self._jobs` to `_MAX_SCHEDULER_JOBS = 512` (purging terminal `COMPLETED` / `FAILED` / `CANCELLED` jobs first, then oldest entries).

### 4. Intent Routing, Security Boundaries & Frontend Lifecycle (`chat_core.py`, `server.py`, `static/`)
- **Single-Source Intent Classification (`chat_core.py`, `POST /api/image/intent`)**:
  - Inputs to `classify_image_intent()` and `ONNXIntentClassifier.classify()` are capped at `_MAX_INTENT_CHARS = 2000` before regex evaluation or ONNX tokenization.
  - `ONNXIntentClassifier` runs `Umranz/intent-classifier` on CPU (`CONFIDENCE_THRESHOLD = 0.85`, requiring `_VISUAL_CUE_RE`, with deterministic `_fallback_classify`).
  - `classify_image_intent()` handles `/selfie`, `/imagine`/`/photo`/`/pic`, English/Hindi negations and boundaries, 4-turn follow-up resolution, personal/archival photo exclusions (`_USER_OWN_PHOTO_RE`, e.g. vacation/print/exhibition mentions -> `ImageIntent.NONE`), bare/conversational photo nouns (`ImageIntent.AMBIGUOUS` -> warm clarification guidance without generating or falsely claiming a photo was sent), explicit request fast-paths, and grammatical scene formatting (`_canonicalize_explicit_scene` / `_format_location_phrase`, e.g. `"in a retail store"`).
- **Rate Limiting & Origin/CSRF Protection (`server.py`)**:
  - Dual sliding-window rate limits enforced on both `POST /api/image` and `@app.api(name="generate_image")`: `5` requests / `60s` per `(client_ip, session_id)` (`SHRUTI_RATE_LIMIT_SESSION`) and `12` requests / `60s` per `client_ip` (`SHRUTI_RATE_LIMIT_IP`, `SHRUTI_RATE_LIMIT_WINDOW=60.0`), extracting the rightmost non-empty `X-Forwarded-For` hop and bounding both maps to `<= 4096` keys (`_MAX_RATE_LIMIT_KEYS`).
  - `_validate_request_origin()` guards `POST /api/image` and `POST /api/image/cancel/{job_id}`, rejecting `Sec-Fetch-Site: cross-site` or mismatched `Origin`/`Referer` with `403`, allowing `Origin: null` only when `Sec-Fetch-Site` is `same-origin` or `same-site` (sandboxed HF Space iframes), and permitting missing-`Origin` REST clients.
  - Per-job `cancel_token = secrets.token_urlsafe(24)` is returned only on transient `register_job()` / `schedule_image_generation()` response copies (stripped from `record["result"]` and `GET /api/image/status/{job_id}`) and verified via `secrets.compare_digest` on `POST /api/image/cancel/{job_id}`.
- **Browser Auth Transport & Blob Lifecycle (`static/index.html`, `static/app.js`)**:
  - `static/index.html` declares `<meta name="referrer" content="no-referrer" />` and loads `app.js?v=20261126-b2`; `GET /` and API responses emit `Referrer-Policy: no-referrer`.
  - `static/app.js` deletes duplicated client regex classifiers in favor of a lightweight cue pre-filter (`hasPhotoIntentCue`) + fail-closed `POST /api/image/intent` (with `5000ms` `AbortController` timeout), making `0` intent requests on ordinary casual chat turns.
  - Photo dispatch prefers `@gradio/client` `2.7.2` `/generate_image` (carrying HF Space ZeroGPU quota credentials), falling back to `POST /api/image` only on non-Gradio/non-quota transport failures.
  - `fetchAuthorizedImageBlob()` retrieves private images from `/api/image/view/{image_id}` using `Authorization: Bearer <token>` and `referrerPolicy: 'no-referrer'`, caching `Blob`s in `blobCache` (`MAX_IMAGE_BLOBS = 20`, matching `state.gallery`), minting fresh `ObjectURL`s for chat cards, Lightbox, Memories thumbnails, and `⬇ Save` downloads, and revoking them on retry replacement, `closeLightbox()`, `closeMemories()`, download completion, and `handleReset()`.

---

## Interface Contracts

### HTTP & Gradio Endpoints (`server.py`)
| Endpoint | Auth / Guards | Contract |
|---|---|---|
| `GET /` | `Referrer-Policy: no-referrer`, `Cache-Control: no-cache, no-store, must-revalidate` | Serves `static/index.html` |
| `GET /health` | Public anonymous JSON | Reports `status` (`ready`\|`not_loaded`), `model_loaded`, `image_model_loaded`, pinned `model`, `revision`, `gpu_allocation`, `max_context_tokens`, `max_new_tokens` |
| `@app.api(name="chat")` | `concurrency_limit=1`, `concurrency_id="gpu_execution"`, `gpu_gate` | Streams accumulated reply strings; short-circuits explicit photo requests with grammatical `_format_photo_ack()` |
| `@app.api(name="generate_image")` | `concurrency_limit=1`, `concurrency_id="gpu_execution"`, dual rate limits | Runs `SharedGPUScheduler` on `ImageRequest`, returning `{ status, job_id, image_id, url, token, caption, ... }` |
| `POST /api/image` | `_validate_request_origin`, dual rate limits, `No-Store` + `No-Referrer` | Accepts `ImageRequest`; returns completed payload or `{ status: "QUEUED", job_id, request_id, cancel_token }` when `wait=false` |
| `GET /api/image/status/{job_id}` | `Cache-Control: no-store`, `Referrer-Policy: no-referrer` | Returns lifecycle status (`QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`, `NOT_FOUND`) and metadata; strips `cancel_token` |
| `POST /api/image/cancel/{job_id}` | `_validate_request_origin` + `cancel_token` (`X-Cancel-Token` / query / JSON body) | `200` (`CANCELLED`), `409` on terminal `COMPLETED`/`FAILED`, `403` on missing/invalid/unknown job or token |
| `GET /api/image/view/{image_id}` | `Authorization: Bearer <token>` primary; deprecated `?token=` / `?session=` fallback (`Deprecation: true`) | `200` binary `.webp`/`.jpg` (`Cache-Control: private, no-store`, `Referrer-Policy: no-referrer`), `404` expired, `403` invalid/missing (no downgrade on invalid `Bearer`) |
| `POST /api/image/intent` | `Cache-Control: no-store`, `Referrer-Policy: no-referrer` | Classifies `{ message, history }` via `classify_image_intent()`; returns `{ intent, is_explicit, scene, is_followup, is_selfie }` |
| `GET /api/image/config` | `Cache-Control: no-store`, `Referrer-Policy: no-referrer` | Exposes `ImageService.status` (provider, `model_id`, `fallback_enabled`, loaded LoRAs, runtime state) |
| `GET` / `POST /api/visitors` | `Cache-Control: no-store`, UUID `visit_id` | Reads/records aggregate visits in private dataset `Umranz/Shruti-Soft-Chat-Stats` via `HF_VISITOR_TOKEN` |

### Core Data Contracts (`image_backend.py`)
- `ImageJobState(str, Enum)`: `QUEUED`, `RUNNING`, `COMPLETED`, `FAILED`, `CANCELLED`.
- `StructuredScene`: `subject`, `scene_type` (`"selfie"` \| `"portrait"` \| `"photo"`), `outfit`, `color`, `location`, `lighting`, `camera`, `identity`, `residual_attributes`.
- `CanonicalPhotoRequest`: `request_id`, `session_id`, `user_name`, `original_user_instruction`, `structured_scene`, `is_selfie`, `created_at`, `epoch`.

---

## Release & CI Deployment Gates (`scripts/deploy.py`, `scripts/smoke_space.py`)

- **Preflight (`--check-only`)**: Read-only validation verifying `Umranz` personal account login, account age `> 30` days, ZeroGPU slot availability, public Gradio `zero-a10g` target config, and strict `upload_manifest()` (`server.py`, `inference.py`, `chat_core.py`, `visitors.py`, `image_service.py`, `image_backend.py`, `requirements.txt`, `README.md`, and `static/` assets excluding `static/generated/` and `static/evaluation_*`).
- **Fail-Closed Publish (`--publish`)**:
  1. `run_pre_upload_checks()`: sequentially enforces `ruff check .`, `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs`, and `pytest tests/ --tb=short -q` before touching Hugging Face Hub.
  2. Captures `previous_sha`, uploads the validated manifest to `Umranz/Shruti-Soft-Chat`, and re-verifies target public/ZeroGPU config.
  3. Runs `smoke_space.run_smoke(generate=True, image=True, expected_commit=commit.oid, wait_timeout=360.0, verify_security_headers=True, canary_cancel=True)`:
     - `wait_for_space_running()`: polls `info.sha`, `runtime.raw["sha"]`, `_domains_ready()`, and terminal stages (`BUILD_ERROR`, `RUNTIME_ERROR`, `CONFIG_ERROR`, `PAUSED`).
     - `_fetch_health_with_retry()`: verifies anonymous `GET /health` `200`, `model_loaded=True`, and pinned `MODEL_ID` / `MODEL_REVISION` (retrying transient `502`/`503`/`504` and `TransportError` up to `30s` when waiting).
     - `_verify_security_headers()`: checks `Referrer-Policy: no-referrer` on `/` and `POST /api/image/intent` (`"photo?"` -> `ambiguous`, explicit store selfie -> `is_explicit=True`).
     - `_run_chat_smoke()` & `_run_image_smoke()`: runs two-turn `"marigold"` recall on `/chat` and `/generate_image` (`wearing a green saree`) followed by `Authorization: Bearer` fetch of `/api/image/view/{image_id}` (`200`, `Referrer-Policy: no-referrer`, `> 1024` bytes).
     - `_run_cancel_canary()`: non-fatal best-effort async `POST /api/image` + `POST /api/image/cancel/{job_id}` startup probe.
  4. On any live smoke failure, `rollback_space()` restores `previous_sha` (stripping `.cache`/`.huggingface`/`.git` metadata) and exits non-zero.

---

## Code Layout

- `server.py`: FastAPI/Gradio ZeroGPU server, `SharedGPUScheduler`, origin/CSRF & `cancel_token` checks, dual rate limiting, file-backed cancel flags, Bearer/deprecated-query image view, decoupled startup.
- `inference.py`: Pinned LFM2 merged-model loader and `GENERATION_SECONDS = 45` cancellable streaming runtime.
- `chat_core.py`: Companion guardrails, tone selection, exact `4096`-token context trimming, `2000`-char-capped intent routing (`ImageIntent`), `ONNXIntentClassifier`, and grammatical location/scene formatting.
- `image_backend.py`: `MOSSImageProvider` (`prompt_only` default + opt-in `armV5`), `MOSSLoRALoader` / `MultiLoRALinear`, `MOSSImageEditPatch`, `StructuredScene`, `CanonicalPhotoRequest`, `ImageJobState`, `ImageRuntime`, `GenerationCancelled`, opt-in `QwenImage21Provider` / `RealisticVisionV51Provider`, test-only `MockImageProvider`.
- `image_service.py`: `ImageConfig` (`IMAGE_PROVIDER="moss"`, `IMAGE_FALLBACK_ENABLED="false"`), thread-safe `ImageService` caching, capability-token private storage helpers.
- `visitors.py`: Durable aggregate page visit store backed by private dataset `Umranz/Shruti-Soft-Chat-Stats`.
- `static/`: `index.html`, `app.js`, `visitors.js`, `animations.js`, `styles.css`, `shruti_identity_facecrop.png`, `shruti_identity.png`, `Shruti.jpeg`.
- `scripts/`: `deploy.py` (preflight, fail-closed publish gate, rollback), `smoke_space.py` (Space readiness + live `/health`, `/chat`, `/generate_image`, `Bearer` view, cancel canary), `test_live_security.py` (env-configured `SHRUTI_TEST_IMAGE_ID` / `SHRUTI_TEST_TOKEN` traversal & token probes).
- `tests/`: Comprehensive Python (`pytest`) and JavaScript (`node --test`) verification suites (`tests/frontend-lifecycle.mjs`, `tests/multimodal-lifecycle.mjs`, `tests/test_server.py`, `tests/test_moss_provider.py`, `tests/test_deployment.py`, `tests/test_onnx_intent_classifier.py`, `tests/test_challenger_v4_m1_empirical.py`, etc.).
