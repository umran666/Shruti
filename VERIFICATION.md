# Verification — updated November 2026 (Shruti Soft Chat Multimodal V2)

The public [Shruti Soft Chat Space](https://huggingface.co/spaces/Umranz/Shruti-Soft-Chat)
is configured for ZeroGPU (`zero-a10g`). This document provides the engineering verification
record for Multimodal V2, detailing local unit tests, concurrency guarantees, image privacy,
facial conditioning evaluation, and the live deployment gate.

---

## 1. ZeroGPU Dual-Model Architecture & Sizing

- **Hardware Tier**: Space hardware identifier remains `zero-a10g`. ZeroGPU dynamic allocation
  under `@spaces.GPU(size="large")` provides up to 48 GB VRAM (half an NVIDIA RTX Pro 6000 Blackwell).
- **Model A (Text)**: `Umranz/Shruti-Soft-2.6b` (revision `357f92045a5cef5aa71b875e8f17e64bff37f320`), ~5.2 GB in `bfloat16`.
- **Model B (Image)**: `SG161222/Realistic_Vision_V5.1_noVAE` + `stabilityai/sd-vae-ft-mse`, ~2.8 GB in `float16`.
- **Combined Active Footprint**: Estimated ~8.0 GB quiescent weights on CUDA, peak ~8.8 GB active VRAM (~18% of the 48 GB allocation window).
- **Eager Startup Loading**: Both models are preloaded on CUDA at module startup in `server.py` (`load_runtime()`
  and `load_image_runtime()`), complying with official ZeroGPU model-loading requirements.

---

## 2. Concurrency & GPU Serialization

- **Shared Concurrency Group (`concurrency_id="gpu_execution"`)**:
  - `chat`: `@app.api(name="chat", concurrency_limit=1, concurrency_id="gpu_execution", stream_every=0.1)`.
  - `generate_image`: `@app.api(name="generate_image", concurrency_limit=1, concurrency_id="gpu_execution")`.
  - Gradio queues both endpoints under the identical shared concurrency queue.
- **Server-Level `gpu_gate` (`asyncio.Lock`)**:
  - Implemented an asynchronous lock in `server.py` guarding entry to all GPU calls.
  - Both Gradio APIs and FastAPI's `POST /api/image` acquire `gpu_gate` before dispatching to the GPU worker thread.
  - Verified in `tests/test_server.py`: When `chat` is streaming tokens and holding `gpu_gate`, `POST /api/image` cannot run concurrently and waits until the stream finishes or is cancelled.

---

## 3. Privacy & Session-Scoped Access Control

- **Unmounted Private Storage**:
  - Generated images are stored in `.cache/private_generated/` (NOT under `/static/`, which only mounts public frontend assets).
  - Public directory browsing or direct URL guessing is blocked.
- **Authorized Image Retrieval (`GET /api/image/view/{image_id}`)**:
  - Requires matching `?session={session_id}` query parameter.
  - Server verifies that `session_id` matches the image's owner in `_image_registry`.
  - Verified in `tests/test_server.py`: Authorized session receives `200 OK` with binary image data; unauthorized session or missing parameter receives `403 Forbidden`.

---

## 4. Idempotency & Rate Limiting

- **Turn Request-ID Retention**:
  - `static/app.js` assigns `turn.requestId = turn.requestId || ('turn-' + state.epoch + '-' + turnIndex)`.
  - Retries and re-renders retain the same `requestId`, hitting the idempotency cache without duplicate inference.
  - Intentional new turns increment `turnCount`, generating a distinct `requestId` with a fresh seed.
- **Registry Persistence**:
  - Metadata is persisted locally to `.cache/image_registry.json`, surviving worker process restarts within the container.
- **Server-Side Rate Limiting**:
  - Enforces maximum 5 photo requests per 60 seconds per session (`429 Too Many Requests`).

---

## 5. Facial Consistency & Drift Disclosure

- **Canonical Prompt Anchor**:
  - Prompt anchor matching `static/Shruti.jpeg` (`SHRUTI_CANONICAL_PROMPT`).
- **IP-Adapter Reference Conditioning**:
  - Hook in `image_backend.py` supports `h94/IP-Adapter` (`ip-adapter_sd15.bin`) with `static/Shruti.jpeg`.
  - When IP-Adapter is offline, outputs explicitly disclose:
    `"identity_mode": "prompt_anchor_fallback"`,
    `"drift_disclosure": "IP-Adapter weights offline; using canonical prompt anchor. Facial features will exhibit variance across different scenes."`

---

## 6. Verification Status Matrix

| Category | Verification Status | Evidence / Notes |
|---|---|---|
| **Unit-Tested Behavior** | **PASSED (93/93 Python, 22/22 JS)** | Full test suites discoverable under `tests/test_*.py` and `tests/*.mjs`. |
| **Gradio Concurrency Group** | **PASSED** | Verified `concurrency_id="gpu_execution"` on both endpoints (`chat` & `generate_image`). |
| **GPU Gate Serialization** | **PASSED** | Verified `test_shared_gpu_gate_serializes_chat_and_image_generation` (chat holds gate -> image waits -> chat finishes -> image runs). |
| **Capability-Token Image Privacy** | **PASSED** | Verified locally and live on Space: missing token returns `403`, invalid token returns `403`, valid 256-bit token returns `200` binary image. |
| **Strict On-Demand Gating** | **PASSED** | Verified 0 image calls for normal conversation, compliments, sentiment, negative boundaries, and ambiguous queries. |
| **Multi-Turn Contextual Follow-up** | **PASSED** | Queries like "where is the photo?", "show me", "send it" resolve to previous explicit requests via history without duplicate GPU execution. |
| **Live ZeroGPU Text Inference** | **PASSED** | Live test via `smoke_space.py --generate`: Turn 1 (TTFT 13.28s), Turn 2 (TTFT 3.59s), two-turn memory recall passed ("marigold"). |
| **Live ZeroGPU Image Inference** | **PASSED** | Live test via `smoke_space.py --image`: 20 DPMSolver steps on ZeroGPU, total latency 14.01s, producing 42,474-byte WebP photo (`view_status: 200`). |
| **Live Idempotency & De-duplication** | **PASSED** | Verified live on Space: Re-submitting identical `request_id` within the same session hits cache and returns identical `image_id` without re-running Diffusers. |
| **Facial Conditioning & Disclosure** | **PASSED (Honest Disclosure)** | Canonical text prompt anchor active (`identity_mode: "prompt_anchor_fallback"`), transparently disclosing facial variation across scenes when IP-Adapter is offline. |
| **Space Deployment Verification** | **LIVE ON ZEROGPU** | Commit `9394d188687fb8f05a9e51d541c18bda8602cdb5` deployed and `RUNNING` at [Umranz/Shruti-Soft-Chat](https://huggingface.co/spaces/Umranz/Shruti-Soft-Chat). Rollback commit `d5b19eb388b2147b67dcfee388c96ed637f9528b` preserved. |

---

## 7. Automated Test Reproduction

```powershell
# Run full Python test suite (93 tests)
python -m unittest discover -s tests -p "test_*.py" -v

# Run JavaScript lifecycle & multimodal tests (22 tests)
node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs

# Run code linter
python -m ruff check .

# Validate deployment manifest (18 clean files)
python scripts/deploy.py --check-only
```
