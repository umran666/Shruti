# Pure ONNX Intent Routing & Qwen-Image-2.1 GGUF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Approach 1 architecture by deploying `Umranz/intent-classifier` via ONNX Runtime on CPU for fast (<15ms) dialogue intent classification, routing `TEXT_CHAT` to `Shruti-Soft-2.6b` and `IMAGE_GENERATION` to `Qwen-Image-2.1-Uncensored-Abenzerps-GGUF` on ZeroGPU with instant companion acknowledgement and Option A structured scene extraction.

**Architecture:**
- **Intent Routing**: Incoming user messages are pre-routed on CPU via `ONNXIntentClassifier` loading `model.onnx` and `tokenizer.json` from `Umranz/intent-classifier` (`0: TEXT_CHAT`, `1: IMAGE_GENERATION`).
- **Text Stream**: `TEXT_CHAT` routes directly to `Shruti-Soft-2.6b` running on ZeroGPU.
- **Image Generation**: `IMAGE_GENERATION` triggers an immediate companion acknowledgement (*"I'd love to! Taking that photo... 📸✨"*), runs structured scene slot extraction (Option A) to pull attire, color, and location, compiles the Qwen prompt, and synthesizes the image using `QwenImage21Provider` with `Umranz/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF` on ZeroGPU.

**Tech Stack:** Python 3.10+, `onnxruntime`, `transformers`, `huggingface_hub`, `diffusers`, `torch`, FastAPI/Gradio, ZeroGPU (`zero-a10g`).

**Spec:** [`pure_onnx_qwen_architecture_design.md`](file:///C:/Users/shaik/.gemini/antigravity/brain/2688846b-ef8b-49ea-9168-56aa460363b5/pure_onnx_qwen_architecture_design.md)

## Global Constraints
- `Umranz/intent-classifier` must run strictly on CPU via ONNX Runtime; zero GPU memory consumption.
- On `IMAGE_GENERATION`, the companion text acknowledgement must be yielded immediately (<50ms) without waiting for a GPU lease.
- Scene extraction must use Option A (extracting `outfit`, `color`, `location`, `scene_type` into `StructuredScene`) to strip conversational filler before compiling the Qwen prompt.
- Primary image engine in production is set to `QwenImage21Provider` (`IMAGE_PROVIDER=qwen`).
- Zero simulated or synthetic canvas mocks shown to real users.
- Live deployment to `Umranz/Shruti-Soft-Chat` verified with passing GPU smoke tests.

## Review Focus
1. Cold start / offline ONNX fallback: If `Umranz/intent-classifier` ONNX weights cannot be reached, fallback gracefully to existing regex matching without crashing server boot.
2. Code-switched Hinglish and Romanized Hindi requests (e.g. *"apni photo bhejo na"*, *"ek selfie dikhao"*) correctly route to `IMAGE_GENERATION`.
3. Hard-negative negations (*"photo mat bhejna"*, *"no picture please"*, *"I took a photo today"*) correctly stay on `TEXT_CHAT`.
4. Extracted scene attributes correctly populate Qwen prompt directives without duplicate or contradictory tokens.
5. ZeroGPU lock coordination ensures text generation and Qwen DiT image generation never overlap on CUDA.

---

### Task 1: Add ONNX Runtime Dependency & Scaffold `ONNXIntentClassifier`

**Files:**
- Modify: `requirements.txt`
- Modify: `chat_core.py`
- Test: `tests/test_onnx_intent_classifier.py`

- [ ] Add `onnxruntime>=1.17.0` to `requirements.txt`.
- [ ] Create `ONNXIntentClassifier` in `chat_core.py`:
  - Download `model.onnx`, `tokenizer.json`, and `config.json` from `Umranz/intent-classifier` via `huggingface_hub.hf_hub_download`.
  - Initialize `onnxruntime.InferenceSession` with `CPUExecutionProvider` and `intra_op_num_threads=2`.
  - Implement `classify(text: str) -> tuple[str, float]`: tokenizes text, runs session, applies softmax, and returns label (`"TEXT_CHAT"` or `"IMAGE_GENERATION"`) and confidence.
  - Implement graceful fallback to rule-based classifier if ONNX download or initialization fails.
- [ ] Write unit tests in `tests/test_onnx_intent_classifier.py`:
  - Test English photo request: *"send me a pic in black dress"* -> `"IMAGE_GENERATION"`.
  - Test Hinglish photo request: *"apni cute selfie bhejo na"* -> `"IMAGE_GENERATION"`.
  - Test conversational chitchat: *"how was your day?"* -> `"TEXT_CHAT"`.
  - Test negation trap: *"photo mat bhejna"* -> `"TEXT_CHAT"`.
  - Test user photo trap: *"I took a photo of sunset today"* -> `"TEXT_CHAT"`.
- [ ] Run `pytest tests/test_onnx_intent_classifier.py` and verify all tests pass.

---

### Task 2: Integrate Classifier into Intent Pipeline & Slot Extractor (Option A)

**Files:**
- Modify: `chat_core.py`
- Modify: `server.py`
- Test: `tests/test_onnx_intent_classifier.py`

- [ ] In `chat_core.py`:
  - Update `classify_image_intent(message, history)` to call `ONNXIntentClassifier`.
  - When `label == "IMAGE_GENERATION"`, run Option A structured slot extraction (`parse_structured_scene`) to extract `outfit`, `color`, `location`, and `is_selfie`.
  - Return `IntentResult(intent=ImageIntent.EXPLICIT_SCENE, scene=extracted_scene, is_explicit=True, is_selfie=is_selfie)`.
- [ ] In `server.py`:
  - Preload `ONNXIntentClassifier` at server startup in `load_runtime()`.
  - Ensure `/api/image/intent` returns the ONNX-derived intent and extracted scene.
  - Ensure `/chat` streaming endpoint immediately yields the instant companion acknowledgment (*"I'd love to! Taking that photo {scene} for you right now... 📸✨"*).
- [ ] Run test suite: `pytest tests/test_onnx_intent_classifier.py tests/test_prompt_alignment_and_lifecycle.py`.

---

### Task 3: Configure Qwen-Image-2.1 as Primary Production Image Engine

**Files:**
- Modify: `server.py`
- Modify: `image_backend.py`
- Test: `tests/test_qwen_provider.py`

- [ ] Update `server.py` startup configuration:
  - Default `IMAGE_PROVIDER` to `"qwen"` (`os.getenv("IMAGE_PROVIDER", "qwen")`).
- [ ] In `image_backend.py`:
  - Verify `QwenImage21Provider` loads weights from `Umranz/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF`.
  - Verify CPU text encoder offload (`torch.float32` on CPU) and CUDA DiT execution.
  - Wire Option A structured scene compiler (`compile_qwen_prompt`) into `QwenImage21Provider.generate()`.
- [ ] Run `pytest tests/test_qwen_provider.py`.

---

### Task 4: End-to-End Regression & Lifecycle Testing

**Files:**
- Test: `tests/test_e2e_requirements.py`
- Test: `tests/multimodal-lifecycle.mjs`
- Test: `scripts/check_chat_layout.py`

- [ ] Run Node.js frontend lifecycle suite: `node --test tests/frontend-lifecycle.mjs tests/multimodal-lifecycle.mjs`.
- [ ] Run Python pytest suite: `pytest tests/test_onnx_intent_classifier.py tests/test_image_service.py tests/test_e2e_requirements.py`.
- [ ] Run Playwright layout and avatar grouping test: `python scripts/check_chat_layout.py`.

---

### Task 5: ZeroGPU Space Deployment & Live Verification

**Files:**
- Modify: `scripts/deploy.py` (ensure ONNX model cache / manifest rules allow smooth startup)
- Run: `scripts/deploy.py --publish`

- [ ] Pre-flight deployment check with `.venv\Scripts\python.exe scripts/deploy.py --check-only`.
- [ ] Publish to Hugging Face Spaces: `.venv\Scripts\python.exe scripts/deploy.py --publish`.
- [ ] Monitor Space runtime stage until `RUNNING`.
- [ ] Execute live smoke test turns:
  1. Regular conversation: *"Hello Shruti, how are you?"* -> Verifies `TEXT_CHAT` routes to `Shruti-Soft-2.6b`.
  2. Photo request: *"pic of you in black dress"* -> Verifies `IMAGE_GENERATION` routes to Qwen DiT, companion ack streams instantly, and photo renders without duplicate avatar logo.
  3. Hinglish photo request: *"apni cute selfie bhejo na"* -> Verifies Hinglish intent classification and selfie generation.
- [ ] Report live verification evidence, commit ID, and operational metrics.
