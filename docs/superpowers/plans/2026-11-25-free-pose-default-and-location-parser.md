# Free-Pose Default & Scene/Location Parser Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Default `identity_mode="auto"` to `prompt_only` across `MOSSImageProvider` for all automatic photos/selfies, strip `"of yours"` contextually during scene extraction, recognize everyday locations (`store`, `mall`, `supermarket`, `shop`, `kitchen`, `gym`, `pool`, `car`, etc.), and lead `build_moss_prompt()` with the requested scene/location so every prompt generates a matching image while keeping explicit `armV5` opt-in intact.

**Architecture:** `chat_core.classify_image_intent()`, `static/app.js` `classifyUserImageIntent()`, and `image_backend.parse_structured_scene()` extract clean scenes/locations without stray `"yours"` pronouns; `image_backend.select_moss_loras()` uses `prompt_only` (`832x1216`, Turbo 8-step + Realism + Beauty/NSFW/TOFU LoRAs) under `identity_mode="auto"` while preserving `armV5` (`1024x1024`) when requested explicitly (`identity_mode="armV5"`/`"edit"`/`"identity_locked"` or `loras=["armV5", ...]`); `image_backend.build_moss_prompt()` puts requested framing + scene before identity/style boilerplate so location visibility is preserved.

**Tech Stack:** Python 3.10/3.12 (`OpenMOSS-Team/MOSS-Image-SFT`, Diffusers, PEFT-style LoRAs, FastAPI/Gradio ZeroGPU), vanilla ES module frontend (`static/app.js`), `pytest` & `node --test`.

**Spec:** [docs/superpowers/specs/2026-11-25-free-pose-default-and-location-parser-design.md](file:///C:/Users/shaik/Shruti/docs/superpowers/specs/2026-11-25-free-pose-default-and-location-parser-design.md)

## Global Constraints
- Safeguard 1: Never remove or break explicit `armV5` opt-in via `identity_mode` (`"armV5"`, `"edit"`, `"identity_locked"`) or `loras=["armV5", ...]`.
- Safeguard 2: Never strip `"yours"` globally across unrelated text; remove `"of yours"` / `"of your"` contextually only when parsing photo-request pronouns (`"picture of yours ..."`, `"selfie of yours ..."`).
- Safeguard 3: Preserve existing safety negations (`_PHOTO_NEGATIVE`, `_HINDI_NEGATIVE`, `_BOUNDARY`, `_USER_OWN_PHOTO_RE`), `ONNXIntentClassifier` gating (`0.85` threshold + `_VISUAL_CUE_RE`), Civitai HTTPS redirect security, rate limits, and `SharedGPUScheduler` error handling.
- Zero secrets in git commits, tracked files, or HF Space uploads; verify locally (`ruff`, `node --test`, `pytest`) before committing and deploying to `Umranz/Shruti-Soft-Chat`, then verify live Space endpoints.

## Review Focus
- Plain selfie (`"Can you take a selfie for me?"`): `identity_mode` is `"prompt_only"` (`832x1216`) and generates a fresh candid smartphone selfie instead of cloning `shruti_identity_facecrop.png`.
- Store selfie with possessive pronoun (`"Send me a selfie picture of yours on a store"`): contextual extraction removes `"of yours"`, sets `location="store"`, ack excludes `"yours"`, and `build_moss_prompt()` leads with retail store scene and clear background visibility.
- Explicit `armV5` opt-in (`identity_mode="armV5"` and `loras=["armV5"]`): retains `(1024, 1024)`, `"armV5"` active LoRA, and Beauty-LoRA exclusion `ValueError`.
- Contextual pronoun safeguard: prompts where `"yours"` is part of content rather than photo subject (e.g., `"I took a photo of sunset"` remains `TEXT_CHAT`; `"holding coffee in yours"` is not stripped globally).
- Negative/casual guards (`"Hey!"`, `"photo mat bhejna please"`, `"I took a photo of sunset today"`): still return `is_explicit=False` / `TEXT_CHAT`.

---

### Task 1: Default `identity_mode="auto"` to `prompt_only`, Prioritize Scene in `build_moss_prompt()`, and Parse Everyday Locations in `image_backend.py`

**Files:**
- Modify: `C:\Users\shaik\Shruti\image_backend.py` (`select_moss_loras`, `build_moss_prompt`, `parse_structured_scene`, `enrich_scene_prompt`)
- Modify: `C:\Users\shaik\Shruti\tests\test_moss_provider.py`
- Modify: `C:\Users\shaik\Shruti\tests\test_structured_scene.py`
- Modify: `C:\Users\shaik\Shruti\scripts\test_moss_modal.py`

**Interfaces:**
- Produces: `select_moss_loras(...)["identity_mode"] == "prompt_only"` for `identity_mode="auto"`; `select_moss_loras(..., identity_mode="armV5")["identity_mode"] == "armV5"`; `parse_structured_scene("Send me a selfie picture of yours on a store").location == "store"` and `residual_attributes is None`; `build_moss_prompt(...)` leads SFW free-pose prompts with framing + scene before `SHRUTI_IDENTITY_PROMPT`.

- [ ] **Step 1: Add/update failing unit tests** in `tests/test_moss_provider.py` and `tests/test_structured_scene.py`:
  - Update `test_selfie_armv5_vs_free_pose_and_mutual_exclusions` to assert `select_moss_loras("cozy bedroom selfie", is_selfie=True, has_reference_image=True)["identity_mode"] == "prompt_only"` (`832x1216`, `"beauty"` active) AND explicitly test `identity_mode="armV5"` + `loras=["armV5", "turbo_8step_latest_f32"]` -> `identity_mode == "armV5"` (`1024x1024`, `"armV5"` active).
  - Add store/everyday location + `"of yours"` tests checking `parse_structured_scene("Send me a selfie picture of yours on a store")` -> `location == "store"`, `residual_attributes is None`, `enrich_scene_prompt(...)` mentions `"retail store"`, and `build_moss_prompt` places scene/location ahead of `SHRUTI_IDENTITY_PROMPT`.
- [ ] **Step 2: Run targeted pytest to confirm FAIL** before implementing.
- [ ] **Step 3: Implement updates in `image_backend.py`** (`select_moss_loras` sets `use_arm_v5 = False` when `id_mode_norm == "auto"`; `build_moss_prompt` places requested framing + `clean_scene` before `SHRUTI_IDENTITY_PROMPT` and avoids background blur when a scene/location is specified; `parse_structured_scene` strips contextual `selfie\s+(?:picture|photo|pic)\s+of\s+(?:you|yourself|urself|yours|shruti)` & `(?:photo|picture|pic|selfie)\s+of\s+(?:you|yourself|urself|yours|shruti)` patterns and extracts `store`/`supermarket`/`mall`/`shop`, `kitchen`, `gym`, `pool`, `car`, `studio`; `enrich_scene_prompt` enriches each new location naturally). Also update `scripts/test_moss_modal.py` cases `01` (`identity_mode="armV5"`) and `12` (`prompt_only`).
- [ ] **Step 4: Run pytest** on `tests/test_moss_provider.py`, `tests/test_structured_scene.py`, `tests/test_image_backend.py`, `tests/test_challenger_v4_m1_1_scene_parser.py` -> verify PASS.

### Task 2: Contextual Pronoun Cleaning & Location Clause Extraction in `chat_core.py`, `static/app.js`, `server.py`, and `README.md`

**Files:**
- Modify: `C:\Users\shaik\Shruti\chat_core.py` (`_ENGLISH_EXPLICIT_SELFIE`, `_EXPLICIT_SCENE_REQUEST`, `classify_image_intent`)
- Modify: `C:\Users\shaik\Shruti\static\app.js` (`classifyUserImageIntent`)
- Modify: `C:\Users\shaik\Shruti\server.py` (`chat` acknowledgement cleanup)
- Modify: `C:\Users\shaik\Shruti\README.md` (`prompt_only` default selfie doc & opt-in `armV5` note)
- Modify: `C:\Users\shaik\Shruti\tests\test_onnx_intent_classifier.py`, `tests/test_server.py`, `tests/multimodal-lifecycle.mjs`

**Interfaces:**
- Produces: `classify_image_intent("Send me a selfie picture of yours on a store")` -> `IntentResult(is_explicit=True, is_selfie=True, scene="on a store")` (never `"yours on a store"`); `static/app.js` `classifyUserImageIntent("Send me a selfie picture of yours on a store")` -> `{ is_explicit: true, scene: "on a store", is_selfie: true }`; `/chat` yields clean `"Taking that photo on a store for you right now... 📸✨"` / `"Taking a sweet selfie..."` without `"in yours"`.

- [ ] **Step 1: Add failing tests** across `tests/test_onnx_intent_classifier.py`, `tests/test_server.py`, and `tests/multimodal-lifecycle.mjs` for `"Send me a selfie picture of yours on a store"`, `"coffee in yours"` non-global safeguard, `"Can you take a selfie for me? 💕"`, and clean server acks.
- [ ] **Step 2: Run JS & Python tests to verify FAIL** before edits.
- [ ] **Step 3: Implement contextual pronoun & location clause matching** in `chat_core.py` (`_EXPLICIT_SCENE_REQUEST` supporting `(?:selfie(?:\s+(?:picture|photo|pic))?|photo|picture|pic|portrait|image)s?(?:\s+of\s+(?:you|yourself|urself|yours|shruti))?` + `on|inside|...` prepositions without globally stripping `"yours"`), mirror in `static/app.js`, normalize `"in on a store"` / `"on a store"` cleanly in `server.py`, and document `prompt_only` default + opt-in `armV5` in `README.md`.
- [ ] **Step 4: Run full local verification suite** (`ruff check`, `node --test`, `pytest` across active suites, `scripts/deploy.py --check-only`).

### Task 3: Commit, Publish to `Umranz/Shruti-Soft-Chat`, and Verify Live

- [ ] **Step 1: Commit** verified changes cleanly (`git commit`).
- [ ] **Step 2: Deploy** via `py -3.10 scripts/deploy.py --publish`.
- [ ] **Step 3: Wait for `RUNNING` & verify live Space** on `https://umranz-shruti-soft-chat.hf.space` (`/api/image/intent`, `/chat`, `/generate_image` for `"Can you take a selfie for me? 💕"` and `"Send me a selfie picture of yours on a store"`, visually checking the downloaded WebP outputs via `read_file`).
