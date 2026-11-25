# Design: Free-Pose Default & Store/Location Parsing for Shruti-Soft-Chat

**Date:** 2026-11-25
**Status:** Pending user approval
**Choice:** Option 1 — Free-Pose `prompt_only` by default + strict parser fixes

## Intent & Why
- Replace `armV5` image-editing as the automatic selfie path with `prompt_only` free-pose generation (`OpenMOSS-Team/MOSS-Image-SFT` + Turbo 8-step DMD + Realism Enhancer + Beauty / NSFW / TOFU LoRAs) so every prompt—including plain selfies (`"Can you take a selfie for me?"`) and scene/location selfies (`"Send me a selfie picture of yours on a store"`)—actually follows the prompt instead of cloning [shruti_identity_facecrop.png](file:///C:/Users/shaik/Shruti/static/shruti_identity_facecrop.png) with a lavender cardigan and pink LED room.
- Retain `armV5` (`akhaliq/MOSS-Image-Edit-HQ`) as an explicit opt-in (`identity_mode="armV5"` / `loras=["armV5", ...]`) rather than automatic default.

## Approaches Considered
1. **Free-Pose `prompt_only` by default + strict parser fixes (Picked):** Unlocks varied poses, outfits, and arbitrary locations in ~9s while fixing `"yours"`/`"on a store"` scene extraction. Trade-off: slight facial variance guided by `SHRUTI_IDENTITY_PROMPT` rather than 1:1 pixel cloning of `Picture 1`.
2. **Hybrid (`prompt_only` on scenes/locations, `armV5` on plain selfies):** Leaves plain `"take a selfie"` stuck cloning the pink-room reference unless artificial prompts are injected.
3. **Full `armV5` Edit-Instruction tuning (`shruti_identity.png`, 25–50 steps, CFG 3.0):** Locks the exact reference head angle/pose and increases latency 3–5× while still struggling on major pose/scene changes.

## Goals, Non-Goals & Anti-Goals
- **Goals:**
  - Route `identity_mode="auto"` to `prompt_only` (`832x1216`) for all selfies and photos (`armV5` stays opt-in).
  - Strip `"of yours"` / `"yours"` from extracted scenes and parse everyday locations (`"store"`, `"supermarket"`, `"mall"`, `"shop"`, `"kitchen"`, `"gym"`, `"pool"`, `"car"`, etc.) in `parse_structured_scene()` / `enrich_scene_prompt()`.
  - Lead `prompt_only` MOSS prompts concisely with the requested scene/location + framing alongside Shruti's core identity so requested scenes aren't drowned out by boilerplate.
  - Keep `/chat` photo acknowledgements grammatical (`"Taking that photo in a store..."` instead of `"in yours on a store"`).
- **Non-Goals:** Zero-shot face-ID transfer into unconstrained poses (no MOSS FaceID adapter exists yet); removing `armV5` from `MOSS_ASSET_REGISTRY`.
- **Anti-Goals:** Breaking casual greeting filtering (`"Hey!"`) or breaking explicit `identity_mode="armV5"` behavior when directly requested.

## Constraints & Scope of Changes
- [image_backend.py](file:///C:/Users/shaik/Shruti/image_backend.py): Default `use_arm_v5 = False` in `select_moss_loras(..., identity_mode="auto")`; add `"of yours"`/`"yours"` masking and everyday location extraction (`store`/`shop`/`mall`/etc.) in `parse_structured_scene()` + `enrich_scene_prompt()`; prioritize explicit scene/location in `build_moss_prompt()`.
- [chat_core.py](file:///C:/Users/shaik/Shruti/chat_core.py) & [server.py](file:///C:/Users/shaik/Shruti/server.py): Strip leading `"of yours"`/`"yours"` pronouns when formatting `IntentResult.scene` and chat acknowledgements.
- [README.md](file:///C:/Users/shaik/Shruti/README.md) & Tests ([test_moss_provider.py](file:///C:/Users/shaik/Shruti/tests/test_moss_provider.py), [test_structured_scene.py](file:///C:/Users/shaik/Shruti/tests/test_structured_scene.py), [test_onnx_intent_classifier.py](file:///C:/Users/shaik/Shruti/tests/test_onnx_intent_classifier.py), [test_moss_modal.py](file:///C:/Users/shaik/Shruti/scripts/test_moss_modal.py)): Update auto-selfie tests to expect `prompt_only`, keep explicit `identity_mode="armV5"` tests passing, add store/selfie regression checks, and verify live on `Umranz/Shruti-Soft-Chat` after implementation.
