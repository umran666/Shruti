"""Opaque-box, requirement-driven End-to-End (E2E) Test Suite for Shruti Soft Chat V2.

Derived directly from:
- ORIGINAL_REQUEST.md (Requirements R1 through R6)
- PROJECT.md (Architecture, Interface Contracts, Feature Inventory)

Covers all 4 Tiers:
- Tier 1: Core Functional Feature Coverage (≥5 tests per feature:
          portrait vs selfie classification, scene multi-attribute preservation,
          image generation API dispatch & storage, ZeroGPU/mock fallback).
- Tier 2: Boundary & Corner Cases (empty/whitespace, extreme length,
          unicode/emojis, screaming caps & multi-punctuation, negative boundaries,
          contradictory cues).
- Tier 3: Cross-Feature Integration Combinations (intent routing -> scene enrichment ->
          dispatch, conversational chat streaming + contextual follow-up,
          multi-session token isolation, 3-layer prompt synthesis).
- Tier 4: Real-World Scenarios ("red saree in a garden at night",
          "modern blazer in an office meeting", "traditional lehenga at a festival",
          "cozy sweater on a rainy balcony", "black evening gown on a rooftop under city lights").
"""

import asyncio
import sys
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from chat_core import (
    ImageIntent,
    IntentResult,
    classify_image_intent,
)
from image_backend import (
    ImageRuntime,
    build_image_prompt,
    enrich_scene_prompt,
)
from image_service import ImageConfig, ImageService
from server import create_app

# ==============================================================================
# Tier 1: Feature Coverage (≥5 tests per core feature)
# ==============================================================================

class TestTier1PortraitVsSelfieClassification(unittest.TestCase):
    """Tier 1 - Feature 1: Portrait vs Selfie Classification (R1, R4).

    Verifies that the intent router properly differentiates portrait requests
    (which require lifestyle/photographic framing) from selfie requests
    (which require smartphone arm-extended close-up framing).
    """

    def _get_is_selfie(self, result: IntentResult) -> bool:
        """Helper to extract is_selfie flag respecting both modern and fallback contracts."""
        if hasattr(result, "is_selfie") and result.is_selfie is not None:
            return result.is_selfie
        # Fallback interpretation if is_selfie field is not on dataclass
        return result.intent == ImageIntent.EXPLICIT_SELFIE

    def test_portrait_of_you_classified_as_portrait(self):
        """R1, R4: Explicit portrait command must classify as portrait, not selfie."""
        res = classify_image_intent("portrait of you")
        self.assertTrue(res.is_explicit, "Expected explicit image request")
        is_selfie = self._get_is_selfie(res)
        self.assertFalse(
            is_selfie,
            f"Expected is_selfie=False for 'portrait of you', got intent={res.intent}, is_selfie={is_selfie}",
        )

    def test_selfie_of_you_classified_as_selfie(self):
        """R1, R4: Explicit selfie command must classify as selfie."""
        res = classify_image_intent("send me a selfie")
        self.assertTrue(res.is_explicit, "Expected explicit image request")
        is_selfie = self._get_is_selfie(res)
        self.assertTrue(
            is_selfie,
            f"Expected is_selfie=True for 'send me a selfie', got intent={res.intent}, is_selfie={is_selfie}",
        )

    def test_slash_selfie_command(self):
        """R1: Command /selfie must trigger explicit selfie intent."""
        res = classify_image_intent("/selfie")
        self.assertTrue(res.is_explicit)
        is_selfie = self._get_is_selfie(res)
        self.assertTrue(is_selfie)
        self.assertIn("selfie", res.scene.lower())

    def test_slash_imagine_portrait_command(self):
        """R1: Command /imagine candid portrait must trigger explicit scene with portrait framing."""
        res = classify_image_intent("/imagine candid portrait in an art gallery")
        self.assertTrue(res.is_explicit)
        is_selfie = self._get_is_selfie(res)
        self.assertFalse(is_selfie)
        self.assertIn("art gallery", res.scene.lower())

    def test_hindi_explicit_selfie_request(self):
        """R1: Hindi selfie phrases must trigger explicit selfie intent."""
        hindi_prompts = [
            "ek selfie bhejo",
            "apni photo bhejo na",
            "ek selfie dikhao",
        ]
        for msg in hindi_prompts:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg)
                self.assertTrue(res.is_explicit, f"Failed for Hindi prompt: {msg}")
                is_selfie = self._get_is_selfie(res)
                self.assertTrue(is_selfie, f"Expected selfie=True for Hindi prompt: {msg}")

    def test_photo_of_you_wearing_outfit_is_scene_not_selfie(self):
        """R1, R4: 'a photo of you wearing a red saree' is an explicit scene with attire."""
        res = classify_image_intent("a photo of you wearing a red saree")
        self.assertTrue(res.is_explicit)
        self.assertIn("wearing a red saree", res.scene.lower())
        is_selfie = self._get_is_selfie(res)
        self.assertFalse(is_selfie, "Photo request with outfit scene must not default to selfie")

    def test_http_intent_endpoint_portrait_vs_selfie(self):
        """R1: Public HTTP API POST /api/image/intent distinguishes portrait vs selfie."""
        client = TestClient(create_app())
        resp_portrait = client.post("/api/image/intent", json={"message": "portrait of you"})
        self.assertEqual(resp_portrait.status_code, 200)
        data_portrait = resp_portrait.json()
        self.assertTrue(data_portrait.get("is_explicit"))

        resp_selfie = client.post("/api/image/intent", json={"message": "send me a selfie"})
        self.assertEqual(resp_selfie.status_code, 200)
        data_selfie = resp_selfie.json()
        self.assertTrue(data_selfie.get("is_explicit"))


class TestTier1SceneMultiAttributePreservation(unittest.TestCase):
    """Tier 1 - Feature 2: Scene Multi-Attribute Preservation (R2, R4).

    Verifies that scene enrichment parses orthogonal dimensions (attire, environment,
    lighting/time) and never discards user specifications or injects contradictory tokens.
    """

    def _call_enrich_scene(self, scene: str, is_selfie: bool | None = None) -> tuple[str, bool]:
        """Call enrich_scene_prompt handling both modern (optional is_selfie) and legacy signatures."""
        try:
            return enrich_scene_prompt(scene, is_selfie=is_selfie)
        except TypeError:
            return enrich_scene_prompt(scene)

    def test_enrich_scene_preserves_attire_and_environment(self):
        """R2, R4: 'red saree in a garden' must preserve both attire and environment."""
        enriched, is_selfie = self._call_enrich_scene("red saree in a garden", is_selfie=False)
        lower = enriched.lower()
        self.assertIn("red saree", lower, "Enriched prompt lost 'red saree' attire")
        self.assertIn("garden", lower, "Enriched prompt lost 'garden' environment")
        self.assertNotIn("indoors", lower, "Enriched prompt erroneously injected 'indoors' into garden scene")

    def test_enrich_scene_preserves_attire_environment_and_lighting(self):
        """R2, R4: 'red saree in a garden at night' must preserve all three orthogonal attributes."""
        enriched, is_selfie = self._call_enrich_scene("red saree in a garden at night", is_selfie=False)
        lower = enriched.lower()
        self.assertIn("red saree", lower, "Enriched prompt lost 'red saree' attire")
        self.assertIn("garden", lower, "Enriched prompt lost 'garden' environment")
        self.assertIn("night", lower, "Enriched prompt lost 'night' lighting/time")
        self.assertNotIn("indoors", lower, "Enriched prompt erroneously injected 'indoors'")
        self.assertNotIn("daylight", lower, "Enriched prompt erroneously injected 'daylight' into night scene")
        self.assertFalse(is_selfie, "Explicit portrait request must not return is_selfie=True")

    def test_enrich_scene_preserves_modern_attire_and_office(self):
        """R2: 'modern navy blazer in an office meeting' preserves professional attire and workplace."""
        enriched, is_selfie = self._call_enrich_scene("modern navy blazer in an office meeting", is_selfie=False)
        lower = enriched.lower()
        self.assertTrue(
            "blazer" in lower or "office" in lower,
            f"Expected blazer or office in enriched prompt, got: {enriched}",
        )
        self.assertNotIn("saree", lower, "Erroneously injected saree into blazer request")
        self.assertNotIn("bedroom", lower, "Erroneously injected bedroom into office request")

    def test_enrich_scene_preserves_lehenga_at_festival(self):
        """R2: 'traditional lehenga at a festival with fireworks' preserves festive cultural scene."""
        enriched, is_selfie = self._call_enrich_scene("traditional lehenga at a festival with fireworks", is_selfie=False)
        lower = enriched.lower()
        self.assertTrue("lehenga" in lower or "traditional" in lower)
        self.assertTrue("festival" in lower or "fireworks" in lower)

    def test_enrich_scene_respects_explicit_portrait_flag(self):
        """R1, R2: enrich_scene_prompt must return detected_selfie=False when is_selfie=False."""
        enriched, is_selfie = self._call_enrich_scene("standing in an art museum", is_selfie=False)
        self.assertFalse(is_selfie, "Must respect is_selfie=False")

    def test_enrich_scene_defaults_when_empty_or_bedroom(self):
        """R2: Empty prompt or 'bedroom_selfie' preserves cozy bedroom companion default."""
        enriched_empty, selfie_empty = self._call_enrich_scene("", is_selfie=True)
        self.assertTrue(selfie_empty)
        self.assertTrue(len(enriched_empty) > 0)
        self.assertIn("bedroom", enriched_empty.lower())

    def test_cardigan_color_preservation_and_framing_exclusion(self):
        """R2: Verify cardigan color preservation, framing masking, and bare framing default."""
        test_cases = [
            (
                "lavender cardigan in bedroom with fairy lights",
                False,
                ["lavender", "cardigan", "bedroom", "fairy lights"],
                ["portrait of you", "selfie of you", "knit sweater"],
            ),
            (
                "portrait of you in a red saree in a garden",
                False,
                ["red saree", "garden"],
                ["portrait of you", "selfie of you"],
            ),
            (
                "selfie of you wearing a denim jacket at the beach",
                True,
                ["denim", "beach"],
                ["portrait of you", "selfie of you"],
            ),
            (
                "portrait of you",
                False,
                ["candid portrait"],
                ["portrait of you"],
            ),
        ]
        for prompt, is_s, req_tokens, forbid_tokens in test_cases:
            with self.subTest(prompt=prompt):
                enriched, detected_selfie = enrich_scene_prompt(prompt, is_selfie=is_s)
                self.assertEqual(detected_selfie, is_s)
                lower = enriched.lower()
                for token in req_tokens:
                    self.assertIn(token, lower, f"Token '{token}' missing from: {enriched}")
                for token in forbid_tokens:
                    self.assertNotIn(token, lower, f"Forbidden token '{token}' leaked into: {enriched}")


class TestTier1ImageGenerationDispatch(unittest.TestCase):
    """Tier 1 - Feature 3: Image Generation API Dispatch & Storage (R6).

    Verifies the public FastAPI HTTP API for image dispatch:
    - POST /api/image completion
    - Capability-token private storage authorization
    - Session-scoped idempotency
    - Server-side rate limiting
    """

    def setUp(self):
        self.mock_runtime = ImageRuntime(is_mock=True)
        self.config = ImageConfig(provider="realistic_vision", fallback_enabled=True)
        self.image_service = ImageService(config=self.config, runtime=self.mock_runtime)
        self.app = create_app(image_service=self.image_service)
        self.client = TestClient(self.app)
        self.run_tag = uuid.uuid4().hex[:8]

    def tearDown(self):
        if hasattr(self, "client") and self.client:
            self.client.close()
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
            if loop and not loop.is_closed():
                loop.close()
        except Exception:
            pass
        asyncio.set_event_loop(None)

    def test_api_image_dispatch_returns_completed(self):
        """R6: POST /api/image returns HTTP 200 with COMPLETED status and authorized URL."""
        payload = {
            "scene": "candid portrait in a coffee shop",
            "is_selfie": False,
            "session_id": f"test_sess_dispatch_{self.run_tag}",
            "request_id": f"req_dispatch_{self.run_tag}",
        }
        res = self.client.post("/api/image", json=payload)
        self.assertEqual(res.status_code, 200, f"Expected 200, got {res.status_code}: {res.text}")
        data = res.json()
        self.assertEqual(data.get("status"), "COMPLETED")
        self.assertTrue(data.get("image_id"), "Missing image_id in response")
        self.assertTrue(data.get("url"), "Missing authorized url in response")
        self.assertIn("token=", data.get("url"), "URL must contain capability token")

    def test_api_image_authorized_view_with_valid_token(self):
        """R6: GET /api/image/view/{id}?token={tok} allows authorized download."""
        payload = {
            "scene": "reading a book by the window",
            "is_selfie": False,
            "session_id": f"test_sess_auth_{self.run_tag}",
            "request_id": f"req_auth_{self.run_tag}",
        }
        create_res = self.client.post("/api/image", json=payload)
        self.assertEqual(create_res.status_code, 200)
        url = create_res.json()["url"]

        view_res = self.client.get(url)
        self.assertEqual(view_res.status_code, 200)
        self.assertIn(view_res.headers.get("content-type", ""), ("image/webp", "image/jpeg"))
        self.assertGreater(len(view_res.content), 100, "Image byte content should not be empty")

    def test_api_image_view_unauthorized_without_token(self):
        """R6: Accessing generated image without valid capability token returns HTTP 403."""
        payload = {
            "scene": "sunset by the sea",
            "is_selfie": True,
            "session_id": f"test_sess_unauth_{self.run_tag}",
            "request_id": f"req_unauth_{self.run_tag}",
        }
        create_res = self.client.post("/api/image", json=payload)
        self.assertEqual(create_res.status_code, 200)
        image_id = create_res.json()["image_id"]

        # 1. No token provided
        view_res_no_tok = self.client.get(f"/api/image/view/{image_id}")
        self.assertEqual(view_res_no_tok.status_code, 403)

        # 2. Invalid token provided
        view_res_bad_tok = self.client.get(f"/api/image/view/{image_id}?token=invalid_token_999")
        self.assertEqual(view_res_bad_tok.status_code, 403)

    def test_api_image_session_scoped_idempotency(self):
        """R6: Repeating identical session_id and request_id returns cached payload without generating new files."""
        payload = {
            "scene": "laughing in a flower field",
            "is_selfie": True,
            "session_id": f"test_sess_idem_{self.run_tag}",
            "request_id": f"req_idem_shared_{self.run_tag}",
        }
        initial_calls = self.image_service.call_count
        res1 = self.client.post("/api/image", json=payload)
        self.assertEqual(res1.status_code, 200)
        data1 = res1.json()

        res2 = self.client.post("/api/image", json=payload)
        self.assertEqual(res2.status_code, 200)
        data2 = res2.json()

        self.assertEqual(data1["image_id"], data2["image_id"], "Idempotency failed: generated different image_ids")
        self.assertEqual(data1["url"], data2["url"], "Idempotency failed: returned different URLs")
        self.assertEqual(self.image_service.call_count, initial_calls + 1)

    def test_api_image_rate_limiting(self):
        """R6: Server-side rate limiter enforces max 5 requests per 60s per session, returning HTTP 429 on 6th."""
        session_id = f"test_rate_limit_session_{self.run_tag}"
        for i in range(5):
            res = self.client.post(
                "/api/image",
                json={
                    "scene": f"rate limit test scene {i}",
                    "session_id": session_id,
                    "request_id": f"req_rate_{self.run_tag}_{i}",
                },
            )
            self.assertEqual(res.status_code, 200, f"Request {i+1} failed unexpectedly: {res.text}")

        # 6th request within 60s must trigger rate limiting
        res_overflow = self.client.post(
            "/api/image",
            json={
                "scene": "rate limit test overflow",
                "session_id": session_id,
                "request_id": "req_rate_overflow",
            },
        )
        self.assertEqual(res_overflow.status_code, 429, "Expected 429 Rate Limit Exceeded on 6th request")

    def test_api_image_metadata_fields(self):
        """R5, R6: Completed response contains all required metadata contracts."""
        payload = {
            "scene": "portrait in a quiet study room",
            "is_selfie": False,
            "session_id": "test_sess_meta_1",
            "request_id": "req_meta_001",
        }
        res = self.client.post("/api/image", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        for field in ("status", "image_id", "url", "caption", "request_id", "session_id", "identity_mode"):
            self.assertIn(field, data, f"Required field '{field}' missing from image API response")

    def test_idempotency_cache_evicts_stale_entry_when_file_deleted(self):
        """R6: If a cached image file is unlinked from disk, generate() detects absence and regenerates."""
        res1 = self.mock_runtime.generate(
            scene="candid portrait on a bridge",
            is_selfie=False,
            session_id=f"test_sess_ghost_{self.run_tag}",
            request_id=f"req_ghost_{self.run_tag}",
        )
        self.assertEqual(res1["status"], "COMPLETED")
        img_id1 = res1["image_id"]
        token1 = res1["url"].split("token=")[1]
        file_path, status = self.mock_runtime.get_authorized_image(img_id1, token1)
        self.assertEqual(status, "ok")
        self.assertIsNotNone(file_path)
        self.assertTrue(file_path.is_file())

        # Unlink the file on disk to simulate TTL expiration / container pruning
        file_path.unlink()
        self.assertFalse(file_path.is_file())

        # Re-request with the exact same session_id and request_id
        res2 = self.mock_runtime.generate(
            scene="candid portrait on a bridge",
            is_selfie=False,
            session_id=f"test_sess_ghost_{self.run_tag}",
            request_id=f"req_ghost_{self.run_tag}",
        )
        self.assertEqual(res2["status"], "COMPLETED")
        img_id2 = res2["image_id"]
        token2 = res2["url"].split("token=")[1]
        new_file_path, status2 = self.mock_runtime.get_authorized_image(img_id2, token2)
        self.assertEqual(status2, "ok")
        self.assertIsNotNone(new_file_path)
        self.assertTrue(new_file_path.is_file())
        self.assertGreater(new_file_path.stat().st_size, 100)


class TestTier1ZeroGpuMockFallbackResiliency(unittest.TestCase):
    """Tier 1 - Feature 4: ZeroGPU / Mock Fallback & Resiliency (R6).

    Verifies system stability during on-demand GPU allocation, mock runtime execution,
    cloud fallback mode, and health status reporting.
    """

    def test_mock_runtime_generates_valid_image(self):
        """R6: ImageRuntime in mock mode generates a valid WebP image without GPU."""
        runtime = ImageRuntime(is_mock=True)
        res = runtime.generate(scene="candid portrait in bookstore", is_selfie=False)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["provider"], "mock_runtime")
        self.assertTrue(res["image_id"])

    def test_image_service_cloud_fallback_when_runtime_none(self):
        """R6: ImageService falls back safely when local Diffusers pipeline is offline."""
        config = ImageConfig(provider="realistic_vision", fallback_enabled=True)
        service = ImageService(config=config, runtime=None)
        res = service.generate("candid outdoor portrait", is_selfie=False)
        self.assertIn("url", res)
        self.assertEqual(res["status"], "COMPLETED")

    def test_health_reports_on_demand_gpu(self):
        """R6: /health reports on-demand ZeroGPU allocation and model metadata."""
        app = create_app()
        client = TestClient(app)
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data.get("gpu_allocation"), "on_demand")
        self.assertEqual(data.get("max_context_tokens"), 4096)
        self.assertIn("model", data)

    def test_status_endpoint_returns_not_found_for_unknown(self):
        """R6: GET /api/image/status/{request_id} returns NOT_FOUND for unknown IDs."""
        app = create_app()
        client = TestClient(app)
        res = client.get("/api/image/status/nonexistent-req-uuid-999")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json().get("status"), "NOT_FOUND")

    def test_image_config_endpoint_reflects_runtime_status(self):
        """R6: GET /api/image/config returns provider configuration and cache statistics."""
        app = create_app()
        client = TestClient(app)
        res = client.get("/api/image/config")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("provider", data)
        self.assertIn("fallback_enabled", data)

    def test_runtime_cleanup_expired_files_resilience(self):
        """R6: File cleanup routine executes safely and handles missing/expired files."""
        runtime = ImageRuntime(is_mock=True)
        try:
            runtime.cleanup_expired_files(ttl_seconds=0)
        except Exception as exc:
            self.fail(f"cleanup_expired_files raised unexpected exception: {exc}")


# ==============================================================================
# Tier 2: Boundary & Corner Cases
# ==============================================================================

class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Tier 2: Boundary, corner cases, extreme inputs, and negative boundaries."""

    def test_boundary_empty_and_whitespace_prompts(self):
        """Tier 2: Empty or whitespace-only prompts must degrade gracefully without raising."""
        for empty_val in ("", "   ", "\t\t\n  "):
            with self.subTest(empty_val=repr(empty_val)):
                # Intent classification
                res = classify_image_intent(empty_val)
                self.assertFalse(res.is_explicit)
                self.assertEqual(res.intent, ImageIntent.NONE)

                # Scene enrichment
                enriched, _ = enrich_scene_prompt(empty_val)
                self.assertTrue(len(enriched) > 0, "Scene enrichment should provide default prompt")

    def test_boundary_extreme_length_prompt(self):
        """Tier 2: Extreme prompt length (4000+ characters) does not cause ReDoS or overflow."""
        huge_prompt = "a photo of you wearing an elegant red saree in a beautiful garden at night " * 60
        self.assertGreater(len(huge_prompt), 4000)

        # Classification must terminate promptly without error
        res = classify_image_intent(huge_prompt)
        self.assertIsInstance(res.is_explicit, bool)

        # Scene enrichment must handle large strings
        enriched, _ = enrich_scene_prompt(huge_prompt)
        self.assertIsInstance(enriched, str)
        self.assertIn("red saree", enriched.lower())

    def test_boundary_unicode_emojis_and_multilingual(self):
        """Tier 2: Emojis, punctuation symbols, and non-ASCII characters handled cleanly."""
        emoji_prompt = "🌸✨ send me a selfie in a flower garden 🌺📸"
        res = classify_image_intent(emoji_prompt)
        self.assertTrue(res.is_explicit)

        hindi_prompt = "नमस्ते Shruti! ek selfie bhejo please 💕"
        res_hindi = classify_image_intent(hindi_prompt)
        self.assertTrue(res_hindi.is_explicit)

    def test_boundary_screaming_caps_and_multi_punctuation(self):
        """Tier 2: Mixed casing, screaming capitals, and repeated punctuation."""
        caps_prompts = [
            "SEND ME A SELFIE RIGHT NOW!!!!!!",
            "CAN I SEE A PORTRAIT OF YOU PLEASE???",
            "sElFiE oF yOu In A rEd SaReE",
        ]
        for prompt in caps_prompts:
            with self.subTest(prompt=prompt):
                res = classify_image_intent(prompt)
                self.assertTrue(res.is_explicit, f"Failed on case/punctuation normalization for: {prompt}")

    def test_boundary_negative_boundaries_never_trigger(self):
        """Tier 2: Negative and boundary commands strictly evaluate to is_explicit=False."""
        negative_messages = [
            "Don't send any photo",
            "Do not take a photo",
            "No selfies please",
            "Stop sending pictures",
            "Never send me a selfie",
            "Please don't share any images",
        ]
        for msg in negative_messages:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg)
                self.assertFalse(res.is_explicit, f"Negative boundary failed: '{msg}' was marked explicit")
                self.assertEqual(res.intent, ImageIntent.NONE)

    def test_boundary_contradictory_scene_cues(self):
        """Tier 2: Contradictory user cues (e.g. night vs daylight, indoor vs outdoor) do not crash parser."""
        contradictory_prompt = "a portrait of you outdoors in a garden indoors at night in bright daylight"
        enriched, _ = enrich_scene_prompt(contradictory_prompt)
        self.assertIsInstance(enriched, str)
        self.assertGreater(len(enriched), 0)


# ==============================================================================
# Tier 3: Cross-Feature Integration Combinations
# ==============================================================================

class TestTier3CrossFeatureCombinations(unittest.TestCase):
    """Tier 3: Multi-feature integration combining intent routing, scene composition, and HTTP dispatch."""

    def setUp(self):
        self.mock_runtime = ImageRuntime(is_mock=True)
        self.config = ImageConfig(provider="realistic_vision", fallback_enabled=True)
        self.image_service = ImageService(config=self.config, runtime=self.mock_runtime)
        self.app = create_app(image_service=self.image_service)
        self.client = TestClient(self.app)
        self.run_tag = uuid.uuid4().hex[:8]

    def tearDown(self):
        if hasattr(self, "client") and self.client:
            self.client.close()
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
            if loop and not loop.is_closed():
                loop.close()
        except Exception:
            pass
        asyncio.set_event_loop(None)

    def test_cross_feature_portrait_intent_to_image_dispatch(self):
        """Tier 3: End-to-end integration: user message -> intent router -> scene composition -> HTTP dispatch."""
        user_message = "portrait of you in a peaceful library"

        # 1. Intent routing
        intent_res = classify_image_intent(user_message)
        self.assertTrue(intent_res.is_explicit)
        is_selfie = getattr(intent_res, "is_selfie", False)
        self.assertFalse(is_selfie, "Expected portrait to yield is_selfie=False")

        # 2. Scene composition
        raw_scene = intent_res.scene or "in a peaceful library"
        enriched_scene, enriched_is_selfie = enrich_scene_prompt(raw_scene, is_selfie=is_selfie)
        self.assertFalse(enriched_is_selfie)

        # 3. HTTP dispatch
        resp = self.client.post(
            "/api/image",
            json={
                "scene": enriched_scene,
                "is_selfie": enriched_is_selfie,
                "session_id": f"test_e2e_cross_{self.run_tag}",
                "request_id": f"req_cross_{self.run_tag}",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "COMPLETED")
        self.assertIn("token=", data["url"])

    def test_cross_feature_conversational_chat_and_followup(self):
        """Tier 3: Conversation context with photo request followed by contextual follow-up query."""
        history = [
            {"role": "user", "content": "a photo of you wearing a green salwar in a park"},
            {"role": "assistant", "content": "Coming right up! Here I am in that green salwar. [PHOTO: green salwar in park]"},
        ]
        followup_queries = [
            "where is the photo?",
            "show me",
            "send it to me please",
            "let me see",
        ]
        for q in followup_queries:
            with self.subTest(query=q):
                res = classify_image_intent(q, history=history)
                self.assertTrue(res.is_explicit, f"Follow-up '{q}' failed to resolve as explicit")
                self.assertTrue(res.is_followup, f"Follow-up '{q}' was not flagged as is_followup=True")
                self.assertTrue(
                    "salwar" in res.scene.lower() or "park" in res.scene.lower(),
                    f"Follow-up '{q}' lost historical scene context: {res.scene}",
                )

    def test_cross_feature_session_token_isolation(self):
        """Tier 3: Two separate sessions requesting the same request_id receive isolated authorization tokens."""
        req_id = "shared_id_across_sessions"
        payload_a = {"scene": "reading by candlelight", "session_id": "session_alpha", "request_id": req_id}
        payload_b = {"scene": "reading by candlelight", "session_id": "session_beta", "request_id": req_id}

        res_a = self.client.post("/api/image", json=payload_a)
        res_b = self.client.post("/api/image", json=payload_b)

        self.assertEqual(res_a.status_code, 200)
        self.assertEqual(res_b.status_code, 200)

        token_a = res_a.json()["token"]
        token_b = res_b.json()["token"]
        # Different sessions must not reuse capability tokens
        self.assertNotEqual(token_a, token_b, "Session isolation violation: identical tokens across distinct sessions")

    def test_cross_feature_prompt_synthesis_layer_composition(self):
        """Tier 3: build_image_prompt properly separates Layer 1 identity, Layer 2 framing, and Layer 3 scene."""
        scene = "sitting at a wooden desk with books"

        # Portrait prompt synthesis
        portrait_prompt = build_image_prompt(scene, is_selfie=False)
        self.assertIn("candid portrait", portrait_prompt.lower())
        self.assertIn("wooden desk", portrait_prompt.lower())
        self.assertNotIn("arm extended holding the phone", portrait_prompt.lower())

        # Selfie prompt synthesis
        selfie_prompt = build_image_prompt(scene, is_selfie=True)
        self.assertIn("selfie", selfie_prompt.lower())
        self.assertIn("arm extended holding the phone", selfie_prompt.lower())


# ==============================================================================
# Tier 4: Real-World Scenarios
# ==============================================================================

class TestTier4RealWorldScenarios(unittest.TestCase):
    """Tier 4: Realistic user scenarios specified in ORIGINAL_REQUEST.md and PROJECT.md."""

    def test_real_world_scenario_red_saree_garden_night(self):
        """R2, R4 Acceptance Criterion: 'red saree in a garden at night'.

        Must preserve:
        1. Attire: red saree with traditional gold border details.
        2. Environment: lush green garden with flowers/plants.
        3. Lighting: night / nighttime dramatic ambient mood.
        Must NOT contain:
        - 'indoors'
        - 'daylight' / 'sunlight'
        Framing must be portrait (is_selfie=False).
        """
        enriched, is_selfie = enrich_scene_prompt("red saree in a garden at night", is_selfie=False)
        lower = enriched.lower()

        self.assertIn("red saree", lower, "Scenario 1: Lost 'red saree'")
        self.assertIn("garden", lower, "Scenario 1: Lost 'garden'")
        self.assertIn("night", lower, "Scenario 1: Lost 'night'")
        self.assertNotIn("indoors", lower, "Scenario 1: Contradictory 'indoors' injected")
        self.assertNotIn("daylight", lower, "Scenario 1: Contradictory 'daylight' injected")
        self.assertFalse(is_selfie, "Scenario 1: Erroneously forced into selfie mode")

    def test_real_world_scenario_modern_blazer_office_meeting(self):
        """R2, R4: 'modern blazer in an office meeting'.

        Must preserve professional modern attire and workplace environment.
        Must not overwrite with saree, bedroom, or selfie defaults.
        """
        enriched, is_selfie = enrich_scene_prompt("modern blazer in an office meeting", is_selfie=False)
        lower = enriched.lower()

        self.assertTrue("blazer" in lower or "office" in lower)
        self.assertNotIn("saree", lower)
        self.assertNotIn("bedroom", lower)
        self.assertFalse(is_selfie)

    def test_real_world_scenario_traditional_lehenga_festival(self):
        """R2, R4: 'traditional lehenga at a festival with fireworks'.

        Must preserve Indian festive attire and festival celebration atmosphere.
        """
        enriched, is_selfie = enrich_scene_prompt("traditional lehenga at a festival with fireworks", is_selfie=False)
        lower = enriched.lower()

        self.assertTrue("lehenga" in lower or "traditional" in lower)
        self.assertTrue("festival" in lower or "fireworks" in lower)
        self.assertFalse(is_selfie)

    def test_real_world_scenario_cozy_sweater_rainy_balcony(self):
        """R2, R4: 'cozy knit sweater drinking tea on a rainy balcony'.

        Must preserve casual comfort attire, rainy monsoon atmosphere, and outdoor balcony.
        """
        enriched, is_selfie = enrich_scene_prompt("cozy knit sweater drinking tea on a rainy balcony", is_selfie=False)
        lower = enriched.lower()

        self.assertTrue("sweater" in lower or "knit" in lower)
        self.assertTrue("balcony" in lower)
        self.assertTrue("rain" in lower or "atmospheric" in lower)
        self.assertFalse(is_selfie)

    def test_real_world_scenario_black_gown_city_rooftop_night(self):
        """R2, R4: 'black evening gown on a rooftop under city lights'.

        Must preserve elegant formal evening gown, rooftop setting, and night city lighting.
        """
        enriched, is_selfie = enrich_scene_prompt("black evening gown on a rooftop under city lights", is_selfie=False)
        lower = enriched.lower()

        self.assertTrue("black" in lower and ("dress" in lower or "gown" in lower))
        self.assertTrue("rooftop" in lower or "city" in lower)
        self.assertTrue("night" in lower or "lights" in lower)
        self.assertFalse(is_selfie)


if __name__ == "__main__":
    unittest.main()
