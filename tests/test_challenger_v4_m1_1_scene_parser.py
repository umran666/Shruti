"""Empirical Challenger Verification Test Suite for Milestone 1: Scene Parser & Swimwear.

Authoritative Mandate: challenger_v4_m1_1
Empirically stress-test the new scene parser, prompt enrichment, and swimwear/suit
disambiguation logic in image_backend.py:
1. Test exact user scenarios from acceptance criteria:
   - "Submitting 'Send a selfie in a red saree' creates an explicit photo request
      preserving the saree outfit and classifying as a selfie."
   - "Submitting 'Picture of you in a bikini at sunset' preserves clothing and
      environment without LLM-invented substitutions."
2. Adversarial inputs:
   - "Picture in a red bikini at the beach during sunset with sunglasses" ->
      verify bikini, beach, sunset, and residual sunglasses are preserved.
   - "In a business suit" vs "In a bathing suit" ->
      verify business suit is blazer and bathing suit is swimwear, no collision!
   - Conflicting indoor/outdoor or day/night tokens in residual chunks ->
      verify conflict filtering.
3. 35+ diverse and adversarial scene inputs tested in a standalone empirical suite.
4. Output verification & CanonicalPhotoRequest lifecycle contracts.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

from starlette.testclient import TestClient

from chat_core import ImageIntent, classify_image_intent
from image_backend import (
    CanonicalPhotoRequest,
    ImageJobState,
    StructuredScene,
    enrich_scene_prompt,
    parse_structured_scene,
    verify_image_output,
)
from image_service import ImageConfig, ImageService
from server import create_app


class TestMilestone1SceneParserEmpirical(unittest.TestCase):
    """Rigorous empirical test suite evaluating Milestone 1 scene parsing and prompt enrichment."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = ImageConfig(provider="realistic_vision", api_key="", fallback_enabled=True)
        cls.service = ImageService(cls.config)
        # Create test client with mock service
        cls.app = create_app(image_service=cls.service)
        cls.client = TestClient(cls.app)

    # =========================================================================
    # 1. Exact Acceptance Criteria Scenarios
    # =========================================================================

    def test_ac1_selfie_in_red_saree_intent_and_scene(self) -> None:
        """Scenario: Submitting 'Send a selfie in a red saree'.

        Must:
        1. Classify as explicit photo request with is_selfie=True and intent EXPLICIT_SELFIE.
        2. Parse structured scene preserving outfit='saree', color='red', scene_type='selfie'.
        3. Assign close-up smartphone camera.
        4. Enrich prompt with red saree, rich gold border, bindi, delicate jewelry.
        5. Successfully dispatch via API returning CanonicalPhotoRequest result.
        """
        user_input = "Send a selfie in a red saree"

        # 1. Intent Classification
        intent = classify_image_intent(user_input)
        self.assertTrue(intent.is_explicit, f"Expected explicit intent for '{user_input}'")
        self.assertTrue(intent.is_selfie, f"Expected is_selfie=True for '{user_input}'")
        self.assertEqual(intent.intent, ImageIntent.EXPLICIT_SELFIE)

        # 2. Scene Parsing
        scene = parse_structured_scene(user_input, is_selfie=intent.is_selfie)
        self.assertEqual(scene.scene_type, "selfie")
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "red")
        self.assertIn("smartphone", scene.camera.lower())

        # 3. Prompt Enrichment
        enriched, is_selfie_flag = enrich_scene_prompt(user_input, is_selfie=intent.is_selfie)
        self.assertTrue(is_selfie_flag)
        self.assertIn("saree", enriched.lower())
        self.assertIn("red", enriched.lower())
        self.assertIn("gold", enriched.lower())
        self.assertIn("bindi", enriched.lower())

        # 4. CanonicalPhotoRequest Construction
        canon = CanonicalPhotoRequest(
            request_id="req-ac1-001",
            session_id="sess-ac1",
            user_name="tester",
            original_user_instruction=user_input,
            structured_scene=scene,
            is_selfie=intent.is_selfie,
        )
        self.assertEqual(canon.structured_scene.outfit, "saree")
        self.assertEqual(canon.structured_scene.color, "red")
        self.assertTrue(canon.is_selfie)

        # 5. Full API End-to-End Execution
        resp = self.client.post(
            "/api/image",
            json={
                "request_id": "req-ac1-001",
                "session_id": "sess-ac1",
                "user_name": "tester",
                "original_user_instruction": user_input,
                "is_selfie": True,
                "wait": True,
            },
        )
        self.assertEqual(resp.status_code, 200, f"API error: {resp.text}")
        data = resp.json()
        self.assertIn(data.get("status"), (ImageJobState.COMPLETED.value, "COMPLETED"))
        self.assertTrue(data.get("url", "").startswith("/api/image/view/"))
        self.assertIn("token", data.get("url", ""))

    def test_ac2_picture_of_you_in_bikini_at_sunset(self) -> None:
        """Scenario: Submitting 'Picture of you in a bikini at sunset'.

        Must:
        1. Classify as explicit photo request with is_selfie=False and intent EXPLICIT_SCENE.
        2. Parse structured scene preserving outfit='bikini', lighting='golden hour sunlight'.
        3. Enrich prompt preserving bikini and sunset/golden-hour lighting.
        4. Omit LLM-invented substitutions (no cardigans, bedrooms, sarees, or fairy lights).
        5. Successfully dispatch via API.
        """
        user_input = "Picture of you in a bikini at sunset"

        # 1. Intent Classification
        intent = classify_image_intent(user_input)
        self.assertTrue(intent.is_explicit, f"Expected explicit intent for '{user_input}'")
        self.assertFalse(intent.is_selfie, f"Expected is_selfie=False for '{user_input}'")
        self.assertEqual(intent.intent, ImageIntent.EXPLICIT_SCENE)

        # 2. Scene Parsing
        scene = parse_structured_scene(user_input, is_selfie=intent.is_selfie)
        self.assertEqual(scene.outfit, "bikini")
        self.assertIn("golden hour", scene.lighting.lower())

        # 3. Prompt Enrichment
        enriched, is_selfie_flag = enrich_scene_prompt(user_input, is_selfie=intent.is_selfie)
        self.assertFalse(is_selfie_flag)
        self.assertIn("bikini", enriched.lower())
        self.assertTrue(
            "sunset" in enriched.lower() or "golden-hour" in enriched.lower() or "golden hour" in enriched.lower(),
            f"Expected sunset/golden-hour in '{enriched}'",
        )

        # Verify ZERO invented substitutions
        for forbidden in ["cardigan", "bedroom", "fairy lights", "saree", "lehenga", "kurti"]:
            self.assertNotIn(forbidden, enriched.lower(), f"Invented substitution '{forbidden}' detected in '{enriched}'")

        # 4. API Dispatch
        resp = self.client.post(
            "/api/image",
            json={
                "request_id": "req-ac2-002",
                "session_id": "sess-ac2",
                "user_name": "tester",
                "original_user_instruction": user_input,
                "is_selfie": False,
                "wait": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn(data.get("status"), (ImageJobState.COMPLETED.value, "COMPLETED"))

    # =========================================================================
    # 2. Adversarial Disambiguation: Swimwear vs. Business Suits
    # =========================================================================

    def test_suit_disambiguation_business_vs_bathing(self) -> None:
        """Adversarial Challenge: Verify absolute disambiguation between suits.

        - 'In a business suit' -> blazer / professional attire (NEVER swimwear).
        - 'In a bathing suit' -> bathing suit / swimwear (NEVER blazer/business suit).
        - 'In a swimsuit' -> swimsuit / swimwear (NEVER blazer).
        - 'In a monokini' -> monokini / swimwear (NEVER blazer).
        - 'In a pant suit' -> blazer / professional attire.
        - 'In a suit' -> blazer / professional attire.
        """
        cases = [
            ("In a business suit", "blazer", ["swimwear", "bikini", "bathing suit", "swimsuit"]),
            ("In a bathing suit", "bathing suit", ["blazer", "business suit", "office"]),
            ("In a swimsuit", "swimsuit", ["blazer", "business suit"]),
            ("In a monokini", "monokini", ["blazer", "business suit"]),
            ("In a pant suit", "blazer", ["swimwear", "bikini", "bathing suit"]),
            ("In a suit", "blazer", ["swimwear", "bikini", "bathing suit"]),
            ("Navy business suit in a modern office", "blazer", ["swimwear", "bathing suit"]),
            ("Floral bathing suit at a tropical beach", "bathing suit", ["blazer", "business suit"]),
            ("Red bikini at the beach", "bikini", ["blazer", "business suit"]),
            ("Bathing suit in an office", "bathing suit", ["blazer"]),
            ("Business suit at the beach", "blazer", ["swimwear", "bathing suit", "bikini"]),
        ]

        for text, expected_outfit, forbidden_terms in cases:
            with self.subTest(text=text):
                scene = parse_structured_scene(text)
                self.assertEqual(
                    scene.outfit,
                    expected_outfit,
                    f"For '{text}', expected outfit '{expected_outfit}', got '{scene.outfit}'",
                )
                enriched, _ = enrich_scene_prompt(text)
                enriched_lower = enriched.lower()
                for bad in forbidden_terms:
                    self.assertNotIn(
                        bad,
                        enriched_lower,
                        f"Collision! For input '{text}', forbidden term '{bad}' appeared in '{enriched}'",
                    )

    # =========================================================================
    # 3. Adversarial Residual Attribute Preservation & Conflict Filtering
    # =========================================================================

    def test_adversarial_residual_sunglasses_and_attributes_preserved(self) -> None:
        """Adversarial Challenge: 'Picture in a red bikini at the beach during sunset with sunglasses'.

        Verify bikini, beach, sunset, and residual sunglasses are preserved together.
        """
        inp = "Picture in a red bikini at the beach during sunset with sunglasses"
        scene = parse_structured_scene(inp)

        self.assertEqual(scene.outfit, "bikini")
        self.assertEqual(scene.color, "red")
        self.assertEqual(scene.location, "beach")
        self.assertIn("golden hour", scene.lighting.lower())
        self.assertIsNotNone(scene.residual_attributes)
        self.assertIn("sunglasses", scene.residual_attributes.lower())

        enriched, _ = enrich_scene_prompt(inp)
        enriched_lower = enriched.lower()
        self.assertIn("bikini", enriched_lower)
        self.assertIn("red", enriched_lower)
        self.assertIn("beach", enriched_lower)
        self.assertTrue("sunset" in enriched_lower or "golden-hour" in enriched_lower or "golden hour" in enriched_lower)
        self.assertIn("sunglasses", enriched_lower)

    def test_conflict_filtering_outdoor_strips_indoor_residuals(self) -> None:
        """Adversarial Challenge: Outdoor locations must strictly filter indoor residual tokens.

        e.g. 'bikini on the beach at sunset indoors in the bedroom'
        Must retain beach and sunset, but strip 'indoors' and 'bedroom' from residual attributes.
        """
        inp = "bikini on the beach at sunset indoors in the bedroom"
        scene = parse_structured_scene(inp)

        self.assertEqual(scene.location, "beach")
        self.assertIn("golden hour", scene.lighting.lower())

        enriched, _ = enrich_scene_prompt(inp)
        enriched_lower = enriched.lower()

        # Outdoor environment preserved
        self.assertIn("beach", enriched_lower)
        # Contradictory indoor tokens purged
        self.assertNotIn("indoors", enriched_lower)
        self.assertNotIn("bedroom", enriched_lower)
        self.assertNotIn("living room", enriched_lower)

    def test_conflict_filtering_night_strips_daylight_residuals(self) -> None:
        """Adversarial Challenge: Night scenes must strictly filter daylight/sunny residual tokens.

        e.g. 'red bikini at the beach at midnight with bright daylight and sunny morning'
        Must retain midnight ambient, but strip daylight, sunny, and morning tokens.
        """
        inp = "red bikini at the beach at midnight with bright daylight and sunny morning"
        scene = parse_structured_scene(inp)

        self.assertIn("night", scene.lighting.lower())

        enriched, _ = enrich_scene_prompt(inp)
        enriched_lower = enriched.lower()

        # Night preserved
        self.assertIn("night", enriched_lower)
        # Contradictory daylight tokens purged
        self.assertNotIn("daylight", enriched_lower)
        self.assertNotIn("sunny", enriched_lower)
        self.assertNotIn("morning", enriched_lower)

    def test_conflict_filtering_simultaneous_outdoor_and_night_resolution(self) -> None:
        """Adversarial Challenge: Both outdoor and night mutual exclusion simultaneously.

        e.g. 'black evening gown on city street at midnight in an indoor office during sunny afternoon with diamond necklace'
        Location: city street (outdoor). Lighting: nighttime ambient (night).
        Residuals: indoor office and sunny afternoon must be purged; diamond necklace must be preserved!
        """
        inp = (
            "black evening gown on city street at midnight in an indoor office "
            "during sunny afternoon with diamond necklace"
        )
        scene = parse_structured_scene(inp)

        self.assertEqual(scene.outfit, "evening gown")
        self.assertEqual(scene.location, "city street")
        self.assertIn("night", scene.lighting.lower())

        enriched, _ = enrich_scene_prompt(inp)
        enriched_lower = enriched.lower()

        # Attire, location, lighting preserved
        self.assertIn("evening gown", enriched_lower)
        self.assertIn("city street", enriched_lower)
        self.assertIn("night", enriched_lower)

        # Legitimate accessory preserved
        self.assertIn("diamond necklace", enriched_lower)

        # Contradictory tokens purged
        self.assertNotIn("office", enriched_lower)
        self.assertNotIn("sunny", enriched_lower)
        self.assertNotIn("afternoon", enriched_lower)

    # =========================================================================
    # 4. Matrix of 35 Diverse & Adversarial Scene Inputs
    # =========================================================================

    def test_matrix_35_diverse_and_adversarial_scenes(self) -> None:
        """Empirical evaluation of 35 diverse and adversarial scene inputs.

        Verifies:
        - Deterministic parsing into correct slots.
        - Proper prompt enrichment.
        - Zero formatting corruption (no double commas, no leading/trailing commas).
        """
        adversarial_matrix: list[dict[str, Any]] = [
            # 1. AC1 scenario
            {"input": "Send a selfie in a red saree", "outfit": "saree", "color": "red", "selfie": True},
            # 2. AC2 scenario
            {"input": "Picture of you in a bikini at sunset", "outfit": "bikini", "light_contains": "golden hour", "selfie": False},
            # 3. Residual preservation with sunglasses
            {"input": "Picture in a red bikini at the beach during sunset with sunglasses", "outfit": "bikini", "color": "red", "loc": "beach", "res_contains": "sunglasses"},
            # 4. Business suit disambiguation
            {"input": "In a business suit", "outfit": "blazer"},
            # 5. Bathing suit disambiguation
            {"input": "In a bathing suit", "outfit": "bathing suit"},
            # 6. Swimsuit variant
            {"input": "In a swimsuit", "outfit": "swimsuit"},
            # 7. Monokini variant
            {"input": "In a monokini", "outfit": "monokini"},
            # 8. Pant suit variant
            {"input": "In a pant suit", "outfit": "blazer"},
            # 9. Generic suit variant
            {"input": "In a suit", "outfit": "blazer"},
            # 10. Navy business suit in office
            {"input": "Navy business suit in a modern office", "outfit": "blazer", "color": "navy", "loc": "office meeting room"},
            # 11. Floral bathing suit at beach
            {"input": "Floral bathing suit at a tropical beach", "outfit": "bathing suit", "color": "floral", "loc": "beach"},
            # 12. Traditional kurti with reading glasses
            {"input": "Traditional kurti in a quiet library surrounded by bookshelves with reading glasses", "outfit": "traditional kurti", "loc": "library", "res_contains": "reading glasses"},
            # 13. Golden lehenga at festival with fireworks
            {"input": "Golden lehenga at a lively festival celebration with fireworks at midnight", "outfit": "lehenga", "color": "golden", "loc": "festive celebration", "light_contains": "night"},
            # 14. Denim jacket holding coffee cup
            {"input": "Blue denim jacket in a warm cafe holding a coffee cup", "outfit": "denim jacket", "color": "blue", "loc": "cafe", "res_contains": "coffee cup"},
            # 15. Knit sweater in cabin on rainy day
            {"input": "Cozy knit sweater in a rustic cabin on a rainy afternoon", "outfit": "knit sweater", "loc": "cozy rustic cabin", "light_contains": "rain"},
            # 16. Summer dress with balloons
            {"input": "Floral summer dress in botanical garden with colorful balloons", "outfit": "summer dress", "color": "floral", "loc": "botanical garden", "res_contains": "balloons"},
            # 17. Black evening gown with neon lights
            {"input": "Black evening gown on a scenic rooftop balcony illuminated by vibrant neon lights", "outfit": "evening gown", "color": "black", "loc": "city rooftop", "light_contains": "neon"},
            # 18. Emerald saree with lotus flower
            {"input": "Selfie in an emerald green saree at sunrise holding a lotus flower", "outfit": "saree", "color": "green", "light_contains": "sunrise", "res_contains": "lotus", "selfie": True},
            # 19. Yellow monokini on a boat
            {"input": "Picture of you in a yellow monokini on a boat with ocean waves", "outfit": "monokini", "color": "yellow", "res_contains": "boat"},
            # 20. Pink swimsuit on balcony with straw hat
            {"input": "Pink swimsuit on a scenic balcony under soft fairy lights wearing a straw hat", "outfit": "swimsuit", "color": "pink", "loc": "balcony", "light_contains": "fairy lights", "res_contains": "straw hat"},
            # 21. Modern blazer on mountain
            {"input": "Modern blazer on a scenic mountain overlook at golden hour", "outfit": "blazer", "loc": "scenic mountain overlook", "light_contains": "golden hour"},
            # 22. White bikini with aviator sunglasses
            {"input": "White bikini at seaside at dusk with aviator sunglasses", "outfit": "bikini", "color": "white", "loc": "beach", "light_contains": "golden hour", "res_contains": "sunglasses"},
            # 23. Traditional saree in bedroom
            {"input": "Traditional saree in cozy bedroom with fairy lights", "outfit": "saree", "loc": "cozy bedroom", "light_contains": "fairy lights"},
            # 24. Cardigan with headphones
            {"input": "Cardigan in coffee shop with headphones listening to music", "outfit": "knit sweater", "loc": "cafe", "res_contains": "headphones"},
            # 25. Bathing suit in office cross-setting
            {"input": "In a bathing suit in an office", "outfit": "bathing suit", "loc": "office meeting room"},
            # 26. Business suit at beach cross-setting
            {"input": "In a business suit at the beach", "outfit": "blazer", "loc": "beach"},
            # 27. Canonical bedroom_selfie shortcut
            {"input": "bedroom_selfie", "outfit": "soft pastel lavender cardigan", "color": "lavender", "loc": "cozy bedroom", "selfie": True},
            # 28. Whitespace only input
            {"input": "     ", "outfit": None, "loc": None},
            # 29. Punctuation flooded input
            {"input": "!!!Send a selfie in a red saree??? --with sunglasses...", "outfit": "saree", "color": "red", "res_contains": "sunglasses", "selfie": True},
            # 30. Uppercase input
            {"input": "RED BIKINI AT SUNSET WITH SUNGLASSES", "outfit": "bikini", "color": "red", "light_contains": "golden hour", "res_contains": "sunglasses"},
            # 31. Polite modal request
            {"input": "Can you send a photo in white swimsuit at seaside", "outfit": "swimsuit", "color": "white", "loc": "beach"},
            # 32. Sari spelling variation with silver anklet
            {"input": "Take a selfie in red sari with silver anklet", "outfit": "saree", "color": "red", "res_contains": "silver anklet", "selfie": True},
            # 33. Purple lehenga with gold bangles
            {"input": "Sweet selfie in purple lehenga with gold bangles", "outfit": "lehenga", "color": "purple", "res_contains": "gold bangles", "selfie": True},
            # 34. Knit sweater reading a book
            {"input": "Photo of you in cream knit sweater reading a book", "outfit": "knit sweater", "color": "cream", "res_contains": "reading a book"},
            # 35. Green kurti in park with umbrella
            {"input": "Candid portrait in green kurti near park with umbrella", "outfit": "traditional kurti", "loc": "botanical garden", "res_contains": "umbrella", "selfie": False},
        ]

        self.assertGreaterEqual(len(adversarial_matrix), 30, "Mandate requires at least 30 test inputs")

        for idx, item in enumerate(adversarial_matrix, 1):
            inp = item["input"]
            with self.subTest(idx=idx, prompt=inp):
                is_selfie_override = item.get("selfie")
                scene = parse_structured_scene(inp, is_selfie=is_selfie_override)
                enriched, is_selfie_out = enrich_scene_prompt(inp, is_selfie=is_selfie_override)

                # 1. Formatting integrity: No syntax errors or dangling commas
                self.assertFalse(
                    re.search(r",\s*,", enriched),
                    f"[{idx}] Double comma detected in '{enriched}' for input '{inp}'",
                )
                self.assertFalse(
                    enriched.startswith(","),
                    f"[{idx}] Leading comma detected in '{enriched}' for input '{inp}'",
                )
                self.assertFalse(
                    enriched.endswith(","),
                    f"[{idx}] Trailing comma detected in '{enriched}' for input '{inp}'",
                )

                # 2. Slot assertions
                if "outfit" in item:
                    self.assertEqual(
                        scene.outfit,
                        item["outfit"],
                        f"[{idx}] Expected outfit {item['outfit']!r}, got {scene.outfit!r} for '{inp}'",
                    )
                if "color" in item:
                    self.assertEqual(
                        scene.color,
                        item["color"],
                        f"[{idx}] Expected color {item['color']!r}, got {scene.color!r} for '{inp}'",
                    )
                if "loc" in item:
                    self.assertEqual(
                        scene.location,
                        item["loc"],
                        f"[{idx}] Expected loc {item['loc']!r}, got {scene.location!r} for '{inp}'",
                    )
                if "light_contains" in item:
                    self.assertIsNotNone(
                        scene.lighting,
                        f"[{idx}] Expected lighting containing {item['light_contains']!r}, got None for '{inp}'",
                    )
                    self.assertIn(
                        item["light_contains"],
                        scene.lighting.lower(),
                        f"[{idx}] Expected lighting containing {item['light_contains']!r}, got {scene.lighting!r} for '{inp}'",
                    )
                if "res_contains" in item:
                    self.assertIsNotNone(
                        scene.residual_attributes,
                        f"[{idx}] Expected residual containing {item['res_contains']!r}, got None for '{inp}'",
                    )
                    self.assertIn(
                        item["res_contains"],
                        scene.residual_attributes.lower(),
                        f"[{idx}] Expected residual containing {item['res_contains']!r}, got {scene.residual_attributes!r} for '{inp}'",
                    )
                    self.assertIn(
                        item["res_contains"],
                        enriched.lower(),
                        f"[{idx}] Enriched prompt missing residual {item['res_contains']!r}: '{enriched}'",
                    )
                if "selfie" in item:
                    self.assertEqual(
                        is_selfie_out,
                        item["selfie"],
                        f"[{idx}] Expected is_selfie={item['selfie']}, got {is_selfie_out} for '{inp}'",
                    )

    # =========================================================================
    # 5. Output Verification & Lifecycle Contracts
    # =========================================================================

    def test_verify_image_output_contracts(self) -> None:
        """Verify output integrity checker contracts.

        Must:
        1. Reject non-existent files.
        2. Reject files smaller than 1024 bytes.
        3. Reject corrupted files without PNG/WEBP magic bytes.
        4. Accept valid PNG and WEBP outputs >= 1024 bytes.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # 1. Non-existent file
            non_existent = tmppath / "ghost.png"
            self.assertFalse(verify_image_output(non_existent))

            # 2. Too small (< 1024 bytes)
            small_file = tmppath / "small.png"
            small_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
            self.assertFalse(verify_image_output(small_file))

            # 3. Bad magic bytes (1024 bytes of zeros)
            bad_magic = tmppath / "corrupt.png"
            bad_magic.write_bytes(b"\x00" * 2048)
            self.assertFalse(verify_image_output(bad_magic))

            # 4. Valid PNG (magic bytes + padding >= 1024 bytes)
            valid_png = tmppath / "valid.png"
            valid_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 2048)
            self.assertTrue(verify_image_output(valid_png, require_png=True))
            self.assertTrue(verify_image_output(valid_png, require_png=False))

            # 5. Valid WEBP (RIFF...WEBP >= 1024 bytes)
            valid_webp = tmppath / "valid.webp"
            valid_webp.write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 2048)
            self.assertTrue(verify_image_output(valid_webp, require_png=False))
            self.assertFalse(verify_image_output(valid_webp, require_png=True))

    def test_canonical_photo_request_serialization(self) -> None:
        """Test CanonicalPhotoRequest serialization to/from dictionary."""
        scene = StructuredScene(
            subject="Shruti",
            scene_type="selfie",
            outfit="saree",
            color="red",
            location=None,
            lighting=None,
            camera="close-up smartphone camera, slightly high angle",
            residual_attributes="with gold bindi",
        )
        req = CanonicalPhotoRequest(
            request_id="req-test-123",
            session_id="sess-test-456",
            user_name="ShrutiFan",
            original_user_instruction="Send a selfie in a red saree with gold bindi",
            structured_scene=scene,
            is_selfie=True,
            created_at=1731150000.0,
            epoch=1,
        )

        d = req.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["request_id"], "req-test-123")
        self.assertEqual(d["structured_scene"]["outfit"], "saree")
        self.assertEqual(d["structured_scene"]["residual_attributes"], "with gold bindi")
        self.assertEqual(d["epoch"], 1)

        req_reconstructed = CanonicalPhotoRequest.from_dict(d)
        self.assertEqual(req.request_id, req_reconstructed.request_id)
        self.assertEqual(req.structured_scene.outfit, req_reconstructed.structured_scene.outfit)
        self.assertEqual(req.structured_scene.residual_attributes, req_reconstructed.structured_scene.residual_attributes)
        self.assertEqual(req.epoch, req_reconstructed.epoch)


if __name__ == "__main__":
    unittest.main()
