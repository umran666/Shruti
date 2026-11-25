"""Unit tests for 8-Dimensional Structured Scene Model & Native Multimodal Facial Identity Conditioning (Milestone 2).

Authoritative References:
- ORIGINAL_REQUEST.md (Requirements R3, R4)
- PROJECT.md (Structured Scene Model & Facial Identity Conditioning Interface Contracts)
- explorer_v3_survey_2/analysis.md & handoff.md

Test Coverage:
1. StructuredScene dataclass attributes, defaults, dictionary serialization & deserialization.
2. Multi-slot deterministic semantic parser extraction across diverse outfits, colors, locations, lightings, and framing.
3. Mutual exclusion rules (indoor vs outdoor conflict resolution, day vs night conflict resolution).
4. Multimodal prompt compilation with native <image1> semantic role binding, clothing/decor bleed prevention, and focused negative prompt.
5. Backward compatibility and clean string synthesis of enrich_scene_prompt().
6. End-to-end integration with QwenImage21Provider.generate() structured metadata.
"""

import unittest
from pathlib import Path

from image_backend import (
    SHRUTI_SCENES,
    QwenImage21Provider,
    StructuredScene,
    compile_qwen_prompt,
    enrich_scene_prompt,
    parse_structured_scene,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestStructuredSceneDataclass(unittest.TestCase):
    """Test StructuredScene 8-dimensional schema and serialization contracts."""

    def test_default_attributes(self):
        """StructuredScene defaults to Shruti persona, photo scene type, and canonical identity."""
        scene = StructuredScene()
        self.assertEqual(scene.subject, "Shruti")
        self.assertEqual(scene.scene_type, "photo")
        self.assertIsNone(scene.outfit)
        self.assertIsNone(scene.color)
        self.assertIsNone(scene.location)
        self.assertIsNone(scene.lighting)
        self.assertIsNone(scene.camera)
        self.assertEqual(scene.identity, "Indian woman in her early 20s with long dark hair")

    def test_custom_all_8_dimensions_initialization(self):
        """StructuredScene explicitly accepts and stores all 8 dimensions."""
        scene = StructuredScene(
            subject="Shruti",
            scene_type="portrait",
            outfit="saree",
            color="emerald green",
            location="botanical garden",
            lighting="sunset golden hour",
            camera="85mm prime f/1.8",
            identity="South Asian woman in her early 20s",
        )
        self.assertEqual(scene.subject, "Shruti")
        self.assertEqual(scene.scene_type, "portrait")
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "emerald green")
        self.assertEqual(scene.location, "botanical garden")
        self.assertEqual(scene.lighting, "sunset golden hour")
        self.assertEqual(scene.camera, "85mm prime f/1.8")
        self.assertEqual(scene.identity, "South Asian woman in her early 20s")

    def test_to_dict_and_from_dict_serialization_roundtrip(self):
        """to_dict() and from_dict() perform exact round-trip serialization."""
        original = StructuredScene(
            subject="Shruti",
            scene_type="selfie",
            outfit="knit sweater",
            color="cream",
            location="cozy bedroom",
            lighting="fairy lights",
            camera="close-up smartphone camera, slightly high angle",
            identity="Indian woman in her early 20s with long dark hair",
        )
        serialized = original.to_dict()
        self.assertIsInstance(serialized, dict)
        self.assertEqual(serialized["subject"], "Shruti")
        self.assertEqual(serialized["scene_type"], "selfie")
        self.assertEqual(serialized["outfit"], "knit sweater")
        self.assertEqual(serialized["color"], "cream")
        self.assertEqual(serialized["location"], "cozy bedroom")
        self.assertEqual(serialized["lighting"], "fairy lights")
        self.assertEqual(serialized["camera"], "close-up smartphone camera, slightly high angle")
        self.assertEqual(serialized["identity"], "Indian woman in her early 20s with long dark hair")

        reconstructed = StructuredScene.from_dict(serialized)
        self.assertEqual(original, reconstructed)

    def test_from_dict_filters_unknown_keys(self):
        """from_dict() ignores unexpected metadata fields without raising KeyError or TypeError."""
        data = {
            "subject": "Shruti",
            "scene_type": "photo",
            "outfit": "blazer",
            "color": "navy",
            "location": "office",
            "lighting": "daylight",
            "camera": "85mm",
            "identity": "Indian woman",
            "extra_unrecognized_key": "unexpected_value",
            "seed": 42,
        }
        scene = StructuredScene.from_dict(data)
        self.assertEqual(scene.outfit, "blazer")
        self.assertFalse(hasattr(scene, "extra_unrecognized_key"))

    def test_to_qwen_prompt_delegation(self):
        """StructuredScene.to_qwen_prompt() delegates directly to compile_qwen_prompt()."""
        scene = StructuredScene(subject="Shruti", outfit="saree", color="red")
        pos, neg = scene.to_qwen_prompt(has_image_ref=True)
        self.assertIn("<image1>", pos)
        self.assertIn("red saree", pos)
        self.assertIn("deformed face", neg)


class TestMultiSlotSemanticParser(unittest.TestCase):
    """Test deterministic multi-slot semantic parser mapping unstructured queries to StructuredScene."""

    def test_parse_traditional_red_saree_garden_night(self):
        """Parses combined traditional attire, outdoor location, and night lighting."""
        query = "photo of you wearing a red saree in a garden at night"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.subject, "Shruti")
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "red")
        self.assertIn("garden", scene.location or "")
        self.assertIn("night", scene.lighting or "")

    def test_parse_modern_navy_blazer_office_portrait(self):
        """Parses contemporary professional attire, workplace setting, and portrait framing."""
        query = "portrait of you wearing a modern navy blazer in an office meeting"
        scene = parse_structured_scene(query, is_selfie=False)
        self.assertEqual(scene.scene_type, "portrait")
        self.assertEqual(scene.outfit, "blazer")
        self.assertEqual(scene.color, "navy")
        self.assertIn("office", scene.location or "")
        self.assertIn("portrait", scene.camera or "")

    def test_parse_traditional_lehenga_festival_fireworks(self):
        """Parses festive lehenga attire and festival celebration environment."""
        query = "send a photo of you in a traditional lehenga at a festival with fireworks"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.outfit, "lehenga")
        self.assertIn("festive celebration", scene.location or "")

    def test_parse_cozy_sweater_balcony_selfie(self):
        """Parses casual knit sweater, rainy balcony environment, and selfie framing."""
        query = "selfie of you wearing a cozy knit sweater drinking coffee on a rainy balcony"
        scene = parse_structured_scene(query, is_selfie=True)
        self.assertEqual(scene.scene_type, "selfie")
        self.assertEqual(scene.outfit, "knit sweater")
        self.assertEqual(scene.location, "balcony")
        self.assertIn("rain", scene.lighting or "")
        self.assertIn("smartphone", scene.camera or "")

    def test_parse_black_evening_gown_rooftop_city_lights(self):
        """Parses black evening gown, city rooftop, and night ambient lights."""
        query = "portrait of you wearing a black evening gown on a rooftop under city lights"
        scene = parse_structured_scene(query, is_selfie=False)
        self.assertEqual(scene.scene_type, "portrait")
        self.assertEqual(scene.outfit, "evening gown")
        self.assertEqual(scene.color, "black")
        self.assertIn("rooftop", scene.location or "")

    def test_parse_bedroom_selfie_defaults(self):
        """'bedroom_selfie' keyword maps to canonical companion bedroom scene."""
        scene = parse_structured_scene("bedroom_selfie")
        self.assertEqual(scene.scene_type, "selfie")
        self.assertIn("cardigan", scene.outfit or "")
        self.assertEqual(scene.color, "lavender")
        self.assertIn("bedroom", scene.location or "")
        self.assertIn("fairy lights", scene.lighting or "")
        self.assertIn("smartphone", scene.camera or "")

    def test_parse_empty_input_defaults(self):
        """Empty or whitespace input defaults to clean photo scene without crashing."""
        scene = parse_structured_scene("")
        self.assertEqual(scene.subject, "Shruti")
        self.assertEqual(scene.scene_type, "photo")
        self.assertIsNone(scene.outfit)
        self.assertIsNone(scene.location)

        scene_selfie = parse_structured_scene("", is_selfie=True)
        self.assertEqual(scene_selfie.scene_type, "selfie")
        self.assertIn("smartphone", scene_selfie.camera or "")

    def test_parse_special_characters_and_emojis(self):
        """Punctuation, backticks, quotes, and emojis are sanitized without corrupting slots."""
        query = "```photo``` of you in 'emerald saree' with 🌺✨ flowers at beach at sunset! 🌅"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "emerald")
        self.assertEqual(scene.location, "beach")
        self.assertIn("golden hour", scene.lighting or "")

    def test_parse_multiple_names_preserves_shruti(self):
        """Mention of peer or user names (e.g. Priya) does not overwrite subject Shruti."""
        query = "photo of you and Priya at a cafe"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.subject, "Shruti")
        self.assertEqual(scene.location, "cafe")

    def test_parse_camera_lens_explicit_mention(self):
        """User explicit mention of lens optics takes precedence."""
        scene_85mm = parse_structured_scene("85mm portrait of you in garden")
        self.assertIn("85mm", scene_85mm.camera or "")

        scene_35mm = parse_structured_scene("35mm photo in cafe")
        self.assertIn("35mm", scene_35mm.camera or "")

    def test_parse_everyday_locations_and_contextual_pronoun_cleanup(self):
        """Parses store/mall/kitchen/gym/pool/car and strips 'of yours' contextually without global strip."""
        store_query = "Send me a selfie picture of yours on a store"
        store_scene = parse_structured_scene(store_query, is_selfie=True)
        self.assertEqual(store_scene.scene_type, "selfie")
        self.assertIn("store", (store_scene.location or "").lower())
        self.assertIsNone(store_scene.residual_attributes)
        enriched_store, _ = enrich_scene_prompt(store_query, is_selfie=True)
        self.assertIn("store", enriched_store.lower())
        self.assertNotIn("yours", enriched_store.lower())

        for q, expected_kw in (
            ("selfie in a supermarket", "store"),
            ("photo inside the shopping mall", "mall"),
            ("photo in a modern home kitchen", "kitchen"),
            ("selfie at the gym", "gym"),
            ("photo by the swimming pool", "pool"),
            ("selfie sitting inside a car", "car"),
        ):
            parsed = parse_structured_scene(q)
            self.assertIn(expected_kw, (parsed.location or "").lower(), f"Missing {expected_kw!r} for {q!r}")

        # Safeguard: standalone 'yours' inside scene content is NOT globally stripped
        keep_scene = parse_structured_scene("holding a mug like yours in a garden")
        self.assertEqual(keep_scene.location, "botanical garden")
        self.assertIn("yours", (keep_scene.residual_attributes or "").lower())


class TestMutualExclusionRules(unittest.TestCase):
    """Test mutual exclusion enforcement between contradictory visual cues."""

    def test_outdoor_takes_precedence_over_indoor(self):
        """Outdoor botanical garden strictly overrides indoor living room tokens."""
        query = "in a modern indoor living room in a lush botanical garden"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.location, "botanical garden")
        self.assertNotIn("living room", scene.location or "")
        self.assertNotIn("indoor", scene.location or "")

    def test_night_takes_precedence_over_daylight(self):
        """Nighttime ambient strictly overrides daylight / sunny tokens."""
        query = "wearing a black dress in bright daylight at midnight"
        scene = parse_structured_scene(query)
        self.assertIn("night", scene.lighting or "")
        self.assertNotIn("daylight", scene.lighting or "")
        self.assertNotIn("sunny", scene.lighting or "")

    def test_neon_lights_override_daylight(self):
        """Vibrant neon lighting strictly overrides morning daylight."""
        query = "morning sunrise under vibrant neon lights"
        scene = parse_structured_scene(query)
        self.assertIn("neon", scene.lighting or "")
        self.assertNotIn("morning", scene.lighting or "")
        self.assertNotIn("sunrise", scene.lighting or "")

    def test_combined_outdoor_and_night_mutual_exclusion(self):
        """Simultaneous outdoor and night requests forbid both indoor and daylight tokens."""
        query = "red saree in an indoor bedroom garden in sunny morning daylight at midnight"
        scene = parse_structured_scene(query)
        self.assertEqual(scene.location, "botanical garden")
        self.assertIn("night", scene.lighting or "")

        pos, _ = compile_qwen_prompt(scene, has_image_ref=True)
        pos_lower = pos.lower()
        self.assertNotIn("bedroom", pos_lower)
        self.assertNotIn("indoor", pos_lower)
        self.assertNotIn("sunny", pos_lower)
        self.assertNotIn("daylight", pos_lower)
        self.assertNotIn("morning", pos_lower)


class TestMultimodalPromptCompiler(unittest.TestCase):
    """Test Qwen-Image-2.1 multimodal prompt synthesis, <image1> binding, and negative filtering."""

    def test_multimodal_vision_token_injection(self):
        """When has_image_ref is True, <image1> visual token is injected."""
        scene = StructuredScene(subject="Shruti", scene_type="selfie")
        pos, _ = compile_qwen_prompt(scene, has_image_ref=True)
        self.assertIn("<image1>", pos)

    def test_semantic_role_binding_directive(self):
        """Multimodal prompt binds <image1> solely to facial identity, eyes, and skin tone."""
        scene = parse_structured_scene("wearing a red saree on a balcony")
        pos, _ = compile_qwen_prompt(scene, has_image_ref=True)
        self.assertIn("<image1>", pos)
        self.assertIn("facial identity", pos)
        self.assertIn("red saree", pos)

    def test_zero_image_reference_fallback(self):
        """When has_image_ref is False, <image1> token is omitted."""
        scene = StructuredScene(subject="Shruti")
        pos, _ = compile_qwen_prompt(scene, has_image_ref=False)
        self.assertNotIn("<image1>", pos)
        self.assertIn("Shruti", pos)

    def test_negative_prompt_facial_distortion_filter(self):
        """Negative prompt filters deformed face, distorted eyes, and malformed anatomy."""
        scene = StructuredScene()
        _, neg = compile_qwen_prompt(scene)
        self.assertIn("deformed face", neg)
        self.assertIn("distorted eyes", neg)
        self.assertIn("bad anatomy", neg)

    def test_negative_prompt_clothing_and_decor_bleed_shield(self):
        """Negative prompt explicitly excludes background and clothing bleed from reference image."""
        scene = StructuredScene(subject="Shruti")
        _, neg = compile_qwen_prompt(scene)
        self.assertIn("background bleed from reference image", neg)
        self.assertIn("mismatched clothing", neg)
        self.assertIn("contradictory outfit", neg)

    def test_negative_prompt_never_excludes_shruti(self):
        """Negative prompt must never contain the persona subject name Shruti."""
        scene = StructuredScene(subject="Shruti")
        _, neg = compile_qwen_prompt(scene)
        self.assertNotIn("Shruti", neg)


class TestEnrichScenePromptBackwardCompatibility(unittest.TestCase):
    """Test enrich_scene_prompt() backward compatibility and clean synthesis."""

    def test_empty_string_and_bedroom_selfie(self):
        """Empty prompt and 'bedroom_selfie' return canonical bedroom template."""
        empty_res, empty_selfie = enrich_scene_prompt("")
        self.assertEqual(empty_res, SHRUTI_SCENES["bedroom_selfie"])
        self.assertTrue(empty_selfie)

        bed_res, bed_selfie = enrich_scene_prompt("bedroom_selfie")
        self.assertEqual(bed_res, SHRUTI_SCENES["bedroom_selfie"])
        self.assertTrue(bed_selfie)

    def test_clean_synthesis_no_dangling_residuals(self):
        """Compound queries synthesize cleanly without dangling commas or trailing fragmented clauses."""
        query = "cozy bedroom selfie wearing a soft pastel lavender cardigan over a delicate floral top"
        enriched, is_selfie = enrich_scene_prompt(query)
        self.assertTrue(is_selfie)
        self.assertIn("cardigan", enriched.lower())
        self.assertIn("bedroom", enriched.lower())
        # Must not end in dangling comma, period, or trailing preposition
        self.assertFalse(enriched.endswith(","))
        self.assertFalse(enriched.endswith("over a delicate floral top"))

    def test_preservation_and_conflict_avoidance(self):
        """Preserves red saree, garden, and night without injecting indoors or daylight."""
        enriched, is_selfie = enrich_scene_prompt("red saree in a garden at night", is_selfie=False)
        self.assertFalse(is_selfie)
        lower = enriched.lower()
        self.assertIn("red saree", lower)
        self.assertIn("garden", lower)
        self.assertIn("night", lower)
        self.assertNotIn("indoors", lower)
        self.assertNotIn("daylight", lower)


class TestQwenProviderStructuredIntegration(unittest.TestCase):
    """Test QwenImage21Provider integration with StructuredScene and multimodal compilation."""

    def test_qwen_provider_generate_incorporates_structured_scene_metadata(self):
        """QwenImage21Provider.generate() produces structured_scene dictionary in metadata."""
        provider = QwenImage21Provider(device="cpu", is_mock=True)
        img, meta = provider.generate("wearing a red saree in a garden at night", is_selfie=False)

        self.assertIn("structured_scene", meta)
        s_scene = meta["structured_scene"]
        self.assertEqual(s_scene["subject"], "Shruti")
        self.assertEqual(s_scene["outfit"], "saree")
        self.assertEqual(s_scene["color"], "red")
        self.assertIn("garden", s_scene["location"] or "")
        self.assertIn("night", s_scene["lighting"] or "")

        # Multimodal prompt verification
        self.assertIn("<image1>", meta["prompt"])
        self.assertIn("red saree", meta["prompt"])
        self.assertNotIn("indoors", meta["prompt"].lower())
        self.assertNotIn("daylight", meta["prompt"].lower())

    def test_compile_qwen_prompt_selfie_framing_adherence(self):
        """When scene.scene_type is 'selfie', compile_qwen_prompt outputs 'selfie photo'."""
        scene = parse_structured_scene("smartphone selfie wearing lavender cardigan")
        pos, _ = compile_qwen_prompt(scene, has_image_ref=True)
        self.assertIn("photorealistic selfie photo of Shruti", pos)
        self.assertIn("selfie", pos)


if __name__ == "__main__":
    unittest.main()
