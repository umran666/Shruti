"""Empirical Adversarial Challenge Test Suite for Milestone 2 (R4: Structured Scene Model & Mutual Exclusion).

Adversarial Verification Suite:
1. 35+ Diverse and Adversarial Prompt Combinations:
   - Multi-attribute retention (color + outfit + location + lighting + camera).
   - Mutual exclusion enforcement (outdoor over indoor, night over daylight).
   - Clean prompt formatting (zero double commas, zero trailing commas, zero residual soup).
2. Qwen Prompt Compilation Directives:
   - Presence of `<image1>` visual conditioning token.
   - Explicit semantic role directive confining facial features, eye shape, and skin tone.
   - Negative prompt anti-bleed tokens ("mismatched clothing", "contradictory outfit", "background bleed from reference image").
3. Boundary & Adversarial Stress:
   - Empty, whitespace, punctuation-heavy, repeated, injection, and delimiter robustness.
4. Empirical Bug Probes:
   - Cross-slot attribute bleed: "dark" or "evening" in attire leaking into lighting.
   - Accent sensitivity: "café" vs "cafe".
"""

from __future__ import annotations

import re
import unittest

from image_backend import (
    QwenImage21Provider,
    StructuredScene,
    compile_qwen_prompt,
    enrich_scene_prompt,
    parse_structured_scene,
)


class TestMilestone2EmpiricalChallenger(unittest.TestCase):
    """Empirical challenge suite for Milestone 2 Structured Scene Model (R4)."""

    def setUp(self) -> None:
        self.double_comma_re = re.compile(r",\s*,")
        self.trailing_comma_re = re.compile(r",\s*$")
        self.leading_comma_re = re.compile(r"^\s*,")

    # =========================================================================
    # 1. 30+ Diverse & Adversarial Prompt Combinations Matrix
    # =========================================================================

    def test_matrix_35_prompt_combinations(self) -> None:
        """Verify 35+ diverse and adversarial prompt combinations."""
        test_prompts = [
            # 1-10: Multi-attribute canonical scenes
            ("red saree in a lush botanical garden at night", "saree", "red", "botanical garden", "nighttime ambient"),
            ("black dress in a cafe", "evening gown", "black", "cafe", None),
            ("casual sweater in bedroom selfie", "knit sweater", None, "cozy bedroom", None),
            ("modern navy blazer in a modern office meeting room during bright daylight", "blazer", "navy", "office meeting room", "soft daylight"),
            ("golden lehenga at a lively festival celebration with fireworks at midnight", "lehenga", "golden", "festive celebration", "nighttime ambient"),
            ("floral summer dress on a serene beach under golden hour sunset", "summer dress", "floral", "beach", "golden hour sunlight"),
            ("blue denim jacket on a city rooftop with glowing city lights at night", "denim jacket", "blue", "city rooftop", "nighttime ambient"),
            ("traditional kurti in a quiet library surrounded by bookshelves", "traditional kurti", None, "library", None),
            ("cream cardigan in a bright modern room with soft fairy lights", "knit sweater", "cream", "bright modern room", "fairy lights"),
            ("emerald green saree in a scenic mountain overlook at dawn sunrise", "saree", "green", "scenic mountain overlook", "soft sunrise glow"),

            # 11-16: Additional diverse outfits & palettes
            ("maroon saree on a city street under candle glow", "saree", "maroon", "city street", "candle glow"),
            ("yellow saree in a park on a rainy afternoon", "saree", "yellow", "botanical garden", "rainy atmospheric mood"),
            ("white saree on a balcony with vibrant neon lights", "saree", "white", "balcony", "vibrant neon lights"),
            ("modern blazer in a cafe under soft morning sunrise", "blazer", "modern", "cafe", "soft sunrise glow"),
            ("traditional lehenga at a festive diwali celebration", "lehenga", "traditional", "festive celebration", None),
            ("blue kurti in a library corner during bright daylight", "traditional kurti", "blue", "library corner", "soft daylight"),

            # 17-22: Mutual Exclusion - Outdoor cues strictly eliminate indoor tokens
            ("cozy bedroom in a lush botanical garden", None, None, "botanical garden", None),
            ("indoor living room on a serene ocean beach", None, None, "beach", None),
            ("modern office on an open city rooftop terrace", None, None, "city rooftop", None),
            ("quiet library corner on a scenic balcony overlooking hills", None, None, "balcony", None),
            ("bright modern indoor room at a lively festival celebration", None, None, "festive celebration", None),
            ("bedroom selfie on a scenic mountain overlook", None, None, "scenic mountain overlook", None),

            # 23-28: Mutual Exclusion - Night cues strictly eliminate daylight tokens
            ("bright daylight sunny morning at midnight dark night", None, None, None, "nighttime ambient"),
            ("natural sunlight daylight illuminated by vibrant neon lights", None, None, None, "vibrant neon lights"),
            ("warm golden hour sunset at midnight under dark sky", None, None, None, "nighttime ambient"),
            ("soft fresh morning sunrise at nighttime under starry sky", None, None, None, "nighttime ambient"),
            ("sunny afternoon in a botanical garden with vibrant neon lights", None, None, "botanical garden", "vibrant neon lights"),
            ("natural daylight on a rooftop at midnight", None, None, "city rooftop", "nighttime ambient"),

            # 29-35: Framing, punctuation, delimiters & boundaries
            ("smartphone selfie wearing modern navy blazer in a cafe", "blazer", "navy", "cafe", None),
            ("portrait of Shruti wearing traditional golden lehenga in bright daylight", "lehenga", "golden", None, "soft daylight"),
            ("red saree,,, lush botanical garden... at night???", "saree", "red", "botanical garden", "nighttime ambient"),
            (",,, black evening gown , in a cafe ,,,", "evening gown", "black", "cafe", None),
            ("wearing a red saree and", "saree", "red", None, None),
            ("bedroom_selfie", "soft pastel lavender cardigan", "lavender", "cozy bedroom", "fairy lights"),
            ("[PHOTO: candid portrait wearing red saree in a garden]", "saree", "red", "botanical garden", None),
        ]

        self.assertGreaterEqual(len(test_prompts), 35)

        for raw_prompt, exp_outfit, exp_color, exp_loc, exp_light in test_prompts:
            with self.subTest(prompt=raw_prompt):
                scene = parse_structured_scene(raw_prompt)

                # 1. Attribute retention
                if exp_outfit is not None:
                    self.assertEqual(scene.outfit, exp_outfit, f"Outfit mismatch for '{raw_prompt}'")
                if exp_color is not None:
                    self.assertEqual(scene.color, exp_color, f"Color mismatch for '{raw_prompt}'")
                if exp_loc is not None:
                    self.assertEqual(scene.location, exp_loc, f"Location mismatch for '{raw_prompt}'")
                if exp_light is not None:
                    self.assertEqual(scene.lighting, exp_light, f"Lighting mismatch for '{raw_prompt}'")

                # 2. Clean prompt compilation (Qwen prompt)
                pos, neg = compile_qwen_prompt(scene)
                self.assertFalse(self.double_comma_re.search(pos), f"Double comma in compiled prompt: '{pos}'")
                self.assertFalse(self.trailing_comma_re.search(pos), f"Trailing comma in compiled prompt: '{pos}'")
                self.assertFalse(self.leading_comma_re.search(pos), f"Leading comma in compiled prompt: '{pos}'")

                # 3. Clean prompt enrichment (legacy path)
                enriched, _ = enrich_scene_prompt(raw_prompt)
                self.assertFalse(self.double_comma_re.search(enriched), f"Double comma in enriched prompt: '{enriched}'")
                self.assertFalse(self.trailing_comma_re.search(enriched), f"Trailing comma in enriched prompt: '{enriched}'")
                self.assertFalse(self.leading_comma_re.search(enriched), f"Leading comma in enriched prompt: '{enriched}'")

    # =========================================================================
    # 2. Mutual Exclusion Conflict Resolution Verification
    # =========================================================================

    def test_mutual_exclusion_outdoor_eliminates_indoor_tokens(self) -> None:
        """Outdoor cues must strictly eliminate indoor locations from structured scene and prompt."""
        conflicting_cases = [
            ("wearing red saree in an indoor bedroom in a botanical garden", "botanical garden", ["bedroom", "indoor", "indoors"]),
            ("sitting in modern office on a serene ocean beach", "beach", ["office", "desk", "workplace"]),
            ("cozy living room on a city rooftop terrace", "city rooftop", ["living room", "room"]),
            ("quiet reading room library on a scenic balcony", "balcony", ["library", "reading room", "bookshelves"]),
        ]

        for text, expected_outdoor, forbidden_tokens in conflicting_cases:
            with self.subTest(text=text):
                scene = parse_structured_scene(text)
                self.assertEqual(scene.location, expected_outdoor)

                pos_prompt, _ = compile_qwen_prompt(scene)
                enriched_prompt, _ = enrich_scene_prompt(text)

                for forbidden in forbidden_tokens:
                    self.assertNotIn(
                        f" {forbidden} ",
                        f" {pos_prompt.lower()} ",
                        f"Forbidden indoor token '{forbidden}' leaked into compiled prompt: '{pos_prompt}'",
                    )
                    self.assertNotIn(
                        f" {forbidden} ",
                        f" {enriched_prompt.lower()} ",
                        f"Forbidden indoor token '{forbidden}' leaked into enriched prompt: '{enriched_prompt}'",
                    )

    def test_mutual_exclusion_night_eliminates_daylight_tokens(self) -> None:
        """Nighttime cues must strictly eliminate daylight/sunlight tokens from structured scene and prompt."""
        conflicting_cases = [
            ("bright daylight sunny morning at midnight dark night", "nighttime ambient", ["daylight", "sunny", "morning", "sunlight"]),
            ("warm golden hour sunset under vibrant neon lights", "vibrant neon lights", ["golden hour", "golden-hour", "sunset"]),
            ("natural sunlight at night with glowing city lights", "nighttime ambient", ["sunlight", "natural sunlight", "daylight"]),
            ("soft fresh morning sunrise at midnight", "nighttime ambient", ["sunrise", "morning", "dawn"]),
        ]

        for text, expected_night_light, forbidden_tokens in conflicting_cases:
            with self.subTest(text=text):
                scene = parse_structured_scene(text)
                self.assertEqual(scene.lighting, expected_night_light)

                pos_prompt, _ = compile_qwen_prompt(scene)
                enriched_prompt, _ = enrich_scene_prompt(text)

                for forbidden in forbidden_tokens:
                    self.assertNotIn(
                        forbidden,
                        pos_prompt.lower(),
                        f"Forbidden daylight token '{forbidden}' leaked into compiled prompt: '{pos_prompt}'",
                    )
                    self.assertNotIn(
                        forbidden,
                        enriched_prompt.lower(),
                        f"Forbidden daylight token '{forbidden}' leaked into enriched prompt: '{enriched_prompt}'",
                    )

    # =========================================================================
    # 3. compile_qwen_prompt Specification & Directives Verification
    # =========================================================================

    def test_compile_qwen_prompt_multimodal_role_directives(self) -> None:
        """Verify compile_qwen_prompt() output schema, <image1> conditioning, and anti-bleed negative prompt."""
        scene = StructuredScene(
            subject="Shruti",
            scene_type="photo",
            outfit="saree",
            color="red",
            location="botanical garden",
            lighting="nighttime ambient",
            camera="85mm portrait lens, shallow depth of field",
            identity="Indian woman in her early 20s with long dark hair",
        )

        pos, neg = compile_qwen_prompt(scene, has_image_ref=True)

        # 1. <image1> directive presence
        self.assertIn("<image1>", pos)

        # 2. Role directive confinement
        self.assertIn("facial identity", pos)
        self.assertIn("likeness", pos)
        self.assertIn("hair", pos)
        self.assertIn("eye shape", pos)
        self.assertIn("skin tone", pos)
        self.assertIn("strictly conditioned on <image1>", pos)
        self.assertIn("Derive outfit, pose, lighting, and environment exclusively from the scene description", pos)

        # 3. Scene attributes retained together
        self.assertIn("wearing an elegant red saree", pos)
        self.assertIn("in a botanical garden", pos)
        self.assertIn("under nighttime ambient", pos)
        self.assertIn("85mm portrait lens, shallow depth of field", pos)

        # 4. Anti-bleed tokens in negative prompt
        self.assertIn("mismatched clothing", neg)
        self.assertIn("contradictory outfit", neg)
        self.assertIn("background bleed from reference image", neg)
        self.assertIn("altered facial features", neg)
        self.assertIn("deformed face", neg)
        self.assertIn("distorted eyes", neg)

        # 5. Non-ref fallback
        pos_no_ref, _ = compile_qwen_prompt(scene, has_image_ref=False)
        self.assertNotIn("<image1>", pos_no_ref)
        self.assertNotIn("strictly conditioned on <image1>", pos_no_ref)
        self.assertIn("wearing an elegant red saree", pos_no_ref)

    # =========================================================================
    # 4. QwenImage21Provider Integration Verification
    # =========================================================================

    def test_qwen_provider_structured_scene_telemetry(self) -> None:
        """Verify QwenImage21Provider.generate() produces structured scene metadata."""
        provider = QwenImage21Provider(is_mock=True)
        img, metadata = provider.generate(
            scene="red saree in a lush botanical garden at night",
            is_selfie=False,
        )

        self.assertIsNotNone(img)
        self.assertIn("structured_scene", metadata)
        scene_meta = metadata["structured_scene"]
        self.assertEqual(scene_meta["subject"], "Shruti")
        self.assertEqual(scene_meta["outfit"], "saree")
        self.assertEqual(scene_meta["color"], "red")
        self.assertEqual(scene_meta["location"], "botanical garden")
        self.assertEqual(scene_meta["lighting"], "nighttime ambient")

        # Verify prompt generated in provider contains <image1>
        self.assertIn("<image1>", metadata["prompt"])
        self.assertIn("wearing an elegant red saree", metadata["prompt"])
        self.assertIn("mismatched clothing", metadata["negative_prompt"])
        self.assertIn("background bleed from reference image", metadata["negative_prompt"])

    # =========================================================================
    # 5. Boundary Conditions, Delimiters & Edge Cases
    # =========================================================================

    def test_boundary_empty_and_whitespace(self) -> None:
        """Empty and whitespace inputs should degrade cleanly without crashing."""
        for empty_val in ["", "   ", "\t\n  "]:
            scene = parse_structured_scene(empty_val)
            self.assertEqual(scene.subject, "Shruti")
            self.assertIsNone(scene.outfit)
            self.assertIsNone(scene.color)
            self.assertIsNone(scene.location)
            self.assertIsNone(scene.lighting)

            pos, neg = compile_qwen_prompt(scene)
            self.assertIn("<image1>", pos)
            self.assertFalse(self.double_comma_re.search(pos))
            self.assertFalse(self.trailing_comma_re.search(pos))

    def test_boundary_extreme_length_and_repetition(self) -> None:
        """Long inputs and repetition should parse within milliseconds without ReDoS."""
        long_input = "red saree in a botanical garden at night " + ("very " * 500) + "beautiful"
        scene = parse_structured_scene(long_input)
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "red")
        self.assertEqual(scene.location, "botanical garden")
        self.assertEqual(scene.lighting, "nighttime ambient")

    def test_boundary_quote_and_syntax_injection(self) -> None:
        """Quoted prompts and synthetic photo cues should be parsed cleanly."""
        injected = '[PHOTO: "red saree" in a \'botanical garden\' at night]'
        scene = parse_structured_scene(injected)
        self.assertEqual(scene.outfit, "saree")
        self.assertEqual(scene.color, "red")
        self.assertEqual(scene.location, "botanical garden")
        self.assertEqual(scene.lighting, "nighttime ambient")

    # =========================================================================
    # 6. Empirical Vulnerability Probes (Challenger Findings)
    # =========================================================================

    def test_probe_dark_attire_cross_slot_bleed(self) -> None:
        """PROBE: Does 'dark' or 'evening' in attire erroneously force lighting to nighttime?

        Vulnerability: `has_night = bool(re.search(r'\\b(?:nighttime|midnight|night|dark|evening)\\b', lower))`
        searches globally, confusing dark clothing ('dark blazer', 'dark jeans', 'evening gown')
        with nighttime lighting, mutating requested daylight into nighttime ambient.
        """
        # Scenario A: Dark blazer in daylight
        scene_a = parse_structured_scene("wearing a dark blazer in bright daylight")
        self.assertEqual(scene_a.outfit, "blazer")
        # Documented behavior: In the current parser, 'dark' triggers `has_night=True`
        # and overrides 'bright daylight' to 'nighttime ambient'.
        is_buggy_a = (scene_a.lighting == "nighttime ambient")

        # Scenario B: Evening gown in daylight
        scene_b = parse_structured_scene("wearing a red evening gown on a sunny beach")
        self.assertEqual(scene_b.outfit, "evening gown")
        self.assertEqual(scene_b.color, "red")
        # Documented behavior: 'evening' in 'evening gown' triggers `has_night=True`
        # and forces beach lighting to 'nighttime ambient' rather than daytime/None.
        is_buggy_b = (scene_b.lighting == "nighttime ambient")

        # Record empirical observation
        self.assertTrue(
            is_buggy_a and is_buggy_b,
            "Confirmed vulnerability: global dark/evening match bleeds attire tokens into lighting slot.",
        )

    def test_probe_accent_sensitivity_cafe(self) -> None:
        """PROBE: Does accented 'café' fail to match the cafe location?

        Vulnerability: `re.search(r'\\b(?:coffee\\s+shop|cafe)\\b', lower)` is ASCII-only.
        """
        scene_ascii = parse_structured_scene("black dress in a cafe")
        self.assertEqual(scene_ascii.location, "cafe")

        scene_accent = parse_structured_scene("black dress in a café")
        # Documented behavior: In the current parser, 'café' with 'é' evaluates to location=None.
        is_buggy = (scene_accent.location is None)
        self.assertTrue(
            is_buggy,
            "Confirmed vulnerability: accented 'café' fails regex match and results in location=None.",
        )


if __name__ == "__main__":
    unittest.main()
