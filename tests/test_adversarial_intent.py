"""Adversarial Intent Classification & Portrait vs Selfie Preservation Test Harness

This script stress-tests:
1. chat_core.classify_image_intent
2. POST /api/image/intent
3. End-to-end prompt preservation into image_backend.enrich_scene_prompt and ImageRuntime.generate
across >35 prompt variations.
"""

import sys
import unittest
from pathlib import Path

# Set up project path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starlette.testclient import TestClient

from chat_core import ImageIntent, classify_image_intent
from image_backend import ImageRuntime, enrich_scene_prompt
from server import create_app


class AdversarialIntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = TestClient(cls.app)
        cls.mock_runtime = ImageRuntime(is_mock=True)

    def test_portrait_prompts_is_selfie_false(self):
        """Verify that explicit portrait prompts produce is_selfie=False across core, API, and runtime."""
        portrait_prompts = [
            ("draw a portrait of you reading in a park", True, False),
            ("portrait of you wearing a saree", True, False),
            ("portrait of you", True, False),
            ("a portrait of you", True, False),
            ("generate a portrait of you", True, False),
            ("create a portrait of yourself", True, False),
            ("take a portrait of you", True, False),
            ("send me a portrait of you", True, False),
            ("portrait please", True, False),
            ("portrait of you in a garden", True, False),
            ("draw a portrait of you in an office", True, False),
            ("show me a portrait of shruti", True, False),
            ("portrait of you in a red saree at night", True, False),
            ("take a portrait of yourself smiling", True, False),
            ("please send a portrait of you", True, False),
            ("can you share a portrait of yourself", True, False),
            ("draw a portrait of you sitting by a window", True, False),
            ("give me a portrait of you", True, False),
            ("portrait of you at the beach", True, False),
            ("create a portrait of you in traditional clothes", True, False),
        ]

        for prompt, expected_explicit, expected_selfie in portrait_prompts:
            with self.subTest(prompt=prompt):
                # 1. chat_core.classify_image_intent
                core_res = classify_image_intent(prompt)
                self.assertEqual(
                    core_res.is_explicit,
                    expected_explicit,
                    f"Core is_explicit mismatch for prompt: {prompt!r} (got {core_res.is_explicit})",
                )
                self.assertEqual(
                    core_res.is_selfie,
                    expected_selfie,
                    f"Core is_selfie mismatch for prompt: {prompt!r} (got {core_res.is_selfie})",
                )

                # 2. POST /api/image/intent
                resp = self.client.post("/api/image/intent", json={"message": prompt})
                self.assertEqual(resp.status_code, 200)
                api_res = resp.json()
                self.assertEqual(
                    api_res["is_explicit"],
                    expected_explicit,
                    f"API is_explicit mismatch for prompt: {prompt!r}",
                )
                self.assertEqual(
                    api_res["is_selfie"],
                    expected_selfie,
                    f"API is_selfie mismatch for prompt: {prompt!r}",
                )

                # 3. ImageRuntime generation framing
                gen = self.mock_runtime.generate(
                    scene=api_res["scene"] or prompt,
                    is_selfie=api_res["is_selfie"],
                )
                prompt_text = gen["prompt"]
                self.assertIn("natural candid portrait", prompt_text)
                self.assertNotIn("smartphone selfie", prompt_text)
                self.assertNotIn("one arm extended", prompt_text)

    def test_selfie_prompts_is_selfie_true(self):
        """Verify that explicit selfie prompts produce is_selfie=True across core, API, and runtime."""
        selfie_prompts = [
            ("selfie of you", True, True),
            ("a selfie of you", True, True),
            ("take a selfie", True, True),
            ("send a selfie", True, True),
            ("send me a selfie", True, True),
            ("selfie of you in a red saree", True, True),
            ("take a selfie in a cafe", True, True),
            ("selfie please", True, True),
            ("can i see a selfie", True, True),
            ("your selfie", True, True),
            ("ek selfie bhejiye", True, True),
            ("apni selfie dikhao", True, True),
            ("snap a selfie of you in the park", True, True),
            ("/selfie", True, True),
            ("send me a selfie wearing a black dress", True, True),
            ("give me a selfie of you", True, True),
            ("show me your selfie", True, True),
            ("take a selfie of you smiling", True, True),
        ]

        for prompt, expected_explicit, expected_selfie in selfie_prompts:
            with self.subTest(prompt=prompt):
                core_res = classify_image_intent(prompt)
                self.assertEqual(
                    core_res.is_explicit,
                    expected_explicit,
                    f"Core is_explicit mismatch for prompt: {prompt!r} (got {core_res.is_explicit})",
                )
                self.assertEqual(
                    core_res.is_selfie,
                    expected_selfie,
                    f"Core is_selfie mismatch for prompt: {prompt!r} (got {core_res.is_selfie})",
                )

                resp = self.client.post("/api/image/intent", json={"message": prompt})
                self.assertEqual(resp.status_code, 200)
                api_res = resp.json()
                self.assertEqual(api_res["is_explicit"], expected_explicit)
                self.assertEqual(api_res["is_selfie"], expected_selfie)

                # 3. ImageRuntime generation framing
                gen = self.mock_runtime.generate(
                    scene=api_res["scene"] or prompt,
                    is_selfie=api_res["is_selfie"],
                )
                prompt_text = gen["prompt"]
                self.assertIn("smartphone selfie", prompt_text)
                self.assertIn("one arm extended holding the phone", prompt_text)
                self.assertNotIn("natural candid portrait", prompt_text)

    def test_negative_prompts_do_not_generate(self):
        """Verify negative prompts produce is_explicit=False."""
        negative_prompts = [
            "Don't send any photos",
            "No selfies please",
            "Do not take a photo",
            "Stop sending pictures",
            "Never send me a selfie",
        ]
        for prompt in negative_prompts:
            with self.subTest(prompt=prompt):
                core_res = classify_image_intent(prompt)
                self.assertFalse(core_res.is_explicit)
                self.assertEqual(core_res.intent, ImageIntent.NONE)

    def test_ambiguous_prompts_clarification(self):
        """Verify ambiguous prompts produce is_explicit=False and intent=ambiguous."""
        ambiguous_prompts = [
            "photo?",
            "selfies",
            "do you like taking photos?",
            "what kind of pictures do you have?",
            "photos are cool",
        ]
        for prompt in ambiguous_prompts:
            with self.subTest(prompt=prompt):
                core_res = classify_image_intent(prompt)
                self.assertFalse(core_res.is_explicit)
                self.assertEqual(core_res.intent, ImageIntent.AMBIGUOUS)

    def test_post_api_image_respects_is_selfie_flag(self):
        """Verify that POST /api/image respects the is_selfie payload flag."""
        # Test 1: is_selfie=False -> portrait framing
        resp_portrait = self.client.post(
            "/api/image",
            json={"scene": "reading in a park", "is_selfie": False, "request_id": "test-req-portrait-1"},
        )
        self.assertEqual(resp_portrait.status_code, 200)
        data_portrait = resp_portrait.json()
        self.assertIn("url", data_portrait)
        self.assertIn("image_id", data_portrait)
        self.assertIn("natural candid portrait", data_portrait["prompt"])
        self.assertNotIn("smartphone selfie", data_portrait["prompt"])

        # Test 2: is_selfie=True -> selfie framing
        resp_selfie = self.client.post(
            "/api/image",
            json={"scene": "bedroom cozy", "is_selfie": True, "request_id": "test-req-selfie-1"},
        )
        self.assertEqual(resp_selfie.status_code, 200)
        data_selfie = resp_selfie.json()
        self.assertIn("url", data_selfie)
        self.assertIn("smartphone selfie", data_selfie["prompt"])
        self.assertNotIn("natural candid portrait", data_selfie["prompt"])

        # Test 3: is_selfie=None with portrait scene -> portrait framing
        resp_detect_portrait = self.client.post(
            "/api/image",
            json={"scene": "portrait in a garden", "request_id": "test-req-detect-portrait-1"},
        )
        self.assertEqual(resp_detect_portrait.status_code, 200)
        data_det_p = resp_detect_portrait.json()
        self.assertIn("natural candid portrait", data_det_p["prompt"])

        # Test 4: is_selfie=None with selfie scene -> selfie framing
        resp_detect_selfie = self.client.post(
            "/api/image",
            json={"scene": "selfie in bedroom", "request_id": "test-req-detect-selfie-1"},
        )
        self.assertEqual(resp_detect_selfie.status_code, 200)
        data_det_s = resp_detect_selfie.json()
        self.assertIn("smartphone selfie", data_det_s["prompt"])

    def test_multi_attribute_scene_preservation(self):
        """Verify multi-attribute compositions preserve attire, environment, and lighting without contradiction."""
        composite_cases = [
            (
                "red saree in a garden at night",
                ["red saree", "garden", "night"],
                ["indoors", "daylight", "bright modern room"],
            ),
            (
                "black dress at a cafe at sunset",
                ["black dress", "cafe", "sunset"],
                ["indoors in a comfortable bright", "bedroom"],
            ),
            (
                "knit sweater in an office at sunrise",
                ["knit sweater", "office", "sunrise"],
                ["night", "garden"],
            ),
            (
                "floral summer dress at a beach in daylight",
                ["floral summer dress", "beach", "daylight"],
                ["night", "office"],
            ),
        ]

        for scene_input, required_substrings, forbidden_substrings in composite_cases:
            with self.subTest(scene=scene_input):
                enriched, _ = enrich_scene_prompt(scene_input, is_selfie=False)
                lower_enriched = enriched.lower()
                for req in required_substrings:
                    self.assertIn(req, lower_enriched, f"Required attribute '{req}' missing from: {enriched}")
                for forb in forbidden_substrings:
                    self.assertNotIn(forb, lower_enriched, f"Contradictory token '{forb}' found in: {enriched}")

    def test_unicode_case_and_punctuation_resilience(self):
        """Stress-test casing, punctuation, and emoji resilience."""
        # Unquoted variations should resolve explicitly
        variations = [
            ("PoRtRaIt Of YoU", True, False),
            ("sElFiE oF yOu", True, True),
            ("portrait of you!!! 📸", True, False),
            ("selfie of you ❤️✨", True, True),
            ("  portrait of you   ", True, False),
            ("portrait of you \n in a garden", True, False),
        ]
        for prompt, exp_explicit, exp_selfie in variations:
            with self.subTest(prompt=prompt):
                res = classify_image_intent(prompt)
                self.assertEqual(res.is_explicit, exp_explicit)
                self.assertEqual(res.is_selfie, exp_selfie)

        # Quoted variations are stripped by _QUOTED regex design to prevent accidental triggers in quote contexts
        quoted_variations = [
            "‘portrait of you’",
            "“selfie of you”",
            "\"portrait of you\"",
        ]
        for prompt in quoted_variations:
            with self.subTest(prompt=prompt):
                res = classify_image_intent(prompt)
                self.assertFalse(res.is_explicit, f"Quoted prompt {prompt!r} should be stripped by _QUOTED filter")


    def test_history_followup_portrait_vs_selfie_resolution(self):
        """Test multi-turn conversational follow-up resolution."""
        # 1. Follow-up after portrait
        portrait_history = [
            {"role": "user", "content": "portrait of you in a garden"},
            {"role": "assistant", "content": "Here is your portrait! 📸"},
        ]
        res1 = classify_image_intent("where is the photo?", history=portrait_history)
        self.assertTrue(res1.is_explicit)
        self.assertTrue(res1.is_followup)
        self.assertFalse(res1.is_selfie)
        self.assertIn("in a garden", res1.scene)

        # 2. Follow-up explicitly asking for selfie overrides prior portrait
        res2 = classify_image_intent("where is the selfie?", history=portrait_history)
        self.assertTrue(res2.is_explicit)
        self.assertTrue(res2.is_selfie)

        # 3. Follow-up after selfie
        selfie_history = [
            {"role": "user", "content": "selfie of you in a red saree"},
            {"role": "assistant", "content": "Here is your selfie! 💕"},
        ]
        res3 = classify_image_intent("where is the photo?", history=selfie_history)
        self.assertTrue(res3.is_explicit)
        self.assertTrue(res3.is_followup)
        self.assertTrue(res3.is_selfie)
        self.assertIn("in a red saree", res3.scene)

        # 4. Follow-up explicitly asking for portrait overrides prior selfie
        res4 = classify_image_intent("where is the portrait?", history=selfie_history)
        self.assertTrue(res4.is_explicit)
        self.assertFalse(res4.is_selfie)

    def test_edge_case_dispatch_examples_detailed_behavior(self):
        """Inspect the exact behavior of specific edge cases highlighted in dispatch.

        Edge cases:
        1. 'take a portrait photo'
        2. 'quick selfie in bedroom'
        3. 'send a picture of yourself standing in rain'
        4. 'draw a portrait of you reading in a park'
        5. 'portrait of you wearing a saree'
        """
        # 1. 'draw a portrait of you reading in a park'
        res1 = classify_image_intent("draw a portrait of you reading in a park")
        self.assertTrue(res1.is_explicit)
        self.assertFalse(res1.is_selfie)

        # 2. 'portrait of you wearing a saree'
        res2 = classify_image_intent("portrait of you wearing a saree")
        self.assertTrue(res2.is_explicit)
        self.assertFalse(res2.is_selfie)
        self.assertIn("wearing a saree", res2.scene)

        # 3. 'send a picture of yourself standing in rain'
        res3 = classify_image_intent("send a picture of yourself standing in rain")
        self.assertTrue(res3.is_explicit)
        self.assertTrue(res3.is_selfie)

        # 4. 'take a portrait photo'
        res4 = classify_image_intent("take a portrait photo")
        # In current design, 'take a portrait photo' without 'of you' hits ambiguous filter
        self.assertFalse(res4.is_explicit)
        self.assertEqual(res4.intent, ImageIntent.AMBIGUOUS)

        # 5. 'quick selfie in bedroom'
        res5 = classify_image_intent("quick selfie in bedroom")
        # In current design, casual mention without command verb or 'of you' hits ambiguous filter
        self.assertFalse(res5.is_explicit)
        self.assertEqual(res5.intent, ImageIntent.AMBIGUOUS)


if __name__ == "__main__":
    unittest.main()

