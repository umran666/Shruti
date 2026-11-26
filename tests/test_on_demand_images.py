"""Regression tests for strictly on-demand image generation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chat_core import (
    ImageIntent,
    classify_image_intent,
    classify_user_intent,
    detect_photo_intent,
    validate_conversation,
)
from image_service import (
    SHRUTI_IDENTITY_ANCHOR,
    ImageConfig,
    ImageService,
    build_prompt,
)


class TestOnDemandImageGeneration(unittest.TestCase):
    def setUp(self):
        self.config = ImageConfig(provider="realistic_vision", api_key="", fallback_enabled=True)
        self.service = ImageService(self.config)

    def test_ordinary_conversation_never_invokes_image_provider(self):
        ordinary_messages = [
            "Hello Shruti, how was your day?",
            "You are so beautiful and gorgeous!",
            "You look stunning today, love.",
            "I love you with all my heart.",
            "I miss you, can you hold me close?",
            "I took a photo of my dog in the park today.",
            "Look at this photo frame on my wall.",
            "Can we just talk about life for a while?",
            "What kind of music do you like?",
        ]
        for msg in ordinary_messages:
            with self.subTest(msg=msg):
                intent_res = classify_image_intent(msg)
                self.assertFalse(
                    intent_res.is_explicit,
                    f"Message '{msg}' incorrectly flagged as explicit image request",
                )
                self.assertEqual(intent_res.intent, ImageIntent.NONE)
                self.assertFalse(detect_photo_intent(msg))

        # Confirm service was never called
        self.assertEqual(self.service.call_count, 0)

    def test_negative_boundaries_never_trigger_image_generation(self):
        negative_messages = [
            "Don't send any photos",
            "No selfies please",
            "Stop sending pictures",
            "Do not take a photo",
            "Never send me a selfie",
        ]
        for msg in negative_messages:
            with self.subTest(msg=msg):
                intent_res = classify_image_intent(msg)
                self.assertFalse(intent_res.is_explicit)
                self.assertEqual(intent_res.intent, ImageIntent.NONE)

        self.assertEqual(self.service.call_count, 0)

    def test_ambiguous_image_requests_prompt_clarification_with_zero_api_calls(self):
        ambiguous_messages = [
            "photo?",
            "selfies",
            "do you like taking photos?",
            "what kind of pictures do you have?",
            "photos are cool",
        ]
        for msg in ambiguous_messages:
            with self.subTest(msg=msg):
                intent_res = classify_image_intent(msg)
                self.assertFalse(
                    intent_res.is_explicit,
                    f"Ambiguous message '{msg}' should NOT be treated as explicit",
                )
                self.assertEqual(intent_res.intent, ImageIntent.AMBIGUOUS)

                # Check system prompt instructs clarification without image generation
                system = validate_conversation(msg, "Alex", [])[0]["content"]
                self.assertIn("mentioned photos or selfies ambiguously", system)
                self.assertIn("Do not send any photo tag", system)
                self.assertIn("asking for clarification", system)
                self.assertIn("NEVER claim you just took, snapped, or sent a photo.", system)

        self.assertEqual(self.service.call_count, 0)

    def test_explicit_selfie_requests_invoke_provider_exactly_once(self):
        explicit_selfie_cases = [
            "selfie of you",
            "photo of you",
            "your selfie",
            "selfie please",
            "Can you send me a selfie?",
            "Take a selfie for me, love",
            "I want to see what you look like, send a pic",
            "Show me your photo please",
            "Send me a picture of yourself",
            "/selfie",
            "apni photo bhejo na",
            "ek selfie bhejiye",
            "apna photo dikhao",
            "mujhe tumhari photo dekhni hai",
        ]
        for idx, msg in enumerate(explicit_selfie_cases, start=1):
            with self.subTest(msg=msg):
                intent_res = classify_image_intent(msg)
                self.assertTrue(
                    intent_res.is_explicit,
                    f"Explicit message '{msg}' failed to be detected",
                )
                self.assertEqual(intent_res.intent, ImageIntent.EXPLICIT_SELFIE)
                self.assertTrue(detect_photo_intent(msg))

                # Calling service once
                req_id = f"test-req-{idx}"
                result = self.service.generate(
                    intent_res.scene, user_name="Alex", request_id=req_id
                )
                self.assertIn("url", result)
                self.assertEqual(self.service.call_count, idx)

    def test_explicit_scene_requests_adapt_context_while_preserving_identity(self):
        scene_cases = [
            ("Show me a photo of you in a red saree", "a red saree"),
            ("Send me a picture of you drinking coffee at a cafe", "drinking coffee at a cafe"),
            ("/imagine Shruti walking in Paris at sunset", "Shruti walking in Paris at sunset"),
        ]
        for msg, expected_scene in scene_cases:
            with self.subTest(msg=msg):
                intent_res = classify_image_intent(msg)
                self.assertTrue(intent_res.is_explicit)
                self.assertEqual(intent_res.intent, ImageIntent.EXPLICIT_SCENE)
                self.assertIn(expected_scene.lower(), intent_res.scene.lower())

                # Check prompt synthesis preserves Shruti's identity anchor
                prompt = build_prompt(intent_res.scene, is_selfie=False)
                self.assertIn(SHRUTI_IDENTITY_ANCHOR, prompt)
                self.assertIn("preserving facial identity", prompt)
                self.assertIn(expected_scene.lower(), prompt.lower())

    def test_deduplication_and_idempotency_prevents_duplicate_provider_calls(self):
        initial_calls = self.service.call_count
        req_id = "unique-turn-req-999"

        # 1st call: should hit provider
        first_res = self.service.generate(
            "cozy sweater selfie", user_name="Alex", request_id=req_id
        )
        self.assertEqual(self.service.call_count, initial_calls + 1)
        self.assertIn("url", first_res)

        # 2nd call (client retry / double click / refresh with same request_id): must return cached result
        second_res = self.service.generate(
            "cozy sweater selfie", user_name="Alex", request_id=req_id
        )
        self.assertEqual(
            self.service.call_count,
            initial_calls + 1,
            "Duplicate request triggered an unwanted downstream provider call!",
        )
        self.assertEqual(first_res["url"], second_res["url"])

    def test_contextual_followup_resolves_to_prior_scene(self):
        history = [
            {"role": "user", "content": "selfie of you wearing a red saree"},
            {"role": "assistant", "content": "Coming right up! Here I am in that red saree. ✨"},
        ]
        followups = [
            "where is the photo?",
            "show me",
            "send it",
            "let me see",
            "i am waiting",
            "where's the selfie?",
        ]
        for msg in followups:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg, history=history)
                self.assertTrue(res.is_explicit, f"Followup '{msg}' should resolve to explicit")
                self.assertTrue(res.is_followup)
                self.assertIn("red saree", res.scene.lower())

    def test_standalone_followup_without_history_is_not_explicit(self):
        standalone = [
            "where is the photo?",
            "show me",
            "send it",
            "let me see",
            "i am waiting",
        ]
        for msg in standalone:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg, history=[])
                self.assertFalse(res.is_explicit, f"Standalone '{msg}' should not be explicit without photo in history")

        # History with ordinary chat only
        ordinary_history = [
            {"role": "user", "content": "How was your day?"},
            {"role": "assistant", "content": "It was wonderful, how was yours?"},
        ]
        for msg in standalone:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg, history=ordinary_history)
                self.assertFalse(res.is_explicit, f"'{msg}' with ordinary history should not be explicit")

    def test_portrait_versus_selfie_intent_routing_regression_r4(self):
        """Regression tests for R1 and R4: Respect Intent Classification and Preserve Portrait versus Selfie."""
        # Assert classify_user_intent("portrait of you") yields is_selfie == False
        portrait_res = classify_user_intent("portrait of you")
        self.assertTrue(portrait_res.is_explicit, "'portrait of you' must be flagged as explicit")
        self.assertFalse(portrait_res.is_selfie, "'portrait of you' must route to is_selfie == False")
        self.assertEqual(portrait_res.intent, ImageIntent.PORTRAIT)

        # Assert classify_user_intent("selfie of you") yields is_selfie == True
        selfie_res = classify_user_intent("selfie of you")
        self.assertTrue(selfie_res.is_explicit, "'selfie of you' must be flagged as explicit")
        self.assertTrue(selfie_res.is_selfie, "'selfie of you' must route to is_selfie == True")
        self.assertEqual(selfie_res.intent, ImageIntent.EXPLICIT_SELFIE)

        # Portrait with scene
        comp_portrait = classify_user_intent("portrait of you in a red saree in a garden at night")
        self.assertTrue(comp_portrait.is_explicit)
        self.assertFalse(comp_portrait.is_selfie)
        self.assertIn("red saree", comp_portrait.scene.lower())

        # Selfie with scene
        comp_selfie = classify_user_intent("selfie of you in a red saree in a garden at night")
        self.assertTrue(comp_selfie.is_explicit)
        self.assertTrue(comp_selfie.is_selfie)
        self.assertIn("red saree", comp_selfie.scene.lower())

        # Follow-up with portrait in history
        portrait_history = [
            {"role": "user", "content": "portrait of you in a red saree"},
            {"role": "assistant", "content": "Coming right up! Here is your portrait. ✨"},
        ]
        followup_portrait = classify_user_intent("where is the portrait?", history=portrait_history)
        self.assertTrue(followup_portrait.is_explicit)
        self.assertTrue(followup_portrait.is_followup)
        self.assertFalse(followup_portrait.is_selfie)


if __name__ == "__main__":
    unittest.main()
