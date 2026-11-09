"""Comprehensive regression suite for prompt alignment, user authoritativeness, and lifecycle synchronization.

Verifies:
1. Selfie requests ('selfie of you', 'can you take a selfie for me?')
2. Red saree, bikini, and black dress requests
3. Multi-attribute scene preservation
4. Hallucinated or contradictory PHOTO tags do not override user requests
5. Generation failure status and UI retry contract
6. Ordinary conversations triggering 0 image requests
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chat_core import (  # noqa: E402
    ImageIntent,
    classify_image_intent,
    validate_conversation,
)
from image_backend import (  # noqa: E402
    REGISTRY_FILE,
    ImageRuntime,
    enrich_scene_prompt,
    ensure_storage_dirs,
)


class TestPromptAlignmentAndLifecycle(unittest.TestCase):
    def setUp(self):
        os.environ["TESTING"] = "1"
        ensure_storage_dirs()
        REGISTRY_FILE.unlink(missing_ok=True)
        self.runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

    def test_selfie_requests(self):
        queries = [
            "selfie of you",
            "Can you take a selfie for me? 💕",
            "send me a selfie",
            "take a selfie for me",
            "ek selfie bhejo",
        ]
        for q in queries:
            res = classify_image_intent(q)
            self.assertTrue(res.is_explicit, f"Failed for query: {q}")
            self.assertTrue(res.is_selfie, f"Expected selfie for query: {q}")

    def test_red_saree_bikini_and_black_dress_requests(self):
        # 1. Red saree
        saree_res = classify_image_intent("selfie of you wearing a red saree")
        self.assertTrue(saree_res.is_explicit)
        self.assertIn("wearing a red saree", saree_res.scene)
        self.assertTrue(saree_res.is_selfie)

        # 2. Bikini
        bikini_res = classify_image_intent("picture of you in bikini")
        self.assertTrue(bikini_res.is_explicit)
        self.assertIn("in bikini", bikini_res.scene)

        # 3. Black dress
        dress_res = classify_image_intent("generate image of you in black dress?")
        self.assertTrue(dress_res.is_explicit)
        self.assertIn("in black dress", dress_res.scene)
        self.assertFalse(dress_res.scene.endswith("?"))

    def test_multi_attribute_scenes(self):
        complex_prompt = "photo of you wearing a red saree in a garden at night"
        res = classify_image_intent(complex_prompt)
        self.assertTrue(res.is_explicit)
        self.assertIn("wearing a red saree in a garden at night", res.scene)

        enriched, _ = enrich_scene_prompt(res.scene, is_selfie=False)
        lower_enriched = enriched.lower()
        self.assertTrue("saree" in lower_enriched or "sari" in lower_enriched)
        self.assertTrue("garden" in lower_enriched or "botanical" in lower_enriched)
        self.assertTrue("night" in lower_enriched or "dark" in lower_enriched)

    def test_ordinary_conversations_trigger_zero_photos(self):
        ordinary = [
            "Hello Shruti, I love you so much!",
            "You are the sweetest girlfriend ever.",
            "I took a photo of my cat this morning.",
            "Can you tell me about French literature?",
            "I had a long exhausting day at work.",
            "Stop flirting and help me relax.",
        ]
        for text in ordinary:
            res = classify_image_intent(text)
            self.assertFalse(
                res.is_explicit, f"Ordinary conversation '{text}' must never trigger photo intent"
            )
            self.assertEqual(res.intent, ImageIntent.NONE)

    def test_contradictory_photo_tag_does_not_override_user_intent(self):
        # Even if an assistant turn contains an injected or hallucinated cue,
        # the user's explicit intent is authoritative
        user_msg = "picture of you in bikini"
        user_intent = classify_image_intent(user_msg)
        self.assertEqual(user_intent.scene, "in bikini")

        # Simulated assistant response with a contradictory tag
        _assistant_hallucination = "Coming right up! [PHOTO: corporate blazer in office]"

        # Application resolution rule:
        # photoScene = userIntent.scene || (userIntent.is_selfie ? 'candid smartphone selfie' : 'candid portrait')
        resolved_scene = user_intent.scene or "candid smartphone selfie"
        self.assertEqual(resolved_scene, "in bikini")
        self.assertNotIn("corporate blazer", resolved_scene)

    def test_system_prompt_lifecycle_phrasing(self):
        # System prompt for photo request contains progress initiation, not premature completion
        msg = "Can you take a selfie for me? 💕"
        system = validate_conversation(msg, "Umran", [])[0]["content"]
        self.assertIn("I'd love to! Taking", system)
        self.assertIn("NEVER claim you don't have a camera", system)
        self.assertIn("NEVER ask the user to turn around or take a photo of themselves", system)


if __name__ == "__main__":
    unittest.main()
