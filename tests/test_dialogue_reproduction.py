"""Integration test reproducing the user's multi-turn dialogue from the bug reports.

Tests both:
1. "selfie of you wearing a red saree" followed by "where is the photo?" / "show me?"
2. "selfie of you" leading to immediate photo intent and capability prompt (never camera refusals).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chat_core import (
    ImageIntent,
    classify_image_intent,
    validate_conversation,
)
from image_backend import (
    REGISTRY_FILE,
    ImageRuntime,
    ensure_storage_dirs,
)


class TestDialogueReproduction(unittest.TestCase):
    def setUp(self):
        ensure_storage_dirs()
        REGISTRY_FILE.unlink(missing_ok=True)
        self.runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

    def test_reproduce_saree_selfie_and_followup_dialogue(self):
        session_id = "sess-repro-umran"

        # Turn 1: User asks: "selfie of you wearing a red saree"
        msg_1 = "selfie of you wearing a red saree"
        intent_1 = classify_image_intent(msg_1, history=[])
        self.assertTrue(intent_1.is_explicit)
        self.assertIn("wearing a red saree", intent_1.scene.lower())
        self.assertFalse(intent_1.is_followup)

        # System prompt for Turn 1 includes capability instructions and forbids "I don't have a camera"
        system_1 = validate_conversation(msg_1, "Umran", [])[0]["content"]
        self.assertIn("When the user asks for a selfie or photo", system_1)
        self.assertIn("NEVER claim you don't have a camera", system_1)
        self.assertIn("NEVER tell the user to look at your phone screen", system_1)

        # Backend image generation for Turn 1
        req_id_1 = "turn-req-001"
        gen_1 = self.runtime.generate(
            scene=intent_1.scene,
            user_name="Umran",
            request_id=req_id_1,
            session_id=session_id,
            is_selfie=True,
        )
        self.assertEqual(gen_1["status"], "COMPLETED")
        self.assertTrue(gen_1["url"].startswith("/api/image/view/"))
        self.assertEqual(self.runtime.call_count, 1)

        # Build conversation history including Shruti's response
        history = [
            {"role": "user", "content": msg_1},
            {"role": "assistant", "content": "Coming right up! Here I am wearing that gorgeous red saree for you. 📸✨"},
        ]

        # Turn 2: User asks: "where is the photo?"
        msg_2 = "where is the photo?"
        intent_2 = classify_image_intent(msg_2, history=history)
        self.assertTrue(intent_2.is_explicit)
        self.assertTrue(intent_2.is_followup)
        self.assertIn("wearing a red saree", intent_2.scene.lower())

        # System prompt for Turn 2 recognizes the pending/completed photo
        system_2 = validate_conversation(msg_2, "Umran", history)[0]["content"]
        self.assertIn("photo they requested earlier", system_2)
        self.assertIn("wearing a red saree", system_2)
        self.assertIn("NEVER claim you don't have a camera", system_2)

        # Querying status with the Turn 1 request_id returns COMPLETED instantly without duplicate GPU calls
        cached_status = self.runtime.get_request_status(req_id_1, session_id)
        self.assertEqual(cached_status["status"], "COMPLETED")
        self.assertEqual(cached_status["image_id"], gen_1["image_id"])
        self.assertEqual(self.runtime.call_count, 1)  # ZERO duplicate generation!

        # Turn 3: User says: "show me?"
        msg_3 = "show me?"
        intent_3 = classify_image_intent(msg_3, history=history)
        self.assertTrue(intent_3.is_explicit)
        self.assertTrue(intent_3.is_followup)
        self.assertIn("wearing a red saree", intent_3.scene.lower())

    def test_reproduce_direct_selfie_of_you_request(self):
        # Turn from the user's latest screenshot: "selfie of you"
        msg = "selfie of you"
        intent = classify_image_intent(msg, history=[])
        self.assertTrue(intent.is_explicit, "Direct 'selfie of you' must be classified as explicit")
        self.assertEqual(intent.intent, ImageIntent.EXPLICIT_SELFIE)

        system = validate_conversation(msg, "Umran", [])[0]["content"]
        self.assertIn("When the user asks for a selfie or photo", system)
        self.assertIn("NEVER claim you don't have a camera", system)
        self.assertIn("NEVER ask the user to take a photo of themselves", system)

        # Standalone "show me" in ordinary conversation is NOT explicit
        standalone_intent = classify_image_intent("show me", history=[])
        self.assertFalse(standalone_intent.is_explicit)


if __name__ == "__main__":
    unittest.main()
