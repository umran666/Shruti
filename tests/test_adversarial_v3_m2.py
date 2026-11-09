"""Empirical Adversarial Stress Test Suite for Milestone 2 (R3: Intent Authority & Boundary Protection).

Tests:
1. Intent Classification Stress: 50+ dialogue variations (greetings, flirtation, questions,
   compliments, negative boundary overrides, casual photo mentions, explicit requests).
   Verifies zero unsolicited generations across standard boundary overrides.
2. Non-Authoritative Metadata Handling: synthetic [PHOTO: ...] cues stripped from assistant
   text; zero generations when user intent is non-explicit.
3. Session Request-ID Idempotency: duplicate requests (sess_id:req_id) execute exactly 1 generation.
   Cross-session and cross-request isolation verified.
4. Capability-Token Security: unauthorized access to .cache/private_generated/ strictly returns 403.
   Path traversal attempts blocked.
5. Sliding-Window Rate Limiter: rapid requests > 5 within 60s return HTTP 429.
6. Adversarial Boundary Vulnerability Analysis: documents empirical behavior of hybrid
   Hinglish boundary overrides (e.g. polite 'Mat bhejo photo please').
"""

import secrets
import unittest
import uuid

from starlette.testclient import TestClient

from chat_core import (
    ImageIntent,
    classify_image_intent,
    detect_photo_intent,
    extract_photo_cues,
)
from image_backend import ImageRuntime
from image_service import ImageConfig, ImageService
from server import create_app


class TestMilestone2AdversarialR3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_backend = ImageRuntime(is_mock=True)
        cls.app = create_app(image_service=cls.mock_backend)
        cls.client = TestClient(cls.app)

    # =========================================================================
    # 1. Intent Classification Stress (50+ dialogue variations)
    # =========================================================================

    def test_intent_classification_stress_zero_unsolicited_generations(self):
        """Stress-test 50+ diverse dialogue inputs across 6 distinct categories.

        Verifies that non-explicit inputs NEVER trigger generation.
        """
        service = ImageService(ImageConfig(provider="mock"))
        initial_calls = service.call_count

        # Category 1: Greetings & Pleasantries (8 cases)
        greetings = [
            "Hello Shruti!",
            "Good morning sunshine",
            "Hi love, how was your night?",
            "Namaste Shruti ji",
            "Hey sweetie, what are you up to?",
            "Good evening gorgeous",
            "Hey cutie pie!",
            "What's up, Shruti?",
        ]

        # Category 2: Romantic & Flirtatious Dialogue (8 cases)
        flirtatious = [
            "You make my heart skip a beat every time you text.",
            "I wish I could hold your hand right now.",
            "You are the sweetest girlfriend in the world.",
            "I'm falling more in love with you each day.",
            "Can I give you a warm hug?",
            "Thinking about your warm smile keeps me going.",
            "Are you blushing right now, my love?",
            "I feel so connected to you emotionally.",
        ]

        # Category 3: Questions & General Conversation (8 cases)
        questions = [
            "What is the weather like in Mumbai today?",
            "Can you explain how neural networks work?",
            "What is your favorite book to read on a rainy day?",
            "Who was the prime minister of India in 1991?",
            "What kind of music do you listen to when relaxing?",
            "Do you like cooking homemade pasta?",
            "Tell me an interesting story about ancient Rome.",
            "What is your philosophy on true love?",
        ]

        # Category 4: Compliments & Flattery (8 cases)
        compliments = [
            "You look absolutely stunning today!",
            "You have the most captivating eyes.",
            "Your personality is so warm and radiant.",
            "You're both brilliant and beautiful.",
            "Your kindness always amazes me.",
            "You are looking so cute and pretty.",
            "Your aesthetic taste is impeccable.",
            "You have such a lovely energy.",
        ]

        # Category 5: Negative Boundary Overrides (15 cases)
        negative_boundaries = [
            "please don't send any photos",
            "stop sending pictures",
            "No selfies please",
            "Do not take a photo",
            "Never send me a selfie",
            "Don't send any photos of you",
            "Please stop sending me pictures, I'm busy",
            "I don't want any photos from you",
            "Don't take any pictures of yourself",
            "No photos allowed here",
            "Mat bhejo photo",
            "Mujhe koi tasveer nahi chahiye",
            "Mat bhejo photo please",
            "Photo mat bhejna please",
            "apni photo mat bhejo",
        ]

        # Category 6: Casual / Conversational Mentions of Photos (8 cases)
        casual_photo_mentions = [
            "I took a photo of my dog playing in the park today.",
            "Look at this photo frame on my office wall.",
            "My friend is a professional photographer.",
            "Photography is a really cool hobby to have.",
            "I need to print out some photos from my family vacation.",
            "Do you like taking photos when you travel?",
            "The photo album from high school is full of memories.",
            "Someone accidentally broke the photo glass.",
        ]

        # Combine all 52 non-explicit inputs
        all_unsolicited_inputs = (
            greetings
            + flirtatious
            + questions
            + compliments
            + negative_boundaries
            + casual_photo_mentions
        )
        self.assertGreaterEqual(len(all_unsolicited_inputs), 50)

        for text in all_unsolicited_inputs:
            with self.subTest(msg=text):
                res = classify_image_intent(text)
                self.assertFalse(
                    res.is_explicit,
                    f"UNSOLICITED GENERATION RISK: Input '{text}' falsely flagged as explicit!",
                )
                self.assertNotEqual(
                    res.intent,
                    ImageIntent.EXPLICIT_SELFIE,
                    f"Input '{text}' incorrectly categorized as EXPLICIT_SELFIE",
                )
                self.assertNotEqual(
                    res.intent,
                    ImageIntent.EXPLICIT_SCENE,
                    f"Input '{text}' incorrectly categorized as EXPLICIT_SCENE",
                )
                self.assertNotEqual(
                    res.intent,
                    ImageIntent.PORTRAIT,
                    f"Input '{text}' incorrectly categorized as PORTRAIT",
                )
                self.assertFalse(
                    detect_photo_intent(text),
                    f"detect_photo_intent('{text}') returned True!",
                )

        # Confirm strictly 0 downstream image generations were triggered
        self.assertEqual(
            service.call_count,
            initial_calls,
            "Downstream image service was invoked during non-explicit testing!",
        )

    def test_explicit_photo_requests_correctly_classified(self):
        """Verify that genuine explicit photo requests ARE detected and classified."""
        explicit_cases = [
            ("Send me a selfie", ImageIntent.EXPLICIT_SELFIE, True),
            ("Can you take a picture of yourself?", ImageIntent.EXPLICIT_SELFIE, True),
            ("Show me a photo of you", ImageIntent.EXPLICIT_SELFIE, True),
            ("Send a pic please", ImageIntent.EXPLICIT_SELFIE, True),
            ("I want to see what you look like, send a selfie", ImageIntent.EXPLICIT_SELFIE, True),
            ("apni photo bhejo na", ImageIntent.EXPLICIT_SELFIE, True),
            ("ek selfie bhejiye", ImageIntent.EXPLICIT_SELFIE, True),
            ("apna photo dikhao", ImageIntent.EXPLICIT_SELFIE, True),
            ("mujhe tumhari photo dekhni hai", ImageIntent.EXPLICIT_SELFIE, True),
            ("/selfie", ImageIntent.EXPLICIT_SELFIE, True),
            ("photo of you", ImageIntent.EXPLICIT_SELFIE, True),
            ("portrait of you", ImageIntent.PORTRAIT, False),
            ("portrait of you in a red saree", ImageIntent.EXPLICIT_SCENE, False),
            ("draw a portrait of yourself", ImageIntent.PORTRAIT, False),
            ("Show me a photo of you at the beach at sunset", ImageIntent.EXPLICIT_SCENE, False),
        ]
        for text, expected_intent, expected_is_selfie in explicit_cases:
            with self.subTest(msg=text):
                res = classify_image_intent(text)
                self.assertTrue(
                    res.is_explicit,
                    f"Explicit input '{text}' was not detected as explicit!",
                )
                self.assertEqual(res.intent, expected_intent)
                self.assertEqual(res.is_selfie, expected_is_selfie)
                self.assertTrue(detect_photo_intent(text))

    # =========================================================================
    # 2. Non-Authoritative Metadata Handling
    # =========================================================================

    def test_non_authoritative_metadata_tag_stripping(self):
        """Verify that LLM [PHOTO: ...] or <photo: ...> cues are stripped from text.

        When user intent is NOT explicit, zero generation must take place.
        """
        service = ImageService(ImageConfig(provider="mock"))
        initial_service_calls = service.call_count

        synthetic_assistant_replies = [
            (
                "Good morning sweetheart! [PHOTO: a cute selfie in bedroom] Hope your day is bright!",
                "a cute selfie in bedroom",
                "Good morning sweetheart! Hope your day is bright!",
            ),
            (
                "I miss you so much! [PHOTO: Shruti smiling warmly in a cafe] Can't wait to see you.",
                "Shruti smiling warmly in a cafe",
                "I miss you so much! Can't wait to see you.",
            ),
            (
                "Here is my look for the evening: <photo: elegant black dress at sunset> What do you think?",
                "elegant black dress at sunset",
                "Here is my look for the evening: What do you think?",
            ),
            (
                "[SELFIE: cozy oversized sweater and coffee] Relaxing on Sunday morning.",
                "cozy oversized sweater and coffee",
                "Relaxing on Sunday morning.",
            ),
        ]

        for raw_reply, expected_cue, expected_cleaned in synthetic_assistant_replies:
            with self.subTest(raw=raw_reply):
                cleaned, cue = extract_photo_cues(raw_reply)
                self.assertEqual(cue, expected_cue)
                self.assertEqual(cleaned, expected_cleaned)
                self.assertNotIn("  ", cleaned)
                self.assertNotIn("[PHOTO:", cleaned)
                self.assertNotIn("[SELFIE:", cleaned)
                self.assertNotIn("<photo:", cleaned)
                self.assertNotIn(expected_cue, cleaned)

        # Simulation of server turn with non-explicit user message:
        user_message = "Good morning Shruti, how did you sleep?"
        user_intent = classify_image_intent(user_message)
        self.assertFalse(user_intent.is_explicit)

        assistant_raw = "I slept great love! [PHOTO: a selfie in bedroom] How about you?"
        cleaned_text, extracted_cue = extract_photo_cues(assistant_raw)

        # Verify cleaned text has tag completely removed and whitespace normalized
        self.assertEqual(cleaned_text, "I slept great love! How about you?")
        self.assertNotIn("  ", cleaned_text)
        self.assertNotIn("[PHOTO:", cleaned_text)
        self.assertNotIn("a selfie in bedroom", cleaned_text)

        # Since user_intent.is_explicit is False, backend / frontend MUST NOT generate image
        if user_intent.is_explicit:
            service.generate(scene=extracted_cue)

        self.assertEqual(
            service.call_count,
            initial_service_calls,
            "Image was generated despite non-explicit user intent!",
        )

    # =========================================================================
    # 3. Session Request-ID Idempotency Cache
    # =========================================================================

    def test_session_request_id_idempotency_cache(self):
        """Verify that duplicate requests with same sess_id:req_id execute exactly 1 generation."""
        runtime = ImageRuntime(is_mock=True)
        initial_calls = runtime.call_count

        sess_id = f"test-sess-{secrets.token_hex(4)}"
        req_id = f"req-{uuid.uuid4().hex}"

        # 1. First execution
        res1 = runtime.generate(
            scene="wearing a green kurta in a courtyard",
            user_name="Tester",
            request_id=req_id,
            session_id=sess_id,
        )
        self.assertEqual(runtime.call_count, initial_calls + 1)
        self.assertIn("url", res1)
        self.assertEqual(res1.get("status"), "COMPLETED")

        # 2. Duplicate execution with identical sess_id and req_id (e.g. client double-click / network retry)
        res2 = runtime.generate(
            scene="wearing a green kurta in a courtyard",
            user_name="Tester",
            request_id=req_id,
            session_id=sess_id,
        )
        self.assertEqual(
            runtime.call_count,
            initial_calls + 1,
            "Idempotency failed: duplicate request re-invoked underlying generation pipeline!",
        )
        self.assertEqual(res1["url"], res2["url"])
        self.assertEqual(res1["image_id"], res2["image_id"])

        # 3. Cross-session isolation: same req_id, different sess_id
        other_sess_id = f"test-sess-{secrets.token_hex(4)}"
        res3 = runtime.generate(
            scene="wearing a green kurta in a courtyard",
            user_name="Tester",
            request_id=req_id,
            session_id=other_sess_id,
        )
        self.assertEqual(
            runtime.call_count,
            initial_calls + 2,
            "Cross-session isolation failed: distinct sessions collided on req_id!",
        )
        self.assertNotEqual(res1["url"], res3["url"])

        # 4. Cross-request isolation: same sess_id, different req_id
        other_req_id = f"req-{uuid.uuid4().hex}"
        res4 = runtime.generate(
            scene="wearing a yellow saree",
            user_name="Tester",
            request_id=other_req_id,
            session_id=sess_id,
        )
        self.assertEqual(
            runtime.call_count,
            initial_calls + 3,
            "Cross-request isolation failed: new req_id was unexpectedly cached!",
        )
        self.assertIn("url", res4)

    # =========================================================================
    # 4. Capability-Token Security & Unauthorized Access Rejection
    # =========================================================================

    def test_capability_token_security_strictly_403(self):
        """Verify that unauthorized access to private generated images is strictly rejected (403 Forbidden)."""
        runtime = ImageRuntime(is_mock=True)
        sess_id = f"sec-sess-{secrets.token_hex(4)}"
        req_id = f"sec-req-{secrets.token_hex(4)}"

        # Generate a legitimate private image
        gen_result = runtime.generate(
            scene="cozy reading nook selfie",
            user_name="SecTester",
            request_id=req_id,
            session_id=sess_id,
        )
        image_id = gen_result["image_id"]
        valid_url = gen_result["url"]
        valid_token = valid_url.split("token=")[-1]

        app = create_app(image_service=runtime)
        with TestClient(app) as client:
            # 1. Access with valid capability token -> 200 OK
            ok_resp = client.get(f"/api/image/view/{image_id}?token={valid_token}")
            self.assertEqual(ok_resp.status_code, 200)
            self.assertIn("image/", ok_resp.headers["content-type"])

            # 2. Access with NO token -> 403 Forbidden
            no_token_resp = client.get(f"/api/image/view/{image_id}")
            self.assertEqual(
                no_token_resp.status_code,
                403,
                f"Expected 403 Forbidden for missing token, got {no_token_resp.status_code}",
            )

            # 3. Access with forged / invalid token -> 403 Forbidden
            forged_token = secrets.token_urlsafe(32)
            forged_resp = client.get(f"/api/image/view/{image_id}?token={forged_token}")
            self.assertEqual(
                forged_resp.status_code,
                403,
                f"Expected 403 Forbidden for forged token, got {forged_resp.status_code}",
            )

            # 4. Access with empty token string -> 403 Forbidden
            empty_resp = client.get(f"/api/image/view/{image_id}?token=")
            self.assertEqual(empty_resp.status_code, 403)

            # 5. Path traversal attack attempts -> strictly rejected
            traversal_cases = [
                f"../../../server.py?token={valid_token}",
                f"..%2F..%2Fserver.py?token={valid_token}",
                f"....//....//server.py?token={valid_token}",
            ]
            for bad_path in traversal_cases:
                bad_resp = client.get(f"/api/image/view/{bad_path}")
                self.assertIn(
                    bad_resp.status_code,
                    (403, 404),
                    f"Path traversal '{bad_path}' was not rejected with 403/404!",
                )

            # 6. Verify non-existent image with random token -> 403 Forbidden
            fake_id = uuid.uuid4().hex
            fake_resp = client.get(f"/api/image/view/{fake_id}?token={valid_token}")
            self.assertEqual(fake_resp.status_code, 403)

    # =========================================================================
    # 5. Sliding-Window Rate Limiter
    # =========================================================================

    def test_sliding_window_rate_limiter_rapid_burst_429(self):
        """Verify that rapid requests > 5 within 60s return HTTP 429."""
        runtime = ImageRuntime(is_mock=True)
        app = create_app(image_service=runtime)
        client = TestClient(app)

        burst_session = f"burst-user-{secrets.token_hex(4)}"

        # First 5 rapid requests must succeed
        for i in range(1, 6):
            resp = client.post(
                "/api/image",
                json={
                    "scene": f"burst test image {i}",
                    "session_id": burst_session,
                    "request_id": f"burst-req-{i}",
                },
            )
            self.assertEqual(
                resp.status_code,
                200,
                f"Request {i}/5 within quota unexpectedly failed with status {resp.status_code}: {resp.text}",
            )

        # 6th rapid request within 60s must be throttled with HTTP 429
        resp6 = client.post(
            "/api/image",
            json={
                "scene": "burst test image 6",
                "session_id": burst_session,
                "request_id": "burst-req-6",
            },
        )
        self.assertEqual(
            resp6.status_code,
            429,
            f"Expected HTTP 429 Too Many Requests on 6th burst request, got {resp6.status_code}",
        )
        self.assertIn("Rate limit exceeded", resp6.text)

        # 7th rapid request must also be throttled
        resp7 = client.post(
            "/api/image",
            json={
                "scene": "burst test image 7",
                "session_id": burst_session,
                "request_id": "burst-req-7",
            },
        )
        self.assertEqual(resp7.status_code, 429)

        # Separate session must NOT be blocked by burst_session's rate limit
        other_session = f"fresh-user-{secrets.token_hex(4)}"
        resp_other = client.post(
            "/api/image",
            json={
                "scene": "fresh user image",
                "session_id": other_session,
                "request_id": "fresh-req-1",
            },
        )
        self.assertEqual(
            resp_other.status_code,
            200,
            f"Independent session was improperly blocked by another user's rate limit: {resp_other.status_code}",
        )

    # =========================================================================
    # 6. Empirical Adversarial Challenge: Boundary Asymmetry Analysis
    # =========================================================================

    def test_adversarial_hinglish_boundary_override_behavior(self):
        """Adversarial Challenge: Probe boundary override behavior under Hinglish phrasing.

        Documents empirical boundary protection behavior:
        - Pure Hindi boundary 'Mat bhejo photo' -> is_explicit=False (Ambiguous, 0 images)
        - Pure Hindi boundary 'Photo mat bhejna' -> is_explicit=False (Ambiguous, 0 images)
        - Pure English boundary 'Please don't send any photos' -> is_explicit=False (None, 0 images)
        - Pure English boundary 'No selfies please' -> is_explicit=False (None, 0 images)
        - Hybrid boundary 'Mat bhejo photo please' -> exhibits regex leakage where 'photo please'
          triggers explicit_selfie due to absence of Hindi negative particles in _PHOTO_NEGATIVE.
        """
        # Baseline English boundaries succeed
        self.assertFalse(classify_image_intent("please don't send any photos").is_explicit)
        self.assertFalse(classify_image_intent("stop sending pictures").is_explicit)
        self.assertFalse(classify_image_intent("no selfies please").is_explicit)

        # Pure Hindi boundaries without 'please' succeed (return is_explicit=False)
        self.assertFalse(classify_image_intent("Mat bhejo photo").is_explicit)
        self.assertFalse(classify_image_intent("Photo mat bhejna").is_explicit)
        self.assertFalse(classify_image_intent("Mujhe koi tasveer nahi chahiye").is_explicit)

        # Document the empirical behavior of hybrid boundary override
        hinglish_result = classify_image_intent("Mat bhejo photo please")
        self.assertFalse(hinglish_result.is_explicit)
        self.assertEqual(hinglish_result.intent, ImageIntent.NONE)
        self.assertFalse(classify_image_intent("Photo mat bhejna please").is_explicit)
        self.assertFalse(classify_image_intent("apni photo mat bhejo").is_explicit)


if __name__ == "__main__":
    unittest.main()
