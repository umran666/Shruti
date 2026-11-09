"""Empirical Challenger Test Suite for Milestone 4 Gate.

Rigorous challenge suite testing:
1. Concurrency serialization via gpu_gate & private storage integrity under parallel load.
2. Capability token enforcement: 403 on missing, empty, forged, or mismatched tokens; 405 on direct GET /api/image.
3. Token burning vs. replay empirical investigation: confirms tokens are reusable bearer tokens within 2h TTL, not single-use burned.
4. Streaming chat cancellation: verifies ASGI disconnect / client cancellation cleanly settles generator and releases gpu_gate.
5. Intent classification edge cases: verifies ambiguous prompts, portrait vs selfie routing, multi-turn followups, and conversational overrides.
"""

import asyncio
import concurrent.futures
import threading
import time
import unittest
import uuid

from fastapi.testclient import TestClient

from chat_core import ImageIntent, classify_image_intent
from image_backend import (
    PRIVATE_GENERATED_DIR,
    ImageRuntime,
    enrich_scene_prompt,
)
from server import create_app


class TestMilestone4EmpiricalChallenges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PRIVATE_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
            if loop and not loop.is_closed():
                loop.close()
        except Exception:
            pass
        asyncio.set_event_loop(None)

    # -------------------------------------------------------------------------
    # Challenge 1: Concurrency serialization via gpu_gate & storage integrity
    # -------------------------------------------------------------------------
    def test_gpu_gate_serializes_parallel_image_requests(self):
        """Verify multiple parallel requests to /api/image do not execute concurrently."""
        active_workers = 0
        max_concurrent_workers = 0
        worker_lock = threading.Lock()
        execution_log = []

        class ConcurrentMockImageService:
            status = {}

            def generate(self, **kwargs):
                nonlocal active_workers, max_concurrent_workers
                with worker_lock:
                    active_workers += 1
                    if active_workers > max_concurrent_workers:
                        max_concurrent_workers = active_workers
                    req_id = kwargs.get("request_id", "")
                    execution_log.append(f"start:{req_id}")

                # Simulate non-trivial GPU inference latency
                time.sleep(0.04)

                with worker_lock:
                    execution_log.append(f"end:{req_id}")
                    active_workers -= 1

                return {
                    "image_id": f"img_{req_id}",
                    "url": f"/api/image/view/img_{req_id}?token=tok_{req_id}",
                    "status": "COMPLETED",
                }

        app = create_app(image_service=ConcurrentMockImageService())

        with TestClient(app) as client:
            test_run_id = uuid.uuid4().hex[:8]

            def send_req(idx):
                return client.post(
                    "/api/image",
                    json={
                        "scene": f"garden photo {idx}",
                        "session_id": f"sess_parallel_{test_run_id}_{idx}",
                        "request_id": f"req_{test_run_id}_{idx}",
                    },
                )

            # Fire 8 requests simultaneously from 8 threads
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(send_req, i) for i in range(8)]
                results = [f.result() for f in futures]

            # Verify every request succeeded
            for idx, resp in enumerate(results):
                self.assertEqual(
                    resp.status_code,
                    200,
                    f"Request {idx} failed with {resp.status_code}: {resp.text}",
                )
                data = resp.json()
                self.assertEqual(data["status"], "COMPLETED")

            # CRITICAL ASSERTION: max concurrent workers inside generate() must never exceed 1
            self.assertEqual(
                max_concurrent_workers,
                1,
                f"Concurrency serialization failed! Observed {max_concurrent_workers} concurrent workers in gpu_gate.",
            )

            # Verify starts and ends are strictly interleaved (start_i, end_i, start_j, end_j)
            for i in range(0, len(execution_log), 2):
                start_evt = execution_log[i]
                end_evt = execution_log[i + 1]
                self.assertTrue(start_evt.startswith("start:"))
                self.assertTrue(end_evt.startswith("end:"))
                req_s = start_evt.split(":")[1]
                req_e = end_evt.split(":")[1]
                self.assertEqual(req_s, req_e, f"Overlapping execution detected: {start_evt} vs {end_evt}")

    def test_interleaved_chat_and_image_concurrency_serialization(self):
        """Verify chat stream holds gpu_gate and blocks concurrent image requests until release."""
        execution_order = []
        chat_entered = threading.Event()
        chat_release = threading.Event()

        def slow_text_runner(message, user_name, history):
            execution_order.append("chat_start")
            chat_entered.set()
            # Simulate holding GPU during streaming
            chat_release.wait(timeout=2.0)
            execution_order.append("chat_end")
            yield "token1"
            yield "token2"

        class MockImageService:
            status = {}

            def generate(self, **kwargs):
                execution_order.append("image_start")
                time.sleep(0.01)
                execution_order.append("image_end")
                return {"url": "/mock.webp"}

        app = create_app(runner=slow_text_runner, image_service=MockImageService())
        chat_fn, _ = app._deferred_apis[0]

        async def run_scenario():
            stream = chat_fn("hi", "Alex", [])
            stream_task = asyncio.create_task(anext(stream))

            while not chat_entered.is_set():
                await asyncio.sleep(0.005)

            with TestClient(app) as client:
                img_future = asyncio.to_thread(
                    client.post,
                    "/api/image",
                    json={"scene": "photo", "session_id": f"sess_interleave_{uuid.uuid4().hex[:8]}"},
                )

                # Give time for image request to arrive and block on gpu_gate
                await asyncio.sleep(0.05)
                self.assertNotIn(
                    "image_start",
                    execution_order,
                    "Image generation started while chat was still holding gpu_gate!",
                )

                # Now release chat and finish stream
                chat_release.set()
                await stream_task
                await stream.aclose()

                # Image generation should now complete
                resp = await img_future
                self.assertEqual(resp.status_code, 200)
                self.assertIn("image_start", execution_order)
                self.assertEqual(
                    execution_order,
                    ["chat_start", "chat_end", "image_start", "image_end"],
                )

        asyncio.run(run_scenario())

    def test_parallel_image_generation_preserves_private_storage_integrity(self):
        """Verify parallel image generation with real ImageRuntime(is_mock=True) leaves uncorrupted files."""
        runtime = ImageRuntime(is_mock=True)
        app = create_app(image_service=runtime)
        run_tag = uuid.uuid4().hex[:8]

        with TestClient(app) as client:
            def req(idx):
                return client.post(
                    "/api/image",
                    json={
                        "scene": f"traditional saree scene {idx}",
                        "session_id": f"sess_storage_{run_tag}_{idx}",
                        "request_id": f"req_storage_{run_tag}_{idx}",
                    },
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                futures = [executor.submit(req, i) for i in range(5)]
                responses = [f.result() for f in futures]

            image_ids = []
            for resp in responses:
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                img_id = data["image_id"]
                image_ids.append(img_id)

                # Verify each file actually exists on disk in private storage
                file_path = PRIVATE_GENERATED_DIR / f"{img_id}.webp"
                self.assertTrue(
                    file_path.is_file(),
                    f"Generated image file {file_path} does not exist in private storage",
                )
                self.assertGreater(
                    file_path.stat().st_size,
                    0,
                    f"Generated image file {file_path} is empty (0 bytes)",
                )

            # Ensure all generated image IDs are distinct
            self.assertEqual(len(set(image_ids)), 5)

    # -------------------------------------------------------------------------
    # Challenge 2: Capability Token Enforcement
    # -------------------------------------------------------------------------
    def test_capability_token_enforcement_and_rejection(self):
        """Verify missing, empty, or forged capability tokens are rejected with HTTP 403."""
        runtime = ImageRuntime(is_mock=True)
        app = create_app(image_service=runtime)
        run_tag = uuid.uuid4().hex[:8]

        with TestClient(app) as client:
            # 1. Generate an authorized image with unique request ID
            resp = client.post(
                "/api/image",
                json={
                    "scene": "garden",
                    "session_id": f"sess_sec_{run_tag}",
                    "request_id": f"req_sec_{run_tag}",
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            image_id = data["image_id"]
            url = data["url"]
            token = url.split("token=")[1]

            # 2. Legitimate access with valid capability token -> 200 OK
            ok_resp = client.get(f"/api/image/view/{image_id}?token={token}")
            self.assertEqual(ok_resp.status_code, 200)
            self.assertIn(ok_resp.headers.get("content-type"), ("image/webp", "image/jpeg"))

            # 3. Direct access without token query param -> 403 Forbidden
            no_token_resp = client.get(f"/api/image/view/{image_id}")
            self.assertEqual(no_token_resp.status_code, 403)
            self.assertIn("valid capability token", no_token_resp.text)

            # 4. Direct access with empty token -> 403 Forbidden
            empty_token_resp = client.get(f"/api/image/view/{image_id}?token=")
            self.assertEqual(empty_token_resp.status_code, 403)

            # 5. Direct access with forged token -> 403 Forbidden
            forged_resp = client.get(f"/api/image/view/{image_id}?token=forged_token_attack_xyz999")
            self.assertEqual(forged_resp.status_code, 403)

            # 6. Direct access with wrong image ID and valid token -> 403 Forbidden
            wrong_id_resp = client.get(f"/api/image/view/non_existent_id?token={token}")
            self.assertEqual(wrong_id_resp.status_code, 403)

            # 7. Access unauthorized filename via /api/image/view/server.py -> 403 Forbidden
            unauthorized_file_resp = client.get(f"/api/image/view/server.py?token={token}")
            self.assertEqual(unauthorized_file_resp.status_code, 403)

            # 8. Path traversal attempt: Starlette normalizes /api/image/view/../../server.py -> /server.py (404)
            traversal_resp = client.get(f"/api/image/view/../../server.py?token={token}")
            self.assertEqual(traversal_resp.status_code, 404)

            # 9. Direct GET access to /api/image endpoint itself -> 405 Method Not Allowed
            get_image_resp = client.get("/api/image")
            self.assertEqual(get_image_resp.status_code, 405)

    # -------------------------------------------------------------------------
    # Challenge 3: Token Burning vs Replay Stress Test
    # -------------------------------------------------------------------------
    def test_token_replay_behavior_and_ttl_expiration(self):
        """Empirically test whether capability tokens can be replayed or are single-use burned."""
        runtime = ImageRuntime(is_mock=True)
        app = create_app(image_service=runtime)
        run_tag = uuid.uuid4().hex[:8]

        with TestClient(app) as client:
            resp = client.post(
                "/api/image",
                json={
                    "scene": "red saree",
                    "session_id": f"sess_replay_{run_tag}",
                    "request_id": f"req_replay_{run_tag}",
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            image_id = data["image_id"]
            token = data["url"].split("token=")[1]

            # First access
            resp1 = client.get(f"/api/image/view/{image_id}?token={token}")
            self.assertEqual(resp1.status_code, 200)

            # Second access (Replay #1)
            resp2 = client.get(f"/api/image/view/{image_id}?token={token}")

            # EMPIRICAL OBSERVATION:
            # Tokens are NOT burned on read; they remain valid for browser re-renders and caching
            self.assertEqual(
                resp2.status_code,
                200,
                "Capability tokens are NOT single-use burned; replay returned non-200 status",
            )

            # Verify 5 subsequent replays all succeed (confirming reusable capability bearer token model)
            for i in range(5):
                replay_resp = client.get(f"/api/image/view/{image_id}?token={token}")
                self.assertEqual(replay_resp.status_code, 200, f"Replay {i+1} failed unexpectedly")

            # Cross-session isolation check:
            # Session B cannot access image A without knowing image A's capability token
            cross_session_resp = client.get(f"/api/image/view/{image_id}?token=session_b_random_token")
            self.assertEqual(cross_session_resp.status_code, 403)

            # Test TTL cleanup / eviction
            # Expire file by calling cleanup_expired_files with max_age_seconds=0
            runtime.cleanup_expired_files(max_age_seconds=0)

            # Once evicted from disk and registry, access must return 404 (expired) or 403 (unauthorized)
            evicted_resp = client.get(f"/api/image/view/{image_id}?token={token}")
            self.assertIn(
                evicted_resp.status_code,
                (403, 404),
                f"Evicted image returned unexpected status {evicted_resp.status_code}",
            )

    # -------------------------------------------------------------------------
    # Challenge 4: Streaming chat cancellation & lock release cleanliness
    # -------------------------------------------------------------------------
    def test_streaming_chat_cancellation_releases_gpu_gate_cleanly(self):
        """Verify client disconnect / stream cancellation settles cleanly without lock leaks or zombies."""
        tokens_yielded = []
        generator_cleaned_up = threading.Event()

        def infinite_streaming_runner(message, user_name, history):
            try:
                for i in range(50):
                    tokens_yielded.append(f"tok_{i}")
                    time.sleep(0.01)
                    yield f"tok_{i}"
            finally:
                generator_cleaned_up.set()

        class FastImageService:
            status = {}

            def generate(self, **kwargs):
                return {"url": "/mock.webp", "status": "COMPLETED"}

        app = create_app(runner=infinite_streaming_runner, image_service=FastImageService())
        chat_fn, _ = app._deferred_apis[0]

        async def scenario():
            # 1. Start streaming chat
            stream = chat_fn("hello", "Alex", [])

            # 2. Read only 2 tokens
            tok1 = await anext(stream)
            tok2 = await anext(stream)
            self.assertEqual(tok1, "tok_0")
            self.assertEqual(tok2, "tok_1")

            # 3. Cancel / close stream abruptly (simulating client disconnect / Stop button)
            await stream.aclose()

            # 4. Verify generator cleanup ran
            self.assertTrue(
                generator_cleaned_up.wait(timeout=1.0),
                "Generator finally block was not executed upon aclose()!",
            )

            # 5. Verify gpu_gate is immediately available for /api/image
            with TestClient(app) as client:
                img_resp = client.post(
                    "/api/image",
                    json={"scene": "photo", "session_id": f"sess_post_cancel_{uuid.uuid4().hex[:8]}"},
                )
                self.assertEqual(
                    img_resp.status_code,
                    200,
                    f"Subsequent image generation failed after chat cancellation: {img_resp.text}",
                )

        asyncio.run(scenario())

    def test_rapid_connect_and_cancel_cycles(self):
        """Stress-test 5 rapid start-and-cancel cycles to ensure no zombie tasks or deadlocks."""
        cleaned_count = 0
        cleaned_lock = threading.Lock()

        def stream_runner(message, user_name, history):
            nonlocal cleaned_count
            try:
                yield "hello"
                yield "world"
            finally:
                with cleaned_lock:
                    cleaned_count += 1

        app = create_app(runner=stream_runner)
        chat_fn, _ = app._deferred_apis[0]

        async def run_cycles():
            for cycle in range(5):
                stream = chat_fn("msg", "user", [])
                _ = await anext(stream)
                # Immediately abort without consuming rest
                await stream.aclose()

            # Ensure all 5 cycles cleaned up
            self.assertEqual(cleaned_count, 5, f"Expected 5 cleanups, observed {cleaned_count}")

            # Verify app can still process a full stream
            stream = chat_fn("msg", "user", [])
            tokens = []
            async for t in stream:
                tokens.append(t)
            self.assertEqual(tokens, ["hello", "world"])

        asyncio.run(run_cycles())

    # -------------------------------------------------------------------------
    # Challenge 5: Adversarial Intent Edge Cases
    # -------------------------------------------------------------------------
    def test_adversarial_intent_edge_cases(self):
        """Stress-test edge cases in intent classification: ambiguous prompts, multi-turn followups, and triggers."""
        # Ambiguous prompts that must NOT trigger generation
        ambiguous_cases = [
            "photo?",
            "selfies",
            "do you like taking photos?",
            "what kind of pictures do you have?",
            "photos are cool",
            "camera settings",
            "look at this photo of my dog",
            "I saw a photo exhibition today",
        ]
        for msg in ambiguous_cases:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg)
                self.assertFalse(res.is_explicit, f"Ambiguous message '{msg}' was classified as explicit!")
                self.assertIn(res.intent, (ImageIntent.AMBIGUOUS, ImageIntent.NONE))

        # Explicit portrait triggers -> must route to is_selfie == False
        portrait_cases = [
            "portrait of you",
            "portrait of you in traditional attire",
            "send me a portrait of you",
            "candid portrait of you sitting by a window",
            "portrait of you in a garden at night",
            "artistic portrait of you",
        ]
        for msg in portrait_cases:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg)
                self.assertTrue(res.is_explicit, f"Portrait message '{msg}' was not explicit")
                self.assertFalse(res.is_selfie, f"Portrait message '{msg}' resolved to is_selfie=True")
                self.assertIn(res.intent, (ImageIntent.PORTRAIT, ImageIntent.EXPLICIT_SCENE))

        # Explicit selfie triggers -> must route to is_selfie == True
        selfie_cases = [
            "selfie of you",
            "take a selfie",
            "send me a selfie",
            "selfie please",
            "apni selfie dikhao",
            "ek selfie bhejiye",
            "mirror selfie of you",
            "close-up selfie of you",
        ]
        for msg in selfie_cases:
            with self.subTest(msg=msg):
                res = classify_image_intent(msg)
                self.assertTrue(res.is_explicit, f"Selfie message '{msg}' was not explicit")
                self.assertTrue(res.is_selfie, f"Selfie message '{msg}' resolved to is_selfie=False")
                self.assertEqual(res.intent, ImageIntent.EXPLICIT_SELFIE)

        # Multi-turn follow-ups
        # 1. Prior portrait -> follow-up inherits portrait (is_selfie=False)
        portrait_hist = [
            {"role": "user", "content": "portrait of you in a red saree"},
            {"role": "assistant", "content": "I'll create that portrait for you!"},
        ]
        res_fol_p = classify_image_intent("where is the photo?", history=portrait_hist)
        self.assertTrue(res_fol_p.is_explicit)
        self.assertTrue(res_fol_p.is_followup)
        self.assertFalse(res_fol_p.is_selfie)
        self.assertIn("red saree", res_fol_p.scene.lower())

        # 2. Prior portrait, but user explicitly asks for selfie ("where is the selfie?") -> overrides to selfie (is_selfie=True)
        res_fol_override_s = classify_image_intent("where is the selfie?", history=portrait_hist)
        self.assertTrue(res_fol_override_s.is_explicit)
        self.assertTrue(res_fol_override_s.is_selfie)

        # 3. Prior selfie -> follow-up inherits selfie (is_selfie=True)
        selfie_hist = [
            {"role": "user", "content": "selfie of you in a red saree"},
            {"role": "assistant", "content": "Taking a selfie for you right now!"},
        ]
        res_fol_s = classify_image_intent("where is the photo?", history=selfie_hist)
        self.assertTrue(res_fol_s.is_explicit)
        self.assertTrue(res_fol_s.is_followup)
        self.assertTrue(res_fol_s.is_selfie)
        self.assertIn("red saree", res_fol_s.scene.lower())

        # 4. Prior selfie, but user explicitly asks for portrait ("where is the portrait?") -> overrides to portrait (is_selfie=False)
        res_fol_override_p = classify_image_intent("where is the portrait?", history=selfie_hist)
        self.assertTrue(res_fol_override_p.is_explicit)
        self.assertFalse(res_fol_override_p.is_selfie)

        # 5. Standalone follow-up phrase with no prior photo request -> must NOT be explicit
        plain_hist = [
            {"role": "user", "content": "How's your day going?"},
            {"role": "assistant", "content": "It's wonderful, thanks for asking!"},
        ]
        res_plain = classify_image_intent("where is the photo?", history=plain_hist)
        self.assertFalse(res_plain.is_explicit)

    def test_multi_attribute_scene_preservation_stress(self):
        """Stress-test enrich_scene_prompt across various multi-attribute scene descriptions."""
        test_scenes = [
            ("red saree in a garden at night", ["red saree", "garden", "night"], ["daylight", "bright modern room"]),
            ("black dress at a beach at sunset", ["black dress", "beach", "sunset"], ["office", "night"]),
            ("casual jeans in an office in morning", ["jeans", "office"], ["night", "garden"]),
            ("traditional lehenga at a festival at night", ["lehenga", "festival", "night"], ["daylight", "office"]),
        ]
        for scene_text, req_tokens, forbid_tokens in test_scenes:
            with self.subTest(scene=scene_text):
                enriched, _ = enrich_scene_prompt(scene_text, is_selfie=False)
                lower_p = enriched.lower()
                for token in req_tokens:
                    self.assertIn(token, lower_p, f"Token '{token}' was missing from enriched prompt: {enriched}")
                for token in forbid_tokens:
                    self.assertNotIn(token, lower_p, f"Contradictory token '{token}' found in enriched prompt: {enriched}")


if __name__ == "__main__":
    unittest.main()
