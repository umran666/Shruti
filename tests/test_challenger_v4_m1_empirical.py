"""Empirical Challenger Test Suite for Milestone 1 (challenger_v4_m1_2).

Exhaustive empirical challenge suite verifying:
1. Concurrency: Parallel interleaved text and image requests through SharedGPUScheduler
   enforce strict mutual exclusion under lock (max concurrent active workers == 1).
2. Text LLM Failure Immunity: Simulating text LLM uninitialized (None), throwing on call,
   or failing mid-stream while verifying explicit photo chat requests stream companion
   photo acknowledgments and /api/image completes independently without crashing.
3. State Machine & Output Verification: Request lifecycle transitions QUEUED -> RUNNING -> COMPLETED,
   and truncated (<1024 bytes) or corrupted header outputs fail verification and transition
   state to FAILED instead of COMPLETED.
4. Cancellation: Job cancellation (/api/image/cancel/{job_id}) properly aborts queued and
   running jobs, sets cancel events, and transitions state to CANCELLED.
"""

import asyncio
import concurrent.futures
import threading
import time
import unittest
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from image_backend import (
    PNG_MAGIC,
    PRIVATE_GENERATED_DIR,
    WEBP_FORMAT_MAGIC,
    WEBP_RIFF_MAGIC,
    CanonicalPhotoRequest,
    ImageJobState,
    verify_image_output,
)
from server import SharedGPUScheduler, create_app


class TestMilestone1EmpiricalChallenges(unittest.TestCase):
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

    # =========================================================================
    # AREA 1: STRESS TEST CONCURRENCY & MUTUAL EXCLUSION UNDER SHAREDGPUSCHEDULER
    # =========================================================================

    def test_scheduler_interleaved_text_and_image_mutual_exclusion(self):
        """Stress-test SharedGPUScheduler with interleaved parallel text and image requests.

        Verify strictly:
        - Max active workers in critical GPU section is never > 1 (strictly serialized).
        - All parallel text and image jobs complete successfully without deadlock.
        """
        active_gpu_workers = 0
        max_concurrent_gpu_workers = 0
        counter_lock = threading.Lock()
        completed_text = 0
        completed_image = 0

        scheduler = SharedGPUScheduler()

        def instrumented_text_runner(message, user_name, history):
            nonlocal active_gpu_workers, max_concurrent_gpu_workers, completed_text
            with counter_lock:
                active_gpu_workers += 1
                if active_gpu_workers > max_concurrent_gpu_workers:
                    max_concurrent_gpu_workers = active_gpu_workers
            try:
                # Assert strict serialization inside GPU critical section
                self.assertLessEqual(active_gpu_workers, 1, "Concurrent worker violation during text streaming!")
                time.sleep(0.015)
                yield f"Reply to {message}"
            finally:
                with counter_lock:
                    active_gpu_workers -= 1
                    completed_text += 1

        def instrumented_image_dispatch(scene="", user_name="", request_id="", **kwargs):
            nonlocal active_gpu_workers, max_concurrent_gpu_workers, completed_image
            with counter_lock:
                active_gpu_workers += 1
                if active_gpu_workers > max_concurrent_gpu_workers:
                    max_concurrent_gpu_workers = active_gpu_workers
            try:
                # Assert strict serialization inside GPU critical section
                self.assertLessEqual(active_gpu_workers, 1, "Concurrent worker violation during image generation!")
                time.sleep(0.02)
                # Write a valid dummy WebP file to satisfy output verification
                img_id = request_id or uuid.uuid4().hex
                dummy_path = PRIVATE_GENERATED_DIR / f"{img_id}.webp"
                header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                payload = header + b"\x00" * 1050
                dummy_path.write_bytes(payload)
                return {
                    "image_id": img_id,
                    "url": f"/api/image/view/{img_id}?token=tok_{img_id}",
                    "status": "COMPLETED",
                }
            finally:
                with counter_lock:
                    active_gpu_workers -= 1
                    completed_image += 1

        async def run_parallel_mixed_workload():
            tasks = []
            num_text = 10
            num_image = 10

            for i in range(num_text):
                async def _text_job(idx):
                    chunks = []
                    async for chunk in scheduler.schedule_text_generation(
                        instrumented_text_runner, f"msg_{idx}", "user", []
                    ):
                        chunks.append(chunk)
                    return chunks
                tasks.append(_text_job(i))

            for j in range(num_image):
                async def _image_job(idx):
                    req = CanonicalPhotoRequest(
                        request_id=f"req_mixed_{idx}_{uuid.uuid4().hex[:6]}",
                        original_user_instruction=f"photo {idx}",
                    )
                    return await scheduler.schedule_image_generation(
                        req, instrumented_image_dispatch, wait=True
                    )
                tasks.append(_image_job(j))

            import random
            random.seed(42)
            random.shuffle(tasks)

            return await asyncio.gather(*tasks)

        results = asyncio.run(run_parallel_mixed_workload())
        self.assertEqual(len(results), 20)
        self.assertEqual(completed_text, 10)
        self.assertEqual(completed_image, 10)
        self.assertEqual(
            max_concurrent_gpu_workers,
            1,
            f"Mutual exclusion failure! Observed {max_concurrent_gpu_workers} concurrent GPU workers.",
        )

    def test_http_parallel_image_requests_serialization(self):
        """Verify multiple parallel HTTP requests to /api/image strictly serialize on GPU."""
        active_gpu_workers = 0
        max_concurrent_gpu_workers = 0
        counter_lock = threading.Lock()

        class ConcurrentMockImageService:
            status = {}

            def generate(self, **kwargs):
                nonlocal active_gpu_workers, max_concurrent_gpu_workers
                with counter_lock:
                    active_gpu_workers += 1
                    if active_gpu_workers > max_concurrent_gpu_workers:
                        max_concurrent_gpu_workers = active_gpu_workers
                try:
                    time.sleep(0.025)
                    req_id = kwargs.get("request_id") or uuid.uuid4().hex
                    out_path = PRIVATE_GENERATED_DIR / f"{req_id}.webp"
                    header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                    out_path.write_bytes(header + b"\x00" * 1050)
                    return {
                        "image_id": req_id,
                        "url": f"/api/image/view/{req_id}?token=tok",
                        "status": "COMPLETED",
                    }
                finally:
                    with counter_lock:
                        active_gpu_workers -= 1

        app = create_app(image_service=ConcurrentMockImageService())

        with TestClient(app) as client:
            test_id = uuid.uuid4().hex[:6]

            def send_req(idx):
                return client.post(
                    "/api/image",
                    json={
                        "scene": f"portrait {idx}",
                        "session_id": f"sess_{test_id}_{idx}",
                        "request_id": f"req_{test_id}_{idx}",
                        "wait": True,
                    },
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(send_req, i) for i in range(8)]
                results = [f.result() for f in futures]

            for r in results:
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["status"], "COMPLETED")

            self.assertEqual(
                max_concurrent_gpu_workers,
                1,
                f"Concurrent GPU access detected across parallel /api/image requests: {max_concurrent_gpu_workers} > 1",
            )

    def test_http_chat_stream_blocks_image_request_until_completion(self):
        """Verify chat stream holds GPU gate and blocks concurrent /api/image until released."""
        execution_events = []
        chat_entered = threading.Event()
        chat_release = threading.Event()

        def slow_text_runner(message, user_name, history):
            execution_events.append("chat_start")
            chat_entered.set()
            chat_release.wait(timeout=2.0)
            execution_events.append("chat_end")
            yield "token1"
            yield "token2"

        class BlockingImageService:
            status = {}

            def generate(self, **kwargs):
                execution_events.append("image_start")
                time.sleep(0.01)
                execution_events.append("image_end")
                req_id = kwargs.get("request_id") or uuid.uuid4().hex
                out_path = PRIVATE_GENERATED_DIR / f"{req_id}.webp"
                header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                out_path.write_bytes(header + b"\x00" * 1050)
                return {
                    "image_id": req_id,
                    "url": f"/api/image/view/{req_id}?token=tok",
                    "status": "COMPLETED",
                }

        app = create_app(runner=slow_text_runner, image_service=BlockingImageService())
        chat_fn, _ = app._deferred_apis[0]

        async def run_scenario():
            stream = chat_fn("hello", "Alex", [])
            stream_task = asyncio.create_task(anext(stream))

            while not chat_entered.is_set():
                await asyncio.sleep(0.005)

            with TestClient(app) as client:
                img_future = asyncio.to_thread(
                    client.post,
                    "/api/image",
                    json={"scene": "photo", "session_id": f"sess_block_{uuid.uuid4().hex[:6]}", "wait": True},
                )

                # Wait slightly to ensure image request has arrived and is waiting on lock
                await asyncio.sleep(0.05)
                self.assertNotIn(
                    "image_start",
                    execution_events,
                    "Image generation started while chat was still holding GPU lock!",
                )

                # Release chat stream
                chat_release.set()
                await stream_task
                await stream.aclose()

                # Now image should complete
                resp = await img_future
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["status"], "COMPLETED")
                self.assertEqual(
                    execution_events,
                    ["chat_start", "chat_end", "image_start", "image_end"],
                    f"Unexpected order of execution: {execution_events}",
                )

        asyncio.run(run_scenario())

    # =========================================================================
    # AREA 2: STRESS TEST TEXT LLM FAILURE IMMUNITY
    # =========================================================================

    def test_explicit_photo_chat_when_text_llm_is_uninitialized(self):
        """When text LLM engine and runner are None, explicit photo requests succeed gracefully."""
        app = create_app(engine=None, runner=None)
        chat_fn, _ = app._deferred_apis[0]

        async def _call_chat(msg):
            chunks = []
            async for chunk in chat_fn(msg, "Alex", []):
                chunks.append(chunk)
            return "".join(chunks)

        # 1. Explicit selfie request (R1 / Acceptance Criteria)
        res1 = asyncio.run(_call_chat("Send a selfie in a red saree"))
        self.assertTrue(len(res1) > 0, "Response must not be empty")
        self.assertTrue(
            "selfie" in res1.lower() or "photo" in res1.lower(),
            f"Expected photo acknowledgment but got: {res1}",
        )

        # 2. Explicit bikini/swimwear photo request (R5 / Acceptance Criteria)
        res2 = asyncio.run(_call_chat("Picture of you in a bikini at sunset"))
        self.assertTrue(len(res2) > 0)
        self.assertTrue(
            "photo" in res2.lower() or "bikini" in res2.lower() or "sunset" in res2.lower(),
            f"Expected photo acknowledgment but got: {res2}",
        )

    def test_explicit_photo_chat_when_runner_throws_exception(self):
        """When text LLM throws RuntimeError, explicit photo chat handles it gracefully."""
        def broken_runner(message, user_name, history):
            raise RuntimeError("CUDA Out of Memory on Text LLM!")

        app = create_app(runner=broken_runner)
        chat_fn, _ = app._deferred_apis[0]

        async def _call_chat(msg):
            chunks = []
            async for chunk in chat_fn(msg, "Alex", []):
                chunks.append(chunk)
            return "".join(chunks)

        # Explicit photo should NOT crash with 500 / unhandled exception
        res = asyncio.run(_call_chat("Can you send a selfie?"))
        self.assertTrue(
            "selfie" in res.lower() or "photo" in res.lower(),
            f"Expected companion photo acknowledgment despite LLM crash, got: {res}",
        )

        # Non-photo chat SHOULD propagate the error (immunity is strictly for photos)
        with self.assertRaises(RuntimeError):
            asyncio.run(_call_chat("Explain general relativity"))

    def test_explicit_photo_chat_when_runner_fails_midstream_token0(self):
        """When text LLM generator raises on token 0, explicit photo chat falls back to photo acknowledgment."""
        def exploding_stream(message, user_name, history):
            if False:
                yield "never"
            raise RuntimeError("Pipeline failed on first token generation")

        app = create_app(runner=exploding_stream)
        chat_fn, _ = app._deferred_apis[0]

        async def _call_chat(msg):
            chunks = []
            async for chunk in chat_fn(msg, "Alex", []):
                chunks.append(chunk)
            return "".join(chunks)

        res = asyncio.run(_call_chat("Take a photo of you in a red saree"))
        self.assertTrue(
            "photo" in res.lower() or "saree" in res.lower(),
            f"Expected companion photo acknowledgment on mid-stream failure, got: {res}",
        )

    def test_api_image_succeeds_when_text_llm_is_dead(self):
        """Verify POST /api/image completes independently when text LLM is dead/uninitialized."""
        class WorkingMockImageService:
            status = {}

            def generate(self, **kwargs):
                req_id = kwargs.get("request_id") or uuid.uuid4().hex
                out_path = PRIVATE_GENERATED_DIR / f"{req_id}.webp"
                header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                out_path.write_bytes(header + b"\x00" * 1050)
                return {
                    "image_id": req_id,
                    "url": f"/api/image/view/{req_id}?token=valid_tok",
                    "status": "COMPLETED",
                }

        # App created with NO text engine and NO runner
        app = create_app(engine=None, runner=None, image_service=WorkingMockImageService())

        with TestClient(app) as client:
            resp = client.post(
                "/api/image",
                json={
                    "original_user_instruction": "Send a selfie in a red saree",
                    "session_id": "sess_dead_llm",
                    "request_id": f"req_dead_{uuid.uuid4().hex[:6]}",
                },
            )
            self.assertEqual(resp.status_code, 200, f"Expected 200 OK, got {resp.status_code}: {resp.text}")
            data = resp.json()
            self.assertEqual(data["status"], "COMPLETED")
            self.assertIn("url", data)

    # =========================================================================
    # AREA 3: STRESS TEST STATE MACHINE & OUTPUT VERIFICATION
    # =========================================================================

    def test_job_state_transitions_queued_running_completed(self):
        """Verify lifecycle transitions: QUEUED (immediate ack) -> RUNNING -> COMPLETED."""
        barrier = threading.Event()

        class ObservableImageService:
            status = {}

            def generate(self, **kwargs):
                barrier.wait(timeout=2.0)
                req_id = kwargs.get("request_id") or uuid.uuid4().hex
                out_path = PRIVATE_GENERATED_DIR / f"{req_id}.webp"
                header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                out_path.write_bytes(header + b"\x00" * 1050)
                return {
                    "image_id": req_id,
                    "url": f"/api/image/view/{req_id}?token=tok",
                    "status": "COMPLETED",
                }

        app = create_app(image_service=ObservableImageService())

        with TestClient(app) as client:
            req_id = f"req_state_{uuid.uuid4().hex[:8]}"
            # Dispatch with wait=False for immediate deterministic acknowledgment
            resp = client.post(
                "/api/image",
                json={
                    "scene": "state machine test",
                    "request_id": req_id,
                    "session_id": "sess_state",
                    "wait": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            initial_data = resp.json()
            self.assertEqual(initial_data["status"], ImageJobState.QUEUED.value)
            self.assertEqual(initial_data["job_id"], req_id)

            # Check status before releasing barrier (must be QUEUED or RUNNING)
            st_resp = client.get(f"/api/image/status/{req_id}")
            self.assertEqual(st_resp.status_code, 200)
            pre_status = st_resp.json()["status"]
            self.assertIn(pre_status, (ImageJobState.QUEUED.value, ImageJobState.RUNNING.value))

            # Release barrier to allow generation to complete
            barrier.set()
            time.sleep(0.05)

            # Poll until COMPLETED
            final_status = None
            for _ in range(25):
                st_resp = client.get(f"/api/image/status/{req_id}")
                if st_resp.json().get("status") == ImageJobState.COMPLETED.value:
                    final_status = st_resp.json()
                    break
                time.sleep(0.02)

            self.assertIsNotNone(final_status, "Job failed to reach COMPLETED state!")
            self.assertEqual(final_status["status"], ImageJobState.COMPLETED.value)
            self.assertIn("url", final_status)
            self.assertEqual(final_status["job_id"], req_id)

    def test_verify_image_output_boundary_matrix(self):
        """Stress-test verify_image_output across size boundaries and header corruptions."""
        test_dir = PRIVATE_GENERATED_DIR / "verification_stress"
        test_dir.mkdir(parents=True, exist_ok=True)

        # 1. Non-existent file
        self.assertFalse(verify_image_output(test_dir / "non_existent.webp"))

        # 2. 0-byte file
        zero_file = test_dir / "zero.png"
        zero_file.write_bytes(b"")
        self.assertFalse(verify_image_output(zero_file))

        # 3. 500-byte file (<1024) with valid PNG header
        trunc_png = test_dir / "trunc.png"
        trunc_png.write_bytes(PNG_MAGIC + b"\x00" * 492)
        self.assertEqual(trunc_png.stat().st_size, 500)
        self.assertFalse(verify_image_output(trunc_png, min_size=1024))

        # 4. Exactly 1024-byte file (boundary: <= min_size must fail)
        exact_1024 = test_dir / "exact_1024.png"
        exact_1024.write_bytes(PNG_MAGIC + b"\x00" * (1024 - len(PNG_MAGIC)))
        self.assertEqual(exact_1024.stat().st_size, 1024)
        self.assertFalse(verify_image_output(exact_1024, min_size=1024))

        # 5. 1025-byte file with valid PNG header (valid)
        valid_png = test_dir / "valid.png"
        valid_png.write_bytes(PNG_MAGIC + b"\x00" * (1025 - len(PNG_MAGIC)))
        self.assertEqual(valid_png.stat().st_size, 1025)
        self.assertTrue(verify_image_output(valid_png, min_size=1024))

        # 6. 1025-byte file with valid WebP header (valid)
        valid_webp = test_dir / "valid.webp"
        webp_hdr = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
        valid_webp.write_bytes(webp_hdr + b"\x00" * (1025 - len(webp_hdr)))
        self.assertEqual(valid_webp.stat().st_size, 1025)
        self.assertTrue(verify_image_output(valid_webp, min_size=1024))

        # 7. 2000-byte file with all zeros (invalid header)
        corrupt_zeros = test_dir / "zeros.webp"
        corrupt_zeros.write_bytes(b"\x00" * 2000)
        self.assertFalse(verify_image_output(corrupt_zeros, min_size=1024))

        # 8. 2000-byte file with corrupted WebP format bytes
        corrupt_webp = test_dir / "bad_webp.webp"
        bad_hdr = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + b"FAIL" + b"VP8 "
        corrupt_webp.write_bytes(bad_hdr + b"\x00" * (2000 - len(bad_hdr)))
        self.assertFalse(verify_image_output(corrupt_webp, min_size=1024))

    def test_corrupted_output_causes_job_to_transition_to_failed(self):
        """When generated file is corrupted or <1024 bytes, job transitions to FAILED (never COMPLETED)."""
        scheduler = SharedGPUScheduler()

        def corrupted_image_dispatch(scene="", user_name="", request_id="", **kwargs):
            img_id = request_id or uuid.uuid4().hex
            corrupted_path = PRIVATE_GENERATED_DIR / f"{img_id}.webp"
            # Write only 300 bytes (corrupted/truncated)
            corrupted_path.write_bytes(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 280)
            self.assertLess(corrupted_path.stat().st_size, 1024)
            return {
                "image_id": img_id,
                "url": f"/api/image/view/{img_id}?token=tok",
                "status": "COMPLETED",
            }

        req = CanonicalPhotoRequest(
            request_id=f"req_corrupt_{uuid.uuid4().hex[:6]}",
            original_user_instruction="photo in garden",
        )

        # schedule_image_generation should catch verification failure and raise
        with self.assertRaises(RuntimeError) as ctx:
            asyncio.run(scheduler.schedule_image_generation(req, corrupted_image_dispatch, wait=True))
        self.assertIn("Output verification failed", str(ctx.exception))

        # Crucial check: Job record state in scheduler MUST be FAILED, NOT COMPLETED!
        status_record = asyncio.run(scheduler.get_job_status(req.request_id))
        self.assertIsNotNone(status_record)
        self.assertEqual(
            status_record["state"],
            ImageJobState.FAILED.value,
            f"State must be FAILED upon output verification failure, got: {status_record['state']}",
        )
        self.assertEqual(status_record["status"], ImageJobState.FAILED.value)
        self.assertIn("Output verification failed", status_record["error"])

    # =========================================================================
    # AREA 4: STRESS TEST CANCELLATION
    # =========================================================================

    def test_cancel_queued_job_aborts_prior_to_gpu_execution(self):
        """Cancelling a queued job transitions state to CANCELLED and never runs on GPU."""
        scheduler = SharedGPUScheduler()
        dispatch_executed = threading.Event()

        def dummy_dispatch(scene="", user_name="", request_id="", **kwargs):
            dispatch_executed.set()
            return {"image_id": request_id, "status": "COMPLETED"}

        async def run_scenario():
            # Acquire GPU lock externally to simulate long running task holding GPU
            await scheduler._gpu_lock.acquire()

            # Schedule image job with wait=False (registers as QUEUED)
            req = CanonicalPhotoRequest(
                request_id=f"req_cancel_queued_{uuid.uuid4().hex[:6]}",
                original_user_instruction="cancel queued test",
            )
            reg_info = await scheduler.schedule_image_generation(req, dummy_dispatch, wait=False)
            self.assertEqual(reg_info["status"], ImageJobState.QUEUED.value)

            # Cancel while still QUEUED
            cancel_res = await scheduler.cancel_job(req.request_id)
            self.assertEqual(cancel_res["status"], ImageJobState.CANCELLED.value)

            # Verify status is CANCELLED immediately
            st = await scheduler.get_job_status(req.request_id)
            self.assertEqual(st["state"], ImageJobState.CANCELLED.value)

            # Now release GPU lock
            scheduler._gpu_lock.release()

            # Give event loop a cycle to run any pending queued tasks
            await asyncio.sleep(0.05)

            # Verify dispatch was NEVER executed
            self.assertFalse(dispatch_executed.is_set(), "Cancelled job must never execute on GPU!")

            # Verify final state remains CANCELLED
            st_final = await scheduler.get_job_status(req.request_id)
            self.assertEqual(st_final["state"], ImageJobState.CANCELLED.value)

        asyncio.run(run_scenario())

    def test_cancel_running_job_signals_cancel_event_and_transitions_to_cancelled(self):
        """Cancelling an active running job sets cancel_token and transitions to CANCELLED."""
        scheduler = SharedGPUScheduler()
        job_started = threading.Event()
        cancel_token_received = threading.Event()

        def slow_cancellable_dispatch(scene="", user_name="", request_id="", cancel_token=None, **kwargs):
            job_started.set()
            # Simulate polling cancel_token during diffusion steps
            for _ in range(50):
                if cancel_token and cancel_token.is_set():
                    cancel_token_received.set()
                    raise RuntimeError("Diffusion generation cancelled")
                time.sleep(0.02)
            return {"image_id": request_id, "status": "COMPLETED"}

        async def run_scenario():
            req = CanonicalPhotoRequest(
                request_id=f"req_cancel_run_{uuid.uuid4().hex[:6]}",
                original_user_instruction="cancel running test",
            )
            # Launch async job
            await scheduler.schedule_image_generation(req, slow_cancellable_dispatch, wait=False)

            # Wait until job enters execution
            while not job_started.is_set():
                await asyncio.sleep(0.005)

            # Job is now RUNNING; trigger cancellation
            cancel_res = await scheduler.cancel_job(req.request_id)
            self.assertEqual(cancel_res["status"], ImageJobState.CANCELLED.value)

            # Wait for dispatch to detect cancellation
            for _ in range(25):
                if cancel_token_received.is_set():
                    break
                await asyncio.sleep(0.02)

            self.assertTrue(cancel_token_received.is_set(), "cancel_token was not signaled to worker!")

            # Check status is CANCELLED
            st = await scheduler.get_job_status(req.request_id)
            self.assertEqual(
                st["state"],
                ImageJobState.CANCELLED.value,
                f"Expected CANCELLED state, got: {st['state']}",
            )

        asyncio.run(run_scenario())

    def test_cancel_unknown_job_returns_not_found(self):
        """HTTP cancel without or with bogus token returns 403 (no oracle); direct scheduler returns NOT_FOUND."""
        app = create_app()
        with TestClient(app) as client:
            resp_no_tok = client.post("/api/image/cancel/non_existent_job_123")
            self.assertEqual(resp_no_tok.status_code, 403)

            resp_bogus_query = client.post("/api/image/cancel/non_existent_job_123?cancel_token=bogus_tok")
            self.assertEqual(resp_bogus_query.status_code, 403)

            resp_bogus_hdr = client.post(
                "/api/image/cancel/non_existent_job_123",
                headers={"X-Cancel-Token": "bogus_tok"},
            )
            self.assertEqual(resp_bogus_hdr.status_code, 403)

        scheduler = SharedGPUScheduler()
        direct_res = asyncio.run(scheduler.cancel_job("non_existent_job_123"))
        self.assertEqual(direct_res["status"], "NOT_FOUND")

    def test_scheduler_job_map_bounded_with_all_active_first_128(self):
        """Registering 600 active/terminal jobs always keeps scheduler._jobs bounded at <= 512."""
        async def run_eviction_checks():
            # Scenario A: first 128 active (QUEUED/RUNNING), middle 200 terminal
            # (COMPLETED/FAILED/CANCELLED), remaining 272 active -> strictly terminal jobs evicted
            sched_mixed = SharedGPUScheduler()
            expected_states: dict[str, ImageJobState] = {}
            for i in range(600):
                req_id = f"mixed_{i}"
                rec = await sched_mixed.register_job(
                    CanonicalPhotoRequest(request_id=req_id, original_user_instruction="test")
                )
                if i == 0:
                    rec["state"] = ImageJobState.RUNNING
                    rec["status"] = ImageJobState.RUNNING.value
                elif 128 <= i < 200:
                    rec["state"] = ImageJobState.COMPLETED
                    rec["status"] = ImageJobState.COMPLETED.value
                elif 200 <= i < 264:
                    rec["state"] = ImageJobState.FAILED
                    rec["status"] = ImageJobState.FAILED.value
                elif 264 <= i < 328:
                    rec["state"] = ImageJobState.CANCELLED
                    rec["status"] = ImageJobState.CANCELLED.value
                expected_states[req_id] = rec["state"]

            self.assertLessEqual(len(sched_mixed._jobs), 512)
            self.assertEqual(len(sched_mixed._jobs), 400)
            terminal_states = {
                ImageJobState.COMPLETED,
                ImageJobState.FAILED,
                ImageJobState.CANCELLED,
            }
            active_states = {ImageJobState.QUEUED, ImageJobState.RUNNING}
            evicted_keys = set(expected_states) - set(sched_mixed._jobs)
            expected_evicted = {f"mixed_{i}" for i in range(128, 328)}
            self.assertEqual(evicted_keys, expected_evicted)
            self.assertTrue(all(expected_states[k] in terminal_states for k in evicted_keys))
            self.assertTrue(all(rec["state"] in active_states for rec in sched_mixed._jobs.values()))
            self.assertIn("mixed_0", sched_mixed._jobs)
            self.assertIn("mixed_599", sched_mixed._jobs)

            # Scenario B: all 600 jobs active (QUEUED) -> oldest evicted, <= 512 maintained, newest retained
            sched_active = SharedGPUScheduler()
            for i in range(600):
                await sched_active.register_job(
                    CanonicalPhotoRequest(request_id=f"active_{i}", original_user_instruction="test")
                )
            self.assertLessEqual(len(sched_active._jobs), 512)
            self.assertEqual(len(sched_active._jobs), 512)
            self.assertNotIn("active_0", sched_active._jobs)
            self.assertIn("active_599", sched_active._jobs)

        asyncio.run(run_eviction_checks())

    def test_cancel_running_job_holds_gpu_lock_until_worker_exits(self):
        """Cancelling running job1 holds _gpu_lock until job1's worker thread exits before job2 enters."""
        scheduler = SharedGPUScheduler()
        job1_entered = threading.Event()
        release_job1 = threading.Event()
        job1_exited = threading.Event()
        active_dispatches = 0
        max_concurrent_dispatches = 0
        dispatch_lock = threading.Lock()
        created_files: list[Path] = []

        def dispatch_fn(scene="", user_name="", request_id="", cancel_token=None, **kwargs):
            nonlocal active_dispatches, max_concurrent_dispatches
            with dispatch_lock:
                active_dispatches += 1
                max_concurrent_dispatches = max(max_concurrent_dispatches, active_dispatches)
            try:
                if request_id == "job1":
                    job1_entered.set()
                    release_job1.wait(timeout=3.0)
                    return {"image_id": "job1", "status": "COMPLETED"}
                out_path = PRIVATE_GENERATED_DIR / f"{request_id}.webp"
                header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
                out_path.write_bytes(header + b"\x00" * 1050)
                created_files.append(out_path)
                return {"image_id": request_id, "status": "COMPLETED"}
            finally:
                if request_id == "job1":
                    job1_exited.set()
                with dispatch_lock:
                    active_dispatches -= 1

        async def run_scenario():
            req1 = CanonicalPhotoRequest(
                request_id="job1",
                session_id="sess_lock_1",
                original_user_instruction="photo 1",
            )
            req2 = CanonicalPhotoRequest(
                request_id="job2",
                session_id="sess_lock_2",
                original_user_instruction="photo 2",
            )

            await scheduler.schedule_image_generation(req1, dispatch_fn, wait=False)
            while not job1_entered.is_set():
                await asyncio.sleep(0.005)

            # Start job2 while job1 is blocked inside worker
            await scheduler.schedule_image_generation(req2, dispatch_fn, wait=False)
            await asyncio.sleep(0.02)

            # Cancel job1 while job1 worker is still blocked
            cancel_res = await scheduler.cancel_job("job1")
            self.assertEqual(cancel_res["status"], ImageJobState.CANCELLED.value)

            # Give event loop several ticks; job2 MUST NOT enter while job1 has not exited
            for _ in range(10):
                await asyncio.sleep(0.01)
                self.assertFalse(job1_exited.is_set())
                self.assertEqual(max_concurrent_dispatches, 1)
                self.assertTrue(scheduler._gpu_lock.locked())

            st2_waiting = await scheduler.get_job_status("job2")
            self.assertEqual(st2_waiting["state"], ImageJobState.QUEUED.value)

            # Now release job1 worker and confirm job2 runs to COMPLETED
            release_job1.set()
            st2_final = None
            for _ in range(100):
                st2 = await scheduler.get_job_status("job2")
                if st2 and st2.get("state") == ImageJobState.COMPLETED.value:
                    st2_final = st2
                    break
                await asyncio.sleep(0.01)

            self.assertIsNotNone(st2_final, "job2 did not reach COMPLETED after job1 exited")
            self.assertEqual(max_concurrent_dispatches, 1)
            st1_final = await scheduler.get_job_status("job1")
            self.assertEqual(st1_final["state"], ImageJobState.CANCELLED.value)

        try:
            asyncio.run(run_scenario())
        finally:
            for path in created_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def test_task_cancel_gradio_stop_transitions_cancelled_and_holds_lock(self):
        """Directly cancelling awaiting task (Gradio Stop) holds lock until worker exits, sets CANCELLED, cleans flag, and allows retry."""
        from server import _cancel_flag_path

        scheduler = SharedGPUScheduler()
        job1_entered = threading.Event()
        release_job1 = threading.Event()
        seen_cancel_tokens: list[bool] = []
        created_files: list[Path] = []

        def dispatch_fn(scene="", user_name="", request_id="", cancel_token=None, **kwargs):
            if scene == "first_attempt":
                job1_entered.set()
                release_job1.wait(timeout=3.0)
                seen_cancel_tokens.append(bool(cancel_token and cancel_token.is_set()))
                return {"image_id": request_id, "status": "COMPLETED"}
            seen_cancel_tokens.append(bool(cancel_token and cancel_token.is_set()))
            out_path = PRIVATE_GENERATED_DIR / f"{request_id}.webp"
            header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
            out_path.write_bytes(header + b"\x00" * 1050)
            created_files.append(out_path)
            return {"image_id": request_id, "status": "COMPLETED"}

        async def run_scenario():
            sess_id = f"sess_stop_{uuid.uuid4().hex[:6]}"
            req_id = f"req_stop_{uuid.uuid4().hex[:6]}"
            flag_path = _cancel_flag_path(sess_id, req_id)
            self.assertIsNotNone(flag_path)

            req1 = CanonicalPhotoRequest(
                request_id=req_id,
                session_id=sess_id,
                original_user_instruction="first_attempt",
            )
            task = asyncio.create_task(scheduler.schedule_image_generation(req1, dispatch_fn, wait=True))
            while not job1_entered.is_set():
                await asyncio.sleep(0.005)

            # Simulate Gradio Stop / client disconnect cancelling the awaiting coroutine directly
            task.cancel()
            await asyncio.sleep(0.03)

            # Lock must stay held while thread is still running, and state must already be CANCELLED
            self.assertTrue(scheduler._gpu_lock.locked())
            self.assertFalse(task.done())
            st_during = await scheduler.get_job_status(req_id)
            self.assertEqual(st_during["state"], ImageJobState.CANCELLED.value)
            self.assertIsNotNone(st_during["completed_at"])
            self.assertTrue(flag_path.is_file())

            # Release worker thread and await task cancellation completion
            release_job1.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

            self.assertFalse(scheduler._gpu_lock.locked())
            self.assertFalse(flag_path.exists())
            self.assertEqual(seen_cancel_tokens, [True])

            st_after = await scheduler.get_job_status(req_id)
            self.assertEqual(st_after["state"], ImageJobState.CANCELLED.value)
            self.assertIsNotNone(st_after["completed_at"])

            # Retrying the same (session_id, request_id) must complete cleanly
            req_retry = CanonicalPhotoRequest(
                request_id=req_id,
                session_id=sess_id,
                original_user_instruction="retry_attempt",
            )
            retry_res = await scheduler.schedule_image_generation(req_retry, dispatch_fn, wait=True)
            self.assertEqual(retry_res["status"], ImageJobState.COMPLETED.value)
            self.assertEqual(seen_cancel_tokens, [True, False])
            self.assertFalse(flag_path.exists())

        try:
            asyncio.run(run_scenario())
        finally:
            for path in created_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def test_cancel_terminal_job_does_not_create_cancel_file_or_overwrite_state(self):
        """Calling cancel_job on COMPLETED or FAILED jobs returns terminal status and never writes an orphan cancel flag."""
        from server import _cancel_flag_path

        scheduler = SharedGPUScheduler()

        def ok_dispatch(request_id="", **kwargs):
            return {"image_id": request_id, "status": "COMPLETED"}

        def fail_dispatch(**kwargs):
            raise RuntimeError("boom")

        async def run_scenario():
            req_ok = CanonicalPhotoRequest(
                request_id=f"req_term_ok_{uuid.uuid4().hex[:6]}",
                session_id="sess_term_ok",
                original_user_instruction="ok",
            )
            ok_res = await scheduler.schedule_image_generation(req_ok, ok_dispatch, wait=True)
            self.assertEqual(ok_res["status"], ImageJobState.COMPLETED.value)
            ok_flag = _cancel_flag_path(req_ok.session_id, req_ok.request_id)
            self.assertFalse(ok_flag.exists())

            c_ok = await scheduler.cancel_job(req_ok.request_id, cancel_token=ok_res["cancel_token"])
            self.assertEqual(c_ok["status"], ImageJobState.COMPLETED.value)
            self.assertEqual(c_ok["state"], ImageJobState.COMPLETED.value)
            self.assertFalse(ok_flag.exists())
            self.assertFalse(scheduler._jobs[req_ok.request_id]["cancel_event"].is_set())

            req_fail = CanonicalPhotoRequest(
                request_id=f"req_term_fail_{uuid.uuid4().hex[:6]}",
                session_id="sess_term_fail",
                original_user_instruction="fail",
            )
            with self.assertRaises(RuntimeError):
                await scheduler.schedule_image_generation(req_fail, fail_dispatch, wait=True)
            fail_flag = _cancel_flag_path(req_fail.session_id, req_fail.request_id)
            self.assertFalse(fail_flag.exists())

            c_fail = await scheduler.cancel_job(req_fail.request_id)
            self.assertEqual(c_fail["status"], ImageJobState.FAILED.value)
            self.assertEqual(c_fail["state"], ImageJobState.FAILED.value)
            self.assertFalse(fail_flag.exists())
            self.assertFalse(scheduler._jobs[req_fail.request_id]["cancel_event"].is_set())

        asyncio.run(run_scenario())

    def test_immediate_retry_same_session_request_preserves_cancel_flag_for_inflight_worker(self):
        """Immediate retry of (session_id, request_id) must NOT unlink .cancel_<sha256> while cancelled attempt 1 still holds _gpu_lock."""
        from image_backend import GenerationCancelled
        from server import _cancel_flag_path, _FileCancelToken

        scheduler = SharedGPUScheduler()
        attempt1_entered = threading.Event()
        allow_attempt1_poll = threading.Event()
        attempt2_entered = threading.Event()
        attempts: list[tuple[str, bool]] = []
        created_files: list[Path] = []

        def dispatch_fn(scene="", user_name="", request_id="", session_id="", cancel_token=None, **kwargs):
            disk_only_token = _FileCancelToken(cancel_path=_cancel_flag_path(session_id, request_id))
            if scene == "attempt1":
                attempt1_entered.set()
                allow_attempt1_poll.wait(timeout=3.0)
                saw_cancel_file = disk_only_token.is_set()
                attempts.append(("attempt1", saw_cancel_file))
                if saw_cancel_file:
                    raise GenerationCancelled("Diffusion generation cancelled")
                return {"image_id": request_id, "status": "COMPLETED"}

            attempt2_entered.set()
            attempts.append(("attempt2", disk_only_token.is_set()))
            out_path = PRIVATE_GENERATED_DIR / f"{request_id}.webp"
            header = WEBP_RIFF_MAGIC + b"\x00\x00\x00\x00" + WEBP_FORMAT_MAGIC + b"VP8 "
            out_path.write_bytes(header + b"\x00" * 1050)
            created_files.append(out_path)
            return {"image_id": request_id, "status": "COMPLETED"}

        async def run_scenario():
            sess_id = f"sess_retry_{uuid.uuid4().hex[:6]}"
            req_id = f"req_retry_{uuid.uuid4().hex[:6]}"
            flag_path = _cancel_flag_path(sess_id, req_id)
            self.assertIsNotNone(flag_path)
            flag_path.unlink(missing_ok=True)

            try:
                req1 = CanonicalPhotoRequest(
                    request_id=req_id,
                    session_id=sess_id,
                    original_user_instruction="attempt1",
                )
                await scheduler.schedule_image_generation(req1, dispatch_fn, wait=False)
                task1 = scheduler._jobs[req_id]["task"]
                while not attempt1_entered.is_set():
                    await asyncio.sleep(0.005)

                # Cancel attempt 1 while it is blocked inside worker_task holding _gpu_lock
                cancel_res = await scheduler.cancel_job(req_id)
                self.assertEqual(cancel_res["status"], ImageJobState.CANCELLED.value)
                await asyncio.sleep(0.02)
                self.assertTrue(scheduler._gpu_lock.locked())
                self.assertTrue(flag_path.is_file())

                # Immediately retry with identical (session_id, request_id) BEFORE attempt 1 exits
                req2 = CanonicalPhotoRequest(
                    request_id=req_id,
                    session_id=sess_id,
                    original_user_instruction="attempt2",
                )
                reg2 = await scheduler.schedule_image_generation(req2, dispatch_fn, wait=False)
                self.assertEqual(reg2["status"], ImageJobState.QUEUED.value)
                task2 = scheduler._jobs[req_id]["task"]
                await asyncio.sleep(0.02)

                self.assertFalse(attempt2_entered.is_set())
                self.assertTrue(
                    flag_path.is_file(),
                    "Immediate retry deleted .cancel_<sha256> while cancelled attempt 1 was still running!",
                )

                # Unblock attempt 1 so it polls .cancel_<sha256> on disk and exits
                allow_attempt1_poll.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task1

                res2 = await task2
                self.assertEqual(res2["status"], ImageJobState.COMPLETED.value)
                self.assertEqual(attempts, [("attempt1", True), ("attempt2", False)])
                self.assertFalse(flag_path.exists())
                st2 = await scheduler.get_job_status(req_id)
                self.assertEqual(st2["status"], ImageJobState.COMPLETED.value)
            finally:
                allow_attempt1_poll.set()
                flag_path.unlink(missing_ok=True)

        try:
            asyncio.run(run_scenario())
        finally:
            for path in created_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


    def test_double_cancel_queued_retry_preserves_cancel_flag_for_inflight_worker_without_orphan(self):
        """Cancelling a queued retry before attempt 1 exits must preserve .cancel_<sha256> until attempt 1 finishes, then clean up."""
        from image_backend import GenerationCancelled
        from server import _cancel_flag_path, _FileCancelToken

        def _make_dispatch(attempt1_entered, allow_attempt1_poll, attempts):
            def dispatch_fn(scene="", user_name="", request_id="", session_id="", cancel_token=None, **kwargs):
                disk_only_token = _FileCancelToken(cancel_path=_cancel_flag_path(session_id, request_id))
                if scene == "attempt1":
                    attempt1_entered.set()
                    allow_attempt1_poll.wait(timeout=3.0)
                    saw_cancel_file = disk_only_token.is_set()
                    attempts.append(("attempt1", saw_cancel_file))
                    if saw_cancel_file:
                        raise GenerationCancelled("Diffusion generation cancelled")
                    return {"image_id": request_id, "status": "COMPLETED"}
                attempts.append(("attempt2", disk_only_token.is_set()))
                return {"image_id": request_id, "status": "COMPLETED"}

            return dispatch_fn

        async def run_forward_and_reverse_orders():
            # Order 1: Attempt 2 cancelled and completes cleanup BEFORE Attempt 1 exits
            scheduler = SharedGPUScheduler()
            attempt1_entered = threading.Event()
            allow_attempt1_poll = threading.Event()
            attempts: list[tuple[str, bool]] = []
            dispatch_fn = _make_dispatch(attempt1_entered, allow_attempt1_poll, attempts)

            sess_id = f"sess_dbl_{uuid.uuid4().hex[:6]}"
            req_id = f"req_dbl_{uuid.uuid4().hex[:6]}"
            flag_path = _cancel_flag_path(sess_id, req_id)
            self.assertIsNotNone(flag_path)
            flag_path.unlink(missing_ok=True)

            try:
                req1 = CanonicalPhotoRequest(
                    request_id=req_id,
                    session_id=sess_id,
                    original_user_instruction="attempt1",
                )
                await scheduler.schedule_image_generation(req1, dispatch_fn, wait=False)
                task1 = scheduler._jobs[req_id]["task"]
                while not attempt1_entered.is_set():
                    await asyncio.sleep(0.005)

                # Cancel Attempt 1 while it holds _gpu_lock
                c1 = await scheduler.cancel_job(req_id)
                self.assertEqual(c1["status"], ImageJobState.CANCELLED.value)
                await asyncio.sleep(0.02)
                self.assertTrue(scheduler._gpu_lock.locked())
                self.assertTrue(flag_path.is_file())

                # Enqueue Attempt 2 with same (session_id, request_id), then cancel Attempt 2 while queued
                req2 = CanonicalPhotoRequest(
                    request_id=req_id,
                    session_id=sess_id,
                    original_user_instruction="attempt2",
                )
                await scheduler.schedule_image_generation(req2, dispatch_fn, wait=False)
                task2 = scheduler._jobs[req_id]["task"]
                await asyncio.sleep(0.01)
                c2 = await scheduler.cancel_job(req_id)
                self.assertEqual(c2["status"], ImageJobState.CANCELLED.value)

                with self.assertRaises(asyncio.CancelledError):
                    await task2

                self.assertTrue(
                    flag_path.is_file(),
                    "Cancelling queued Attempt 2 prematurely unlinked .cancel_<sha256> while Attempt 1 still held _gpu_lock!",
                )

                # Now let Attempt 1 poll disk flag and exit
                allow_attempt1_poll.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task1

                self.assertEqual(attempts, [("attempt1", True)])
                self.assertFalse(flag_path.exists(), "Orphan .cancel_<sha256> remained after final worker exited!")
                self.assertEqual(scheduler._cancel_path_refs, {})
            finally:
                allow_attempt1_poll.set()
                flag_path.unlink(missing_ok=True)

            # Order 2 (reverse): Attempt 1 exits FIRST while Attempt 2 is cancelled afterwards / cleans up last
            scheduler2 = SharedGPUScheduler()
            a1_entered = threading.Event()
            a1_allow = threading.Event()
            attempts2: list[tuple[str, bool]] = []
            dispatch_fn2 = _make_dispatch(a1_entered, a1_allow, attempts2)

            sess2 = f"sess_rev_{uuid.uuid4().hex[:6]}"
            req2_id = f"req_rev_{uuid.uuid4().hex[:6]}"
            flag2 = _cancel_flag_path(sess2, req2_id)
            flag2.unlink(missing_ok=True)

            try:
                await scheduler2.schedule_image_generation(
                    CanonicalPhotoRequest(request_id=req2_id, session_id=sess2, original_user_instruction="attempt1"),
                    dispatch_fn2,
                    wait=False,
                )
                t1 = scheduler2._jobs[req2_id]["task"]
                while not a1_entered.is_set():
                    await asyncio.sleep(0.005)
                await scheduler2.cancel_job(req2_id)
                await asyncio.sleep(0.02)

                await scheduler2.schedule_image_generation(
                    CanonicalPhotoRequest(request_id=req2_id, session_id=sess2, original_user_instruction="attempt2"),
                    dispatch_fn2,
                    wait=False,
                )
                t2 = scheduler2._jobs[req2_id]["task"]
                await asyncio.sleep(0.01)

                # Cancel Attempt 2, then IMMEDIATELY unblock Attempt 1 so Attempt 1 cleans up before awaiting t2
                await scheduler2.cancel_job(req2_id)
                a1_allow.set()
                with self.assertRaises(asyncio.CancelledError):
                    await t1
                with self.assertRaises(asyncio.CancelledError):
                    await t2

                self.assertEqual(attempts2, [("attempt1", True)])
                self.assertFalse(flag2.exists(), "Reverse completion order left orphan .cancel_<sha256>!")
                self.assertEqual(scheduler2._cancel_path_refs, {})
            finally:
                a1_allow.set()
                flag2.unlink(missing_ok=True)

        asyncio.run(run_forward_and_reverse_orders())


if __name__ == "__main__":
    unittest.main()
