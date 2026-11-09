"""Milestone 4 Iteration 2 Gate: Challenger Stress & Empirical Test Suite.

Empirically challenges:
1. Idempotency cache invalidation on manual .webp file deletion.
2. HTTP /api/image re-request with identical (session_id, request_id) after deletion (0 ghost 404s).
3. 0-byte (truncated/corrupted) file detection and regeneration.
4. cleanup_expired_files(max_age_seconds=0) clearing files, registry, and idempotency cache.
5. Prevention of deleted key resurrection across process restart / registry reloading.
6. Concurrent stress between generate() and cleanup_expired_files().
"""

import asyncio
import concurrent.futures
import time
import unittest
import uuid

from fastapi.testclient import TestClient

from image_backend import (
    PRIVATE_GENERATED_DIR,
    ImageRuntime,
)
from server import create_app


class TestMilestone4Iteration2EmpiricalChallenges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PRIVATE_GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.run_tag = uuid.uuid4().hex[:8]
        self.runtime = ImageRuntime(is_mock=True)
        self.app = create_app(image_service=self.runtime)
        self.client = TestClient(self.app)

    def tearDown(self):
        try:
            self.client.close()
        except Exception:
            pass
        try:
            loop = asyncio.get_event_loop_policy().get_event_loop()
            if loop and not loop.is_closed():
                loop.close()
        except Exception:
            pass
        asyncio.set_event_loop(None)

    def test_manual_file_deletion_evicts_cache_and_regenerates_via_http_api(self):
        """EMPIRICAL CHALLENGE 1:

        When a generated .webp file is manually unlinked while cached as COMPLETED,
        a repeat request to /api/image with identical (session_id, request_id)
        must cleanly evict the stale cache, regenerate a new valid file,
        and return 200 without a 404 ghost hit.
        """
        session_id = f"sess_manual_del_{self.run_tag}"
        request_id = f"req_manual_del_{self.run_tag}"
        payload = {
            "scene": "reading book in cozy cafe",
            "session_id": session_id,
            "request_id": request_id,
            "is_selfie": False,
        }

        # 1. Initial request -> 200 OK
        resp1 = self.client.post("/api/image", json=payload)
        self.assertEqual(resp1.status_code, 200, f"Initial request failed: {resp1.text}")
        data1 = resp1.json()
        self.assertEqual(data1["status"], "COMPLETED")
        img_id1 = data1["image_id"]
        url1 = data1["url"]
        file1 = PRIVATE_GENERATED_DIR / f"{img_id1}.webp"
        self.assertTrue(file1.is_file(), f"Expected file {file1} to exist on disk")

        # 2. View authorized image -> 200 OK
        view1 = self.client.get(url1)
        self.assertEqual(view1.status_code, 200)
        self.assertGreater(len(view1.content), 100)

        # 3. Simulate external/TTL deletion of the file
        file1.unlink()
        self.assertFalse(file1.is_file())

        # 4. Old URL view must return 404 (expired) or 403, NOT 200
        view_stale = self.client.get(url1)
        self.assertEqual(view_stale.status_code, 404)

        # 5. Repeat request with the EXACT SAME session_id and request_id
        resp2 = self.client.post("/api/image", json=payload)
        self.assertEqual(resp2.status_code, 200, f"Regeneration failed: {resp2.text}")
        data2 = resp2.json()
        self.assertEqual(data2["status"], "COMPLETED")
        img_id2 = data2["image_id"]
        url2 = data2["url"]

        # CRITICAL ASSERTIONS:
        # a) New image ID must be generated (not stale ID)
        self.assertNotEqual(img_id1, img_id2, "Expected new image ID after stale cache eviction")
        # b) New file exists and is non-empty
        file2 = PRIVATE_GENERATED_DIR / f"{img_id2}.webp"
        self.assertTrue(file2.is_file())
        self.assertGreater(file2.stat().st_size, 100)
        # c) New authorized URL view must succeed with HTTP 200 (NO 404 ghost hit!)
        view2 = self.client.get(url2)
        self.assertEqual(view2.status_code, 200, f"Ghost 404 hit on regenerated image: {view2.status_code}")
        self.assertGreater(len(view2.content), 100)

    def test_zero_byte_file_detected_as_stale_and_regenerated(self):
        """EMPIRICAL CHALLENGE 2:

        If a generated .webp file is corrupted / 0-bytes on disk,
        generate() must detect file.stat().st_size == 0, invalidate
        the stale entry, and regenerate a non-empty image.
        """
        session_id = f"sess_zerobyte_{self.run_tag}"
        request_id = f"req_zerobyte_{self.run_tag}"

        res1 = self.runtime.generate(
            scene="sunset over mountains",
            session_id=session_id,
            request_id=request_id,
        )
        self.assertEqual(res1["status"], "COMPLETED")
        img_id1 = res1["image_id"]
        file1 = PRIVATE_GENERATED_DIR / f"{img_id1}.webp"
        self.assertTrue(file1.is_file())
        self.assertGreater(file1.stat().st_size, 0)

        # Corrupt file to 0 bytes
        file1.write_bytes(b"")
        self.assertEqual(file1.stat().st_size, 0)

        # Re-request with identical key
        res2 = self.runtime.generate(
            scene="sunset over mountains",
            session_id=session_id,
            request_id=request_id,
        )
        self.assertEqual(res2["status"], "COMPLETED")
        img_id2 = res2["image_id"]
        self.assertNotEqual(img_id1, img_id2, "0-byte file did not trigger regeneration!")
        file2 = PRIVATE_GENERATED_DIR / f"{img_id2}.webp"
        self.assertTrue(file2.is_file())
        self.assertGreater(file2.stat().st_size, 100)

    def test_cleanup_expired_files_zero_max_age_clears_files_registry_and_cache(self):
        """EMPIRICAL CHALLENGE 3:

        cleanup_expired_files(max_age_seconds=0) must atomically purge:
        - All .webp files in PRIVATE_GENERATED_DIR
        - All entries in _image_registry
        - All matching entries in _idempotency_cache
        And get_request_status() must return NOT_FOUND.
        """
        created_keys = []
        for i in range(5):
            sess = f"sess_purge_{self.run_tag}_{i}"
            req = f"req_purge_{self.run_tag}_{i}"
            res = self.runtime.generate(scene=f"scene {i}", session_id=sess, request_id=req)
            self.assertEqual(res["status"], "COMPLETED")
            created_keys.append((sess, req, res["image_id"]))

        # Verify all 5 files exist
        for _, _, img_id in created_keys:
            self.assertTrue((PRIVATE_GENERATED_DIR / f"{img_id}.webp").is_file())

        # Purge with max_age_seconds=0
        time.sleep(0.01)  # Ensure delta > 0
        removed = self.runtime.cleanup_expired_files(max_age_seconds=0)
        self.assertGreaterEqual(removed, 5)

        # 1. Verify files are gone
        for _, _, img_id in created_keys:
            self.assertFalse((PRIVATE_GENERATED_DIR / f"{img_id}.webp").is_file())

        # 2. Verify registry is purged of expired IDs
        for _, _, img_id in created_keys:
            self.assertNotIn(img_id, self.runtime._image_registry)

        # 3. Verify idempotency cache is purged of those keys
        for sess, req, _ in created_keys:
            cache_key = f"{sess}:{req}"
            self.assertNotIn(cache_key, self.runtime._idempotency_cache)
            status = self.runtime.get_request_status(req, sess)
            self.assertEqual(status["status"], "NOT_FOUND")

    def test_registry_reload_does_not_resurrect_deleted_keys(self):
        """EMPIRICAL CHALLENGE 4:

        When a new ImageRuntime instance is created, _load_registry()
        must NOT resurrect entries whose files were deleted on disk.
        """
        sess = f"sess_resurrect_{self.run_tag}"
        req = f"req_resurrect_{self.run_tag}"
        res = self.runtime.generate(scene="beach sunset", session_id=sess, request_id=req)
        img_id = res["image_id"]
        file_path = PRIVATE_GENERATED_DIR / f"{img_id}.webp"
        self.assertTrue(file_path.is_file())

        # Unlink file directly from disk without calling cleanup_expired_files()
        file_path.unlink()

        # Create a brand new ImageRuntime instance simulating server restart
        new_runtime = ImageRuntime(is_mock=True)

        # Verify new_runtime did NOT resurrect the stale img_id or cache entry
        self.assertNotIn(img_id, new_runtime._image_registry)
        cache_key = f"{sess}:{req}"
        self.assertNotIn(cache_key, new_runtime._idempotency_cache)
        self.assertEqual(new_runtime.get_request_status(req, sess)["status"], "NOT_FOUND")

    def test_concurrent_generate_and_cleanup_race_integrity(self):
        """EMPIRICAL CHALLENGE 5:

        Stress-test concurrent execution of generate() and cleanup_expired_files()
        under multithreaded load. Must not deadlock, crash with JSON decode errors,
        or leave corrupted states.
        """
        stop_event = False
        errors = []

        def generate_worker(worker_id):
            nonlocal stop_event
            for step in range(8):
                if stop_event:
                    break
                try:
                    s_id = f"sess_race_{self.run_tag}_{worker_id}"
                    r_id = f"req_race_{self.run_tag}_{worker_id}_{step}"
                    res = self.runtime.generate(scene="garden stroll", session_id=s_id, request_id=r_id)
                    if res["status"] != "COMPLETED":
                        errors.append(f"Unexpected status: {res}")
                except Exception as ex:
                    errors.append(f"Generate error: {ex}")

        def cleanup_worker():
            nonlocal stop_event
            for _ in range(12):
                if stop_event:
                    break
                try:
                    self.runtime.cleanup_expired_files(max_age_seconds=10)
                    time.sleep(0.01)
                except Exception as ex:
                    errors.append(f"Cleanup error: {ex}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(generate_worker, i) for i in range(4)]
            futures.append(executor.submit(cleanup_worker))
            futures.append(executor.submit(cleanup_worker))
            concurrent.futures.wait(futures)

        self.assertEqual(errors, [], f"Encountered errors during concurrent execution: {errors}")


if __name__ == "__main__":
    unittest.main()
