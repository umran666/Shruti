"""Unit tests for the native Diffusers ImageRuntime and session authorization."""

import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_backend import (
    FALLBACK_REFERENCE_IMAGE_PATH,
    REFERENCE_FACECROP_IMAGE_PATH,
    REFERENCE_IMAGE_PATH,
    REGISTRY_FILE,
    SHRUTI_SCENES,
    ImageRuntime,
    SD15MockPipeline,
    build_image_prompt,
    enrich_scene_prompt,
    ensure_storage_dirs,
    get_reference_image_path,
    load_image_runtime,
)


class TestImageBackend(unittest.TestCase):
    def setUp(self):
        ensure_storage_dirs()
        REGISTRY_FILE.unlink(missing_ok=True)

    def test_build_image_prompt(self):
        # Empty scene defaults to compact CLIP-77 candid selfie prompt
        prompt_empty = build_image_prompt("", is_selfie=True)
        self.assertIn("young South Asian woman in her early 20s", prompt_empty)
        self.assertIn("pretty Indian face", prompt_empty)
        self.assertIn("dark wavy hair", prompt_empty)
        self.assertIn("selfie", prompt_empty)

        # Non-empty selfie prompt includes scene and smartphone selfie style
        prompt_selfie = build_image_prompt("drinking coffee by the window", is_selfie=True)
        self.assertIn("drinking coffee by the window", prompt_selfie)
        self.assertIn("smartphone selfie", prompt_selfie)

        # Scene depiction
        prompt_scene = build_image_prompt("in a garden wearing a red dress", is_selfie=False)
        self.assertIn("in a garden wearing a red dress", prompt_scene)

    def test_mock_image_generation_and_session_authorization(self):
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)
        res = runtime.generate(
            scene="cozy reading nook", user_name="Alex", request_id="req-123", session_id="owner-session-abc"
        )

        self.assertEqual(res["request_id"], "req-123")
        self.assertEqual(res["session_id"], "owner-session-abc")
        self.assertTrue(res["url"].startswith("/api/image/view/"))
        self.assertIn("token=", res["url"])
        self.assertIn("Alex", res["caption"])

        # Check authorized access with valid capability token
        authorized_path, status = runtime.get_authorized_image(res["image_id"], res["token"])
        self.assertEqual(status, "ok")
        self.assertIsNotNone(authorized_path)
        self.assertTrue(authorized_path.is_file())
        self.assertGreater(authorized_path.stat().st_size, 0)

        # Check unauthorized access (invalid capability token) returns None, "unauthorized"
        unauthorized_path, status = runtime.get_authorized_image(res["image_id"], "stranger-session-xyz")
        self.assertIsNone(unauthorized_path)
        self.assertEqual(status, "unauthorized")

        # Check missing token returns None, "unauthorized"
        empty_path, status = runtime.get_authorized_image(res["image_id"], "")
        self.assertIsNone(empty_path)
        self.assertEqual(status, "unauthorized")

    def test_request_id_idempotency_and_regeneration(self):
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

        res1 = runtime.generate(scene="rainy evening", user_name="Alex", request_id="fixed-req-id", session_id="sess_1")
        self.assertEqual(runtime.call_count, 1)

        # Re-submitting the exact same request_id in same session hits cache
        res2 = runtime.generate(scene="rainy evening", user_name="Alex", request_id="fixed-req-id", session_id="sess_1")
        self.assertEqual(runtime.call_count, 1)
        self.assertEqual(res1["url"], res2["url"])

        # Intentional regeneration (new request_id) produces fresh generation
        res3 = runtime.generate(scene="rainy evening", user_name="Alex", request_id="different-req-id", session_id="sess_1")
        self.assertEqual(runtime.call_count, 2)
        self.assertNotEqual(res1["url"], res3["url"])

    def test_cross_session_idempotency_isolation(self):
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

        # Session A sends request_id "shared-turn-id"
        res_a = runtime.generate(scene="beach sunset", user_name="Alex", request_id="shared-turn-id", session_id="sess_A")
        self.assertEqual(runtime.call_count, 1)

        # Session B sends same request_id "shared-turn-id" -> must NOT hit Session A's cache
        res_b = runtime.generate(scene="beach sunset", user_name="Jordan", request_id="shared-turn-id", session_id="sess_B")
        self.assertEqual(runtime.call_count, 2)
        self.assertNotEqual(res_a["image_id"], res_b["image_id"])
        self.assertNotEqual(res_a["token"], res_b["token"])

    def test_corrupted_registry_recovery(self):
        # Corrupt the registry file with unparseable data
        REGISTRY_FILE.write_text("{ corrupt json data ::: [ ]", encoding="utf-8")

        # ImageRuntime initialization must recover gracefully
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)
        self.assertEqual(len(runtime._image_registry), 0)
        self.assertEqual(len(runtime._idempotency_cache), 0)

        # New generations should save cleanly over the corrupted file
        res = runtime.generate(scene="mountain hike", request_id="post-corrupt", session_id="sess_ok")
        self.assertTrue(REGISTRY_FILE.is_file())
        self.assertIn(res["image_id"], runtime._image_registry)

    def test_cleanup_expired_files(self):
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)
        res = runtime.generate(scene="old photo", session_id="sess_clean")
        img_file, status = runtime.get_authorized_image(res["image_id"], res["token"])
        self.assertEqual(status, "ok")
        self.assertIsNotNone(img_file)
        self.assertTrue(img_file.is_file())

        # Age the registry record artificially
        runtime._image_registry[res["image_id"]]["created_at"] = time.time() - 10000

        removed = runtime.cleanup_expired_files(max_age_seconds=7200)
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(img_file.exists())

    def test_lifecycle_states(self):
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

        # Before request, status is NOT_FOUND
        status_none = runtime.get_request_status("req-life-1", "sess-life")
        self.assertEqual(status_none["status"], "NOT_FOUND")

        # After generate, status is COMPLETED
        res = runtime.generate(scene="spring picnic", request_id="req-life-1", session_id="sess-life")
        self.assertEqual(res["status"], "COMPLETED")

        status_done = runtime.get_request_status("req-life-1", "sess-life")
        self.assertEqual(status_done["status"], "COMPLETED")
        self.assertEqual(status_done["image_id"], res["image_id"])

    def test_load_image_runtime_mock_env(self):
        with patch.dict(os.environ, {"IMAGE_MOCK": "1"}, clear=True):
            runtime = load_image_runtime(device="cpu")
            self.assertTrue(runtime.is_mock)
            self.assertEqual(runtime.status["device"], "cpu")

    def test_enrich_scene_prompt_compositional_preservation_regression_r4(self):
        """Regression tests for R2 and R4: preserve outfit, environment, and lighting together without conflicts."""
        # 1. Assert enrich_scene_prompt("red saree in a garden at night", is_selfie=False)
        # preserves "red saree", "garden", "night", and does NOT contain "indoors" or "daylight"
        clean_scene, is_selfie = enrich_scene_prompt("red saree in a garden at night", is_selfie=False)
        self.assertFalse(is_selfie)
        clean_lower = clean_scene.lower()
        self.assertIn("red saree", clean_lower)
        self.assertIn("garden", clean_lower)
        self.assertIn("night", clean_lower)
        self.assertNotIn("indoors", clean_lower)
        self.assertNotIn("daylight", clean_lower)

        # 2. Assert backwards compatibility for bedroom_selfie and empty prompt
        empty_scene, empty_selfie = enrich_scene_prompt("")
        self.assertEqual(empty_scene, SHRUTI_SCENES["bedroom_selfie"])
        self.assertTrue(empty_selfie)

        bedroom_scene, bedroom_selfie = enrich_scene_prompt("bedroom_selfie")
        self.assertEqual(bedroom_scene, SHRUTI_SCENES["bedroom_selfie"])
        self.assertTrue(bedroom_selfie)

        # 3. Assert orthogonal composition for other combinations
        sunset_dress, sunset_selfie = enrich_scene_prompt("black dress at sunset", is_selfie=False)
        self.assertFalse(sunset_selfie)
        self.assertIn("black dress", sunset_dress.lower())
        self.assertIn("sunset", sunset_dress.lower())
        self.assertNotIn("indoors", sunset_dress.lower())
        self.assertNotIn("daylight", sunset_dress.lower())

    def test_image_runtime_generate_portrait_framing_regression_r4(self):
        """Regression test for R1 and R4: Assert ImageRuntime.generate(scene='portrait in a garden', is_selfie=False) generates portrait framing."""
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)

        res = runtime.generate(scene="portrait in a garden", is_selfie=False)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertFalse(res["is_selfie"])
        self.assertIn("candid portrait", res["prompt"])
        self.assertNotIn("smartphone selfie", res["prompt"])
        self.assertNotIn("holding the phone", res["prompt"])

        # Also verify selfie mode generates selfie framing
        res_selfie = runtime.generate(scene="selfie in a garden", is_selfie=True)
        self.assertTrue(res_selfie["is_selfie"])
        self.assertIn("smartphone selfie", res_selfie["prompt"])
        self.assertIn("holding the phone", res_selfie["prompt"])

    def test_reference_image_hierarchy_and_facecrop_priority_r3(self):
        """Test R3: canonical face crop priority and hierarchy fallback."""
        from PIL import Image

        self.assertTrue(REFERENCE_FACECROP_IMAGE_PATH.is_file())
        with Image.open(REFERENCE_FACECROP_IMAGE_PATH) as img:
            self.assertEqual(img.size, (524, 512))
            self.assertEqual(img.mode, "RGB")

        # 1. Prefer facecrop when present
        self.assertEqual(get_reference_image_path(), REFERENCE_FACECROP_IMAGE_PATH)

        # 2. Status reports facecrop path
        runtime = ImageRuntime(pipe=None, device="cpu", is_mock=True)
        self.assertTrue(runtime.status["reference_image_available"])
        self.assertEqual(runtime.status["reference_image_path"], str(REFERENCE_FACECROP_IMAGE_PATH))

        # 3. Fallback hierarchy: facecrop -> canonical -> fallback
        with patch.object(Path, "is_file", autospec=True) as mock_is_file:
            def side_effect(p):
                if p == REFERENCE_FACECROP_IMAGE_PATH:
                    return False
                if p == REFERENCE_IMAGE_PATH:
                    return True
                return False

            mock_is_file.side_effect = side_effect
            self.assertEqual(get_reference_image_path(), REFERENCE_IMAGE_PATH)

        with patch.object(Path, "is_file", autospec=True) as mock_is_file:
            def side_effect(p):
                if p in (REFERENCE_FACECROP_IMAGE_PATH, REFERENCE_IMAGE_PATH):
                    return False
                if p == FALLBACK_REFERENCE_IMAGE_PATH:
                    return True
                return False

            mock_is_file.side_effect = side_effect
            self.assertEqual(get_reference_image_path(), FALLBACK_REFERENCE_IMAGE_PATH)

        with patch.object(Path, "is_file", autospec=True) as mock_is_file:
            mock_is_file.return_value = False
            self.assertIsNone(get_reference_image_path())

    def test_sd15_mock_pipeline_and_ip_adapter_plus_face_defaults_r3(self):
        """Test R3: SD15MockPipeline tracking and IP-Adapter image forwarding."""
        pipe = SD15MockPipeline()
        pipe.load_ip_adapter()
        self.assertEqual(pipe.ip_adapter_weight_name, "ip-adapter-plus-face_sd15.safetensors")
        self.assertEqual(pipe.ip_adapter_repo, "h94/IP-Adapter")
        self.assertTrue(pipe.ip_adapter_loaded)

        pipe.set_ip_adapter_scale(0.70)
        self.assertAlmostEqual(pipe.ip_adapter_scale, 0.70)

        # Generate via ImageRuntime with ip_adapter_loaded=True
        runtime = ImageRuntime(pipe=pipe, device="cpu", is_mock=False)
        runtime.ip_adapter_loaded = True

        res = runtime.generate(scene="cozy cafe", request_id="req-r3-pipe", session_id="sess-r3")
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["identity_mode"], "ip_adapter_conditioned")
        self.assertIn("Canonical facial conditioning active.", res["drift_disclosure"])

        # Check IP-Adapter image passed to pipeline is the face crop
        self.assertIn("ip_adapter_image", pipe.last_call_kwargs)
        passed_img = pipe.last_call_kwargs["ip_adapter_image"]
        self.assertEqual(passed_img.size, (524, 378))

    def test_load_image_runtime_ip_adapter_plus_face_configuration_r3(self):
        """Test R3: load_image_runtime sets ip-adapter-plus-face_sd15.safetensors and default scale 0.38."""
        mock_diffusers = MagicMock()
        mock_pipe = MagicMock()
        mock_diffusers.StableDiffusionPipeline.from_pretrained.return_value = mock_pipe
        mock_diffusers.AutoencoderKL.from_pretrained.return_value = MagicMock()

        with patch.dict(sys.modules, {"diffusers": mock_diffusers}):
            # Default scale 0.38
            with patch.dict(os.environ, {"IMAGE_MOCK": "0", "ENABLE_IP_ADAPTER": "true", "IMAGE_PROVIDER": "realistic_vision"}, clear=False):
                os.environ.pop("IP_ADAPTER_SCALE", None)
                with patch("torch.cuda.is_available", return_value=True):
                    runtime = load_image_runtime(device="cuda")
                    self.assertTrue(runtime.ip_adapter_loaded)
                    mock_pipe.load_ip_adapter.assert_called_with(
                        "h94/IP-Adapter",
                        subfolder="models",
                        weight_name="ip-adapter-plus-face_sd15.safetensors",
                    )
                    mock_pipe.set_ip_adapter_scale.assert_called_with(0.38)

            # Env override for scale
            with patch.dict(os.environ, {"IMAGE_MOCK": "0", "ENABLE_IP_ADAPTER": "true", "IP_ADAPTER_SCALE": "0.85", "IMAGE_PROVIDER": "realistic_vision"}, clear=False):
                with patch("torch.cuda.is_available", return_value=True):
                    runtime = load_image_runtime(device="cuda")
                    self.assertTrue(runtime.ip_adapter_loaded)
                    mock_pipe.set_ip_adapter_scale.assert_called_with(0.85)


if __name__ == "__main__":
    unittest.main()
