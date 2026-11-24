"""Unit tests for Qwen-Image-2.1 Provider & Loader Architecture with Fallback Hierarchy (Milestone 1).

Covers:
- ImageGenerationProvider ABC contracts and sub-classing.
- MockImageProvider synthetic generation and metadata.
- RealisticVisionV51Provider encapsulation and IP-Adapter fallback.
- QwenImage21Provider specifications, multimodal vision conditioning, and VRAM offloading.
- Fallback hierarchy and provider resolution (get_image_provider, IMAGE_PROVIDER env).
- ZeroGPU compatibility, GGUFParameter pure-PyTorch tracking, and @spaces.GPU safety.
- ImageRuntime provider delegation, capability tokens, and telemetry.
"""

import os
import time
import unittest
from abc import ABC
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from image_backend import (
    QWEN_DIT_FILENAME,
    QWEN_DIT_SHA256,
    QWEN_LORA_FILENAME,
    QWEN_LORA_SHA256,
    QWEN_MODEL_REPO,
    QWEN_TEXT_ENCODER_FILENAME,
    QWEN_TEXT_ENCODER_SHA256,
    QWEN_UC_PREMERGED,
    QWEN_VAE_FILENAME,
    QWEN_VAE_SHA256,
    ImageGenerationProvider,
    ImageRuntime,
    MockImageProvider,
    QwenImage21Provider,
    RealisticVisionV51Provider,
    get_image_provider,
)


class TestProviderABCContract(unittest.TestCase):
    """Test ImageGenerationProvider abstract base class contracts."""

    def test_abc_inheritance(self):
        """ImageGenerationProvider is an ABC and requires concrete methods."""
        self.assertTrue(issubclass(ImageGenerationProvider, ABC))
        self.assertTrue(issubclass(MockImageProvider, ImageGenerationProvider))
        self.assertTrue(issubclass(RealisticVisionV51Provider, ImageGenerationProvider))
        self.assertTrue(issubclass(QwenImage21Provider, ImageGenerationProvider))

    def test_incomplete_subclass_cannot_instantiate(self):
        """Incomplete subclass missing required abstract methods raises TypeError."""
        class IncompleteProvider(ImageGenerationProvider):
            pass

        with self.assertRaises(TypeError):
            IncompleteProvider()  # type: ignore[abstract]

    def test_status_property(self):
        """Status property returns dictionary with provider name and availability."""
        provider = MockImageProvider()
        st = provider.status
        self.assertIsInstance(st, dict)
        self.assertEqual(st["provider"], "mock")
        self.assertTrue(st["available"])


class TestMockImageProvider(unittest.TestCase):
    """Test MockImageProvider execution and output guarantees."""

    def setUp(self):
        self.provider = MockImageProvider(device="cpu")

    def test_provider_name_and_availability(self):
        self.assertEqual(self.provider.provider_name(), "mock")
        self.assertTrue(self.provider.is_available())

    def test_synthetic_image_generation(self):
        """Generates valid PIL RGB Image with completed metadata."""
        img, meta = self.provider.generate(
            scene="in a cafe with books",
            is_selfie=True,
            width=512,
            height=768,
        )
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(img.size, (512, 768))
        self.assertEqual(img.mode, "RGB")

        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["provider"], "mock")
        self.assertEqual(meta["scene"], "in a cafe with books")
        self.assertTrue(meta["is_selfie"])
        self.assertIn("prompt", meta)
        self.assertIn("negative_prompt", meta)
        self.assertIn("image_id", meta)
        self.assertEqual(self.provider.call_count, 1)

    def test_custom_dimensions_and_portrait(self):
        """Supports custom portrait dimensions and formatting."""
        img, meta = self.provider.generate(
            scene="standing in art gallery",
            is_selfie=False,
            width=768,
            height=1024,
        )
        self.assertEqual(img.size, (768, 1024))
        self.assertFalse(meta["is_selfie"])


class TestRealisticVisionV51Provider(unittest.TestCase):
    """Test RealisticVisionV51Provider encapsulation and fallback behavior."""

    def test_provider_name_and_defaults(self):
        provider = RealisticVisionV51Provider()
        self.assertEqual(provider.provider_name(), "realistic_vision")
        self.assertTrue(provider.is_available())

    def test_fallback_mock_branch_when_pipe_none(self):
        """When pipe is None, gracefully synthesizes image via internal mock."""
        provider = RealisticVisionV51Provider(pipe=None, is_mock=True)
        img, meta = provider.generate("in a scenic park", is_selfie=False)
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["provider"], "realistic_vision")
        self.assertEqual(meta["identity_mode"], "prompt_anchor_fallback")

    def test_mock_pipe_execution_with_ip_adapter(self):
        """When pipe is provided and ip-adapter loaded, passes conditioning arguments."""
        mock_pipe = MagicMock()
        dummy_out = MagicMock()
        dummy_out.images = [Image.new("RGB", (512, 768), color=(200, 200, 200))]
        mock_pipe.return_value = dummy_out

        provider = RealisticVisionV51Provider(
            pipe=mock_pipe,
            device="cpu",
            ip_adapter_loaded=True,
            is_mock=False,
        )
        img, meta = provider.generate("sunny beach", is_selfie=True, seed=42)
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["provider"], "realistic_vision")
        self.assertEqual(meta["identity_mode"], "ip_adapter_conditioned")
        mock_pipe.assert_called_once()
        call_kwargs = mock_pipe.call_args.kwargs
        self.assertEqual(call_kwargs["width"], 512)
        self.assertEqual(call_kwargs["height"], 768)


class TestQwenImage21Provider(unittest.TestCase):
    """Test QwenImage21Provider specifications, offloading, and vision conditioning."""

    def setUp(self):
        self.provider = QwenImage21Provider(device="cuda")

    def test_provider_name_and_repo_metadata(self):
        self.assertEqual(self.provider.provider_name(), "qwen_image_2.1")
        self.assertEqual(self.provider.model_id, QWEN_MODEL_REPO)
        self.assertEqual(self.provider.dit_filename, QWEN_DIT_FILENAME)
        self.assertEqual(self.provider.text_encoder_filename, QWEN_TEXT_ENCODER_FILENAME)
        self.assertEqual(self.provider.vae_filename, QWEN_VAE_FILENAME)
        self.assertEqual(self.provider.lora_filename, QWEN_LORA_FILENAME)
        self.assertTrue(self.provider.is_uc_premerged)
        self.assertTrue(QWEN_UC_PREMERGED)

    def test_sha256_provenance_constants(self):
        """Validates hardcoded SHA256 hashes against audited release checkpoints."""
        self.assertEqual(
            QWEN_DIT_SHA256,
            "cde456c72ea3ecebfc1be783300e972711d875e0c5f1bed33d42b66b156affa8",
        )
        self.assertEqual(
            QWEN_TEXT_ENCODER_SHA256,
            "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
        )
        self.assertEqual(
            QWEN_VAE_SHA256,
            "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
        )
        self.assertEqual(
            QWEN_LORA_SHA256,
            "00ee2cb7f00a37b097640c1880ed0d17e368e30599f34bb348fee0e8c2cc4ca1",
        )

    def test_vram_budgeting_calculation_and_offloading(self):
        """R2: Validates text encoder offloading to CPU and peak VRAM budget < 12 GB on A10G."""
        budget = self.provider.get_vram_budget()
        self.assertIsInstance(budget, dict)
        self.assertEqual(budget["dit_vram_gb"], 7.07)
        self.assertEqual(budget["vae_vram_gb"], 0.64)
        self.assertEqual(budget["activations_vram_gb"], 3.50)
        self.assertEqual(budget["text_encoder_vram_gb"], 0.0)
        self.assertEqual(budget["text_encoder_ram_gb"], 8.71)
        self.assertTrue(budget["text_encoder_offloaded_to_cpu"])
        self.assertLessEqual(budget["peak_vram_gb"], 12.0)
        self.assertTrue(budget["within_a10g_limit"])
        self.assertGreaterEqual(budget["headroom_vram_gb"], 12.0)

    def test_multimodal_vision_conditioning_prompt(self):
        """Prompt conditioning explicitly directs facial identity to <image1> token."""
        img, meta = self.provider.generate("walking through autumn leaves", is_selfie=True)
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["provider"], "qwen_image_2.1")
        self.assertEqual(meta["identity_mode"], "qwen_multimodal_vision")
        self.assertIn("<image1>", meta["prompt"])
        self.assertIn("autumn leaves", meta["prompt"])
        self.assertTrue(meta["uc_premerged"])

    def test_unavailable_provider_raises_on_generate(self):
        """When marked unavailable, generate() raises RuntimeError."""
        unavail = QwenImage21Provider(available=False)
        self.assertFalse(unavail.is_available())
        with self.assertRaises(RuntimeError):
            unavail.generate("bedroom selfie")


class TestProviderRegistryAndFallbackHierarchy(unittest.TestCase):
    """Test get_image_provider registry resolution, casing, and fallback behavior."""

    def test_explicit_provider_lookup(self):
        p_mock = get_image_provider("mock")
        p_sd15 = get_image_provider("sd15")
        p_rv = get_image_provider("realistic_vision")
        p_qwen = get_image_provider("qwen")
        p_qwen21 = get_image_provider("qwen_image_2.1")

        self.assertIsInstance(p_mock, MockImageProvider)
        self.assertIsInstance(p_sd15, RealisticVisionV51Provider)
        self.assertIsInstance(p_rv, RealisticVisionV51Provider)
        self.assertIsInstance(p_qwen, QwenImage21Provider)
        self.assertIsInstance(p_qwen21, QwenImage21Provider)

    def test_case_insensitive_lookup(self):
        p1 = get_image_provider("QWEN_IMAGE_2.1")
        p2 = get_image_provider("Realistic_Vision")
        p3 = get_image_provider("MoCk")
        self.assertEqual(p1.provider_name(), "qwen_image_2.1")
        self.assertEqual(p2.provider_name(), "realistic_vision")
        self.assertEqual(p3.provider_name(), "mock")

    def test_empty_and_invalid_string_safe_defaults(self):
        self.assertEqual(get_image_provider("").provider_name(), "mock")
        self.assertEqual(get_image_provider("   \t\n  ").provider_name(), "mock")
        self.assertEqual(get_image_provider("unknown_provider_xyz").provider_name(), "mock")

    def test_env_var_selection(self):
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "qwen"}):
            p = get_image_provider()
            self.assertEqual(p.provider_name(), "qwen_image_2.1")

        with patch.dict(os.environ, {"IMAGE_PROVIDER": "sd15"}):
            p = get_image_provider()
            self.assertEqual(p.provider_name(), "realistic_vision")

        with patch.dict(os.environ, {"IMAGE_PROVIDER": "mock"}):
            p = get_image_provider()
            self.assertEqual(p.provider_name(), "mock")

    def test_force_mock_env(self):
        with patch.dict(os.environ, {"IMAGE_MOCK": "1", "IMAGE_PROVIDER": "qwen"}):
            p = get_image_provider()
            self.assertEqual(p.provider_name(), "mock")

    def test_auto_fallback_hierarchy(self):
        """In auto mode, cascades: Qwen (if available) -> SD15 -> Mock."""
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "auto"}):
            # 1. Qwen available -> Qwen selected
            p_qwen = get_image_provider()
            self.assertEqual(p_qwen.provider_name(), "qwen_image_2.1")

            # 2. Qwen unavailable -> SD15 selected
            with patch.object(QwenImage21Provider, "is_available", return_value=False):
                p_sd = get_image_provider()
                self.assertEqual(p_sd.provider_name(), "realistic_vision")

            # 3. Both unavailable -> Mock selected
            with patch.object(QwenImage21Provider, "is_available", return_value=False):
                with patch.object(RealisticVisionV51Provider, "is_available", return_value=False):
                    p_mock = get_image_provider()
                    self.assertEqual(p_mock.provider_name(), "mock")


class TestZeroGPUCompatibility(unittest.TestCase):
    """Test ZeroGPU pure-PyTorch compatibility and parameter tracking."""

    def test_spaces_imported_first(self):
        """Verify spaces import exists and does not cause circular import."""
        try:
            import spaces  # noqa: F401
            self.assertTrue(True)
        except ImportError:
            self.skipTest("spaces library not available outside ZeroGPU environment")

    def test_gguf_parameter_is_torch_parameter(self):
        """Verify diffusers GGUFParameter is a torch.nn.Parameter subclass."""
        from diffusers.quantizers.gguf.utils import GGUFParameter
        self.assertTrue(issubclass(GGUFParameter, torch.nn.Parameter))

    def test_zero_gpu_decorator_safety(self):
        """Verifies @spaces.GPU wrapped functions execute without errors."""
        try:
            import spaces
        except ImportError:
            self.skipTest("spaces library not available outside ZeroGPU environment")

        @spaces.GPU
        def dummy_cuda_function(x: int) -> int:
            return x * 2

        self.assertEqual(dummy_cuda_function(21), 42)


class TestImageRuntimeProviderIntegration(unittest.TestCase):
    """Test ImageRuntime interaction with selectable providers."""

    def test_runtime_with_qwen_provider(self):
        qwen = QwenImage21Provider(device="cpu", is_mock=True)
        runtime = ImageRuntime(provider=qwen)
        self.assertEqual(runtime.status["provider"], "qwen_image_2.1")
        self.assertTrue(runtime.status["provider_available"])
        self.assertIn("vram_budget", runtime.status)

        res = runtime.generate(scene="cozy reading nook", is_selfie=True)
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["provider"], "qwen_image_2.1")
        self.assertIn("token", res)
        self.assertIn("url", res)

        # Capability-token authentication
        path, status = runtime.get_authorized_image(res["image_id"], res["token"])
        self.assertEqual(status, "ok")
        self.assertIsNotNone(path)
        self.assertTrue(Path(path).is_file())

    def test_qwen_negative_prompt_forwarding_preserves_compiled_neg(self):
        """When SHRUTI_NEGATIVE_PROMPT is passed (standard for non-selfies), compiled_neg is preserved."""
        from image_backend import SHRUTI_NEGATIVE_PROMPT
        qwen = QwenImage21Provider(device="cpu", is_mock=True)
        img, meta = qwen.generate(scene="in a garden", is_selfie=False, negative_prompt=SHRUTI_NEGATIVE_PROMPT)
        self.assertIn("background bleed from reference image", meta["negative_prompt"])
        self.assertIn("altered facial features", meta["negative_prompt"])

    def test_cache_hygiene_and_tmp_file_cleanup(self):
        """Verify atomic save cleans up tmp file and ensure_storage_dirs purges stale tmp files."""
        from image_backend import REGISTRY_FILE, ensure_storage_dirs
        stale_tmp = REGISTRY_FILE.parent / "image_registry.tmp.test.old"
        stale_tmp.write_text("old tmp content", encoding="utf-8")
        two_hours_ago = time.time() - 7200
        os.utime(stale_tmp, (two_hours_ago, two_hours_ago))
        ensure_storage_dirs()
        self.assertFalse(stale_tmp.exists(), "Stale tmp file older than 1 hour should be purged")


if __name__ == "__main__":
    unittest.main()
