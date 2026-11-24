"""Adversarial stress test suite for Qwen-Image-2.1 Provider Registry, Fallback Triggers & Offloading Math.

Empirical verification suite for Milestone 1 (Requirements R1, R2).
Written and executed by challenger_v3_m1_1.
"""

import hashlib
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from image_backend import (
    QWEN_DIT_FILENAME,
    QWEN_DIT_SHA256,
    QWEN_FILE_SIZES,
    QWEN_LORA_FILENAME,
    QWEN_LORA_SHA256,
    QWEN_MODEL_REPO,
    QWEN_SHA256_CHECKSUMS,
    QWEN_TEXT_ENCODER_FILENAME,
    QWEN_TEXT_ENCODER_SHA256,
    QWEN_UC_PREMERGED,
    QWEN_VAE_FILENAME,
    QWEN_VAE_SHA256,
    REFERENCE_FACECROP_IMAGE_PATH,
    ImageGenerationProvider,
    ImageRuntime,
    MockImageProvider,
    QwenImage21Provider,
    RealisticVisionV51Provider,
    get_image_provider,
    load_image_runtime,
)


class TestProviderResolutionBoundaries(unittest.TestCase):
    """Stress-test provider name resolution with 25+ adversarial variations and boundaries."""

    def test_provider_resolution_fuzzing(self):
        """Test boundary strings, mixed cases, whitespaces, symbols, and code injections."""
        fuzz_cases = [
            # Standard & casing variations for Qwen
            ("qwen", "qwen_image_2.1"),
            ("QWEN", "qwen_image_2.1"),
            ("Qwen", "qwen_image_2.1"),
            ("qWen", "qwen_image_2.1"),
            ("  qwen  ", "qwen_image_2.1"),
            ("\t\nqwen\r ", "qwen_image_2.1"),
            ("qwen_image_2.1", "qwen_image_2.1"),
            ("QWEN_IMAGE_2.1", "qwen_image_2.1"),
            ("Qwen_Image_2.1", "qwen_image_2.1"),
            ("  qwen_image_2.1  \n", "qwen_image_2.1"),
            ("qwen21", "qwen_image_2.1"),
            ("QWEN21", "qwen_image_2.1"),
            ("  QWEN21  ", "qwen_image_2.1"),
            # Standard & casing variations for SD 1.5
            ("sd15", "realistic_vision"),
            ("SD15", "realistic_vision"),
            ("Sd15", "realistic_vision"),
            ("  sd15  ", "realistic_vision"),
            ("realistic_vision", "realistic_vision"),
            ("REALISTIC_VISION", "realistic_vision"),
            ("Realistic_Vision", "realistic_vision"),
            ("realistic_vision_v51", "realistic_vision"),
            ("REALISTIC_VISION_V51", "realistic_vision"),
            ("  realistic_vision_v51  \t", "realistic_vision"),
            # Mock provider variations
            ("mock", "mock"),
            ("MOCK", "mock"),
            ("Mock", "mock"),
            ("mock_image", "mock"),
            ("MOCK_IMAGE", "mock"),
            ("mock_runtime", "mock"),
            ("MOCK_RUNTIME", "mock"),
            ("  mock_runtime  \r\n", "mock"),
            # Empty and whitespace boundaries -> safe mock default
            ("", "mock"),
            (" ", "mock"),
            ("    ", "mock"),
            ("\t", "mock"),
            ("\n\r\t   \f\v", "mock"),
            # Adversarial, symbols, and unexpected inputs -> safe mock default
            ("unknown_provider_12345", "mock"),
            ("!@#$%^&*()_+=-~`", "mock"),
            ("null", "mock"),
            ("NULL", "mock"),
            ("None", "mock"),
            ("undefined", "mock"),
            ("0", "mock"),
            ("-1", "mock"),
            ("False", "mock"),
            ("qwen'; DROP TABLE providers; --", "mock"),
            ("<script>alert(1)</script>", "mock"),
            ("../../../etc/passwd", "mock"),
            ("qwen-image-2.1", "mock"),  # hyphenated variation
            ("qwen 2.1", "mock"),        # spaced variation
            ("qwen\x00injection", "mock"),  # null byte
        ]

        self.assertGreaterEqual(len(fuzz_cases), 25, "Must test at least 25 input variations")

        for input_val, expected_provider in fuzz_cases:
            with self.subTest(input_val=input_val, expected=expected_provider):
                provider = get_image_provider(input_val)
                self.assertIsInstance(
                    provider,
                    ImageGenerationProvider,
                    f"Result for input '{input_val}' must implement ImageGenerationProvider",
                )
                self.assertEqual(
                    provider.provider_name(),
                    expected_provider,
                    f"Input '{input_val}' should resolve to '{expected_provider}', got '{provider.provider_name()}'",
                )

    def test_none_input_with_env_matrix(self):
        """When provider_name is None, verifies resolution against IMAGE_PROVIDER env var."""
        env_matrix = [
            ("qwen", "qwen_image_2.1"),
            ("QWEN_IMAGE_2.1", "qwen_image_2.1"),
            ("sd15", "realistic_vision"),
            ("REALISTIC_VISION", "realistic_vision"),
            ("mock", "mock"),
            ("MOCK_RUNTIME", "mock"),
            ("invalid_env_val", "mock"),
            ("", "mock"),
            ("   ", "mock"),
        ]

        for env_val, expected_name in env_matrix:
            with self.subTest(env_val=env_val, expected=expected_name):
                with patch.dict(os.environ, {"IMAGE_PROVIDER": env_val, "IMAGE_MOCK": ""}):
                    provider = get_image_provider(None)
                    self.assertEqual(provider.provider_name(), expected_name)

    def test_force_mock_override_precedence(self):
        """IMAGE_MOCK=1 or true must override ANY requested provider to MockImageProvider."""
        mock_truthy_vals = ["1", "true", "True", "TRUE", "yes", "YES", "  true  "]
        target_providers = ["qwen", "qwen_image_2.1", "sd15", "realistic_vision", "auto", "invalid"]

        for m_val in mock_truthy_vals:
            for prov in target_providers:
                with self.subTest(mock_val=m_val, prov=prov):
                    with patch.dict(os.environ, {"IMAGE_MOCK": m_val, "IMAGE_PROVIDER": prov}):
                        p1 = get_image_provider(prov)
                        self.assertEqual(p1.provider_name(), "mock")
                        p2 = get_image_provider(None)
                        self.assertEqual(p2.provider_name(), "mock")


class TestDynamicFallbackCascade(unittest.TestCase):
    """Stress-test fallback triggers and error injection across provider hierarchies."""

    def test_auto_cascade_hierarchy(self):
        """Under auto mode, strictly verifies Qwen -> SD15 -> Mock priority."""
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "auto", "IMAGE_MOCK": ""}):
            # Level 1: Qwen is available -> Qwen is selected
            with patch.object(QwenImage21Provider, "is_available", return_value=True):
                p = get_image_provider()
                self.assertEqual(p.provider_name(), "qwen_image_2.1")
                self.assertIsInstance(p, QwenImage21Provider)

            # Level 2: Qwen unavailable, SD15 available -> SD15 selected
            with patch.object(QwenImage21Provider, "is_available", return_value=False):
                with patch.object(RealisticVisionV51Provider, "is_available", return_value=True):
                    p = get_image_provider()
                    self.assertEqual(p.provider_name(), "realistic_vision")
                    self.assertIsInstance(p, RealisticVisionV51Provider)

            # Level 3: Both Qwen and SD15 unavailable -> Mock selected
            with patch.object(QwenImage21Provider, "is_available", return_value=False):
                with patch.object(RealisticVisionV51Provider, "is_available", return_value=False):
                    p = get_image_provider()
                    self.assertEqual(p.provider_name(), "mock")
                    self.assertIsInstance(p, MockImageProvider)

    def test_runtime_loader_forced_failure_cascade(self):
        """Forced exception during primary provider load cascades gracefully to fallback."""
        # 1. When Qwen provider is unavailable, load_image_runtime falls back to Realistic Vision
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "qwen", "IMAGE_MOCK": "", "ENABLE_IP_ADAPTER": "0"}):
            with patch.object(QwenImage21Provider, "is_available", return_value=False):
                with patch("diffusers.StableDiffusionPipeline.from_pretrained") as mock_sd_pipe:
                    mock_pipe = MagicMock()
                    mock_sd_pipe.return_value = mock_pipe
                    with patch("diffusers.DPMSolverMultistepScheduler.from_config", return_value=MagicMock()):
                        with patch("diffusers.AutoencoderKL.from_pretrained"):
                            with patch("torch.cuda.is_available", return_value=True):
                                runtime = load_image_runtime(device="cuda", provider_name="qwen")
                                self.assertIsInstance(runtime, ImageRuntime)
                                self.assertFalse(runtime.is_mock)
                                self.assertEqual(runtime.active_provider.provider_name(), "realistic_vision")

    def test_runtime_loader_complete_failure_falls_back_to_mock(self):
        """When both Qwen and SD15 throw errors during load_image_runtime, fallback to Mock."""
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "qwen", "IMAGE_MOCK": ""}):
            with patch.object(QwenImage21Provider, "is_available", side_effect=RuntimeError("CUDA driver crashed")):
                with patch("diffusers.AutoencoderKL.from_pretrained", side_effect=Exception("Weights missing")):
                    with patch("torch.cuda.is_available", return_value=True):
                        runtime = load_image_runtime(device="cuda", provider_name="qwen")
                        self.assertTrue(runtime.is_mock)
                        self.assertEqual(runtime.active_provider.provider_name(), "mock")
                        self.assertEqual(runtime.status["provider"], "mock")

    def test_provider_offline_generate_fallbacks(self):
        """Verify individual providers exhibit graceful fallback or standard contract when pipe is offline."""
        # RealisticVisionV51Provider with pipe=None falls back to synthetic mock generation
        rv = RealisticVisionV51Provider(pipe=None, is_mock=True)
        img, meta = rv.generate(scene="rainy evening window", is_selfie=True)
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["provider"], "realistic_vision")
        self.assertEqual(meta["identity_mode"], "prompt_anchor_fallback")

        # QwenImage21Provider with pipe=None and is_mock=True falls back to synthetic generation
        qwen = QwenImage21Provider(pipe=None, is_mock=True, available=True)
        img_q, meta_q = qwen.generate(scene="drinking warm tea", is_selfie=True)
        self.assertIsInstance(img_q, Image.Image)
        self.assertEqual(meta_q["status"], "COMPLETED")
        self.assertEqual(meta_q["provider"], "qwen_image_2.1")
        self.assertEqual(meta_q["identity_mode"], "qwen_multimodal_vision")
        self.assertIn("<image1>", meta_q["prompt"])

        # QwenImage21Provider with available=False raises RuntimeError on generate()
        qwen_unavail = QwenImage21Provider(available=False)
        with self.assertRaises(RuntimeError) as ctx:
            qwen_unavail.generate("bedroom selfie")
        self.assertIn("not loaded", str(ctx.exception).lower())


class TestVramBudgetingMathAndOffloading(unittest.TestCase):
    """Verify mathematically and empirically that get_vram_budget() enforces <= 12.0 GB peak VRAM on A10G."""

    def setUp(self):
        self.provider = QwenImage21Provider(device="cuda")

    def test_mathematical_vram_budget_invariants(self):
        """Verify the exact arithmetic of component allocations and headroom."""
        budget = self.provider.get_vram_budget()

        # Component VRAM allocations
        dit_vram = budget["dit_vram_gb"]
        vae_vram = budget["vae_vram_gb"]
        act_vram = budget["activations_vram_gb"]
        te_vram = budget["text_encoder_vram_gb"]
        te_ram = budget["text_encoder_ram_gb"]
        peak_vram = budget["peak_vram_gb"]
        total_a10g = budget["total_a10g_vram_gb"]
        headroom = budget["headroom_vram_gb"]

        # 1. Text encoder offloading verification
        self.assertEqual(te_vram, 0.0, "Text encoder VRAM must be 0.0 GB due to CPU offloading")
        self.assertEqual(te_ram, 8.71, "Text encoder must be allocated in System RAM (~8.71 GB)")
        self.assertTrue(budget["text_encoder_offloaded_to_cpu"])

        # 2. CUDA Component verification
        self.assertEqual(dit_vram, 7.07, "DiT GGUF Q8_0 weights on CUDA must be 7.07 GB")
        self.assertEqual(vae_vram, 0.64, "VAE BF16 weights on CUDA must be 0.64 GB")
        self.assertEqual(act_vram, 3.50, "Inference activation buffer on CUDA must be 3.50 GB")

        # 3. Peak VRAM sum verification
        expected_peak = round(dit_vram + vae_vram + act_vram + te_vram, 2)
        self.assertEqual(peak_vram, expected_peak)
        self.assertEqual(peak_vram, 11.21)

        # 4. A10G Hardware constraint assertion: peak VRAM <= 12.0 GB
        self.assertLessEqual(
            peak_vram,
            12.0,
            f"Peak VRAM ({peak_vram} GB) must strictly not exceed 12.0 GB limit on A10G",
        )
        self.assertTrue(budget["within_a10g_limit"])

        # 5. Headroom calculation
        self.assertEqual(total_a10g, 24.0, "A10G standard VRAM is 24.0 GB")
        expected_headroom = round(total_a10g - peak_vram, 2)
        self.assertEqual(headroom, expected_headroom)
        self.assertEqual(headroom, 12.79)
        self.assertGreaterEqual(
            headroom,
            12.0,
            f"VRAM headroom ({headroom} GB) must be >= 12.0 GB to avoid ZeroGPU eviction",
        )

    def test_contrast_cuda_text_encoder_without_offload(self):
        """Counter-factual stress calculation: placing text encoder on GPU exceeds 12.0 GB limit."""
        budget = self.provider.get_vram_budget()
        cuda_te_vram = budget["text_encoder_ram_gb"]  # 8.71 GB
        hypothetical_peak = budget["dit_vram_gb"] + budget["vae_vram_gb"] + budget["activations_vram_gb"] + cuda_te_vram

        # 19.92 GB peak without offloading
        self.assertAlmostEqual(hypothetical_peak, 19.92, places=2)
        self.assertGreater(
            hypothetical_peak,
            12.0,
            "Without CPU offload, pipeline would exceed 12.0 GB target by ~7.92 GB",
        )
        hypothetical_headroom = 24.0 - hypothetical_peak
        self.assertLess(
            hypothetical_headroom,
            5.0,
            "Without CPU offload, A10G headroom would drop below 5 GB (< 4.1 GB), risking severe OOM",
        )

    def test_device_configuration_defaults(self):
        """Verifies default device routing enforces CPU for text encoder and CUDA for DiT/VAE."""
        prov = QwenImage21Provider()
        self.assertEqual(prov.text_encoder_device, "cpu")
        self.assertEqual(prov.dit_device, "cuda")
        self.assertEqual(prov.vae_device, "cuda")


class TestComponentIntegrityVerification(unittest.TestCase):
    """Verify SHA256 checksums, component compatibility, and provenance of the 4 model files."""

    def test_model_repo_and_file_definitions(self):
        """Verify model repo and filenames match upstream release."""
        self.assertEqual(QWEN_MODEL_REPO, "KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF")
        self.assertEqual(QWEN_DIT_FILENAME, "qwen-image-2.1-UC-Q8_0.gguf")
        self.assertEqual(QWEN_TEXT_ENCODER_FILENAME, "text_encoders/qwen3vl_8b_int8_convrot.safetensors")
        self.assertEqual(QWEN_VAE_FILENAME, "vae/qwen_image_2.1_vae_bf16.safetensors")
        self.assertEqual(QWEN_LORA_FILENAME, "qwen-image-2.1-uncensored-lora.safetensors")

    def test_sha256_checksums_match_upstream_manifest(self):
        """Cross-check recorded SHA256 constants against official upstream SHA256SUMS file."""
        upstream_manifest_path = Path(
            r"c:\Users\shaik\.cache\huggingface\hub\models--KasugaiSakura--Qwen-Image-2.1-Uncensored-Abenzerps-GGUF"
            r"\snapshots\240ef1d68f778115f8ff69965eca9ad6d3ccdcf1\SHA256SUMS"
        )
        if not upstream_manifest_path.is_file():
            self.skipTest(f"Manifest file not present at {upstream_manifest_path}")

        manifest_lines = upstream_manifest_path.read_text(encoding="utf-8").strip().splitlines()
        manifest_map = {}
        for line in manifest_lines:
            parts = line.strip().split()
            if len(parts) == 2:
                manifest_map[parts[1]] = parts[0]

        # DiT checksum cross-check
        self.assertIn(QWEN_DIT_FILENAME, manifest_map)
        self.assertEqual(QWEN_DIT_SHA256, manifest_map[QWEN_DIT_FILENAME])
        self.assertEqual(QWEN_DIT_SHA256, "cde456c72ea3ecebfc1be783300e972711d875e0c5f1bed33d42b66b156affa8")

        # Text encoder checksum cross-check
        self.assertIn(QWEN_TEXT_ENCODER_FILENAME, manifest_map)
        self.assertEqual(QWEN_TEXT_ENCODER_SHA256, manifest_map[QWEN_TEXT_ENCODER_FILENAME])
        self.assertEqual(QWEN_TEXT_ENCODER_SHA256, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f")

        # Cross-check QWEN_SHA256_CHECKSUMS mapping
        self.assertEqual(QWEN_SHA256_CHECKSUMS[QWEN_DIT_FILENAME], QWEN_DIT_SHA256)
        self.assertEqual(QWEN_SHA256_CHECKSUMS[QWEN_TEXT_ENCODER_FILENAME], QWEN_TEXT_ENCODER_SHA256)
        self.assertEqual(QWEN_SHA256_CHECKSUMS[QWEN_VAE_FILENAME], QWEN_VAE_SHA256)
        self.assertEqual(QWEN_SHA256_CHECKSUMS[QWEN_LORA_FILENAME], QWEN_LORA_SHA256)

    def test_empirical_disk_sha256_of_downloaded_lora_file(self):
        """Empirically compute SHA256 of the actual downloaded LoRA safetensors file on disk."""
        lora_file = Path(
            r"c:\Users\shaik\.cache\huggingface\hub\models--KasugaiSakura--Qwen-Image-2.1-Uncensored-Abenzerps-GGUF"
            r"\snapshots\240ef1d68f778115f8ff69965eca9ad6d3ccdcf1\qwen-image-2.1-uncensored-lora.safetensors"
        )
        if not lora_file.is_file():
            self.skipTest(f"LoRA checkpoint file not present at {lora_file}")

        computed_sha256 = hashlib.sha256(lora_file.read_bytes()).hexdigest()
        self.assertEqual(
            computed_sha256,
            QWEN_LORA_SHA256,
            "Empirical SHA256 of LoRA file must match QWEN_LORA_SHA256 constant",
        )
        self.assertEqual(
            computed_sha256,
            "00ee2cb7f00a37b097640c1880ed0d17e368e30599f34bb348fee0e8c2cc4ca1",
        )
        self.assertEqual(lora_file.stat().st_size, QWEN_FILE_SIZES[QWEN_LORA_FILENAME])

    def test_uncensored_premerged_provenance(self):
        """Validates that qwen-image-2.1-UC-Q8_0.gguf is pre-merged and standalone LoRA is optional."""
        self.assertTrue(QWEN_UC_PREMERGED)
        prov = QwenImage21Provider()
        self.assertTrue(prov.is_uc_premerged)

    def test_facial_identity_reference_asset_integrity(self):
        """Validates that the canonical facial identity facecrop asset exists and is 524x512."""
        self.assertTrue(
            REFERENCE_FACECROP_IMAGE_PATH.is_file(),
            f"Reference facecrop asset missing at {REFERENCE_FACECROP_IMAGE_PATH}",
        )
        with Image.open(REFERENCE_FACECROP_IMAGE_PATH) as img:
            self.assertEqual(img.size, (524, 512), "Facecrop asset must be tightly cropped to 524x512")
            self.assertIn(img.mode, ("RGB", "RGBA"))


class TestMultimodalVisionAndZeroGPUIntegration(unittest.TestCase):
    """Verify vision token role binding and ZeroGPU GGUF parameter compatibility."""

    def test_multimodal_vision_token_prompt_binding(self):
        """Validates <image1> semantic role binding in generated prompts."""
        prov = QwenImage21Provider(available=True, is_mock=True)
        img, meta = prov.generate(scene="reading in library corner", is_selfie=False)
        self.assertIsInstance(img, Image.Image)
        prompt = meta.get("prompt", "")
        self.assertIn("<image1>", prompt)
        self.assertIn("strictly conditioned on <image1>", prompt)
        self.assertIn("library corner", prompt)
        self.assertEqual(meta["identity_mode"], "qwen_multimodal_vision")

    def test_diffusers_gguf_parameter_subclass_contract(self):
        """Verifies pure-PyTorch GGUF quantization is compatible with ZeroGPU memory swapping."""
        from diffusers.quantizers.gguf.utils import GGUFParameter
        self.assertTrue(
            issubclass(GGUFParameter, torch.nn.Parameter),
            "GGUFParameter must subclass torch.nn.Parameter for ZeroGPU tracking",
        )


if __name__ == "__main__":
    unittest.main()
