"""Unit tests for LustifySDXLProvider (kkkkk26/lustify_v9), SDXL loading, and prompt formatting."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from image_backend import (
    LUSTIFY_MODEL_ID,
    ImageRuntime,
    LustifySDXLProvider,
    RealisticVisionV51Provider,
    build_lustify_prompt,
    enrich_scene_prompt,
    get_image_provider,
    load_image_runtime,
    parse_structured_scene,
)
from image_service import ImageConfig


class TestLustifySDXLProvider(unittest.TestCase):
    def test_provider_registration_and_env_default(self):
        self.assertEqual(LUSTIFY_MODEL_ID, "kkkkk26/lustify_v9")
        for alias in ("lustify", "lustify_v9", "sdxl", "LUSTIFY"):
            p = get_image_provider(alias)
            self.assertIsInstance(p, LustifySDXLProvider)
            self.assertEqual(p.provider_name(), "lustify")
            self.assertEqual(p.model_id, LUSTIFY_MODEL_ID)

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsInstance(get_image_provider(), LustifySDXLProvider)

        with patch.dict(os.environ, {"IMAGE_PROVIDER": "lustify"}, clear=True):
            cfg = ImageConfig.from_env()
            self.assertEqual(cfg.model_id, LUSTIFY_MODEL_ID)

    def test_lustify_prompt_clean_natural_language(self):
        portrait = build_lustify_prompt("wearing a black lace dress", is_selfie=False)
        self.assertIn("wearing a black lace dress", portrait)
        self.assertNotIn(":1.2)", portrait)

        selfie = build_lustify_prompt("cozy bedroom selfie", is_selfie=True)
        self.assertIn("smartphone selfie", selfie)
        self.assertNotIn(":1.2)", selfie)

    def test_undressing_and_explicit_scene_parsing(self):
        undress = parse_structured_scene("take off your dress and send a selfie")
        self.assertEqual(undress.outfit, "nude")
        enriched_undress, _ = enrich_scene_prompt("take off your dress and send a selfie", is_selfie=True)
        self.assertIn("nude", enriched_undress)
        self.assertNotIn("gown", enriched_undress)

        topless = parse_structured_scene("take off your bra")
        self.assertEqual(topless.outfit, "topless")

        residual_only = parse_structured_scene("show me your boobs")
        self.assertEqual(residual_only.residual_attributes, "boobs")

    def test_mock_sdxl_pipe_execution_no_ip_adapter(self):
        mock_pipe = MagicMock()
        dummy_out = MagicMock()
        dummy_out.images = [Image.new("RGB", (832, 1216), color=(180, 120, 140))]
        mock_pipe.return_value = dummy_out

        provider = LustifySDXLProvider(pipe=mock_pipe, device="cpu", is_mock=False)
        runtime = ImageRuntime(pipe=mock_pipe, device="cpu", is_mock=False, provider=provider)
        res = runtime.generate(scene="black lace lingerie in bedroom", is_selfie=True, seed=123)

        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["provider"], "lustify")
        self.assertEqual(res["model"], LUSTIFY_MODEL_ID)
        self.assertEqual(res["width"], 832)
        self.assertEqual(res["height"], 1216)
        self.assertEqual(res["identity_mode"], "prompt_anchor_fallback")

        call_kwargs = mock_pipe.call_args.kwargs
        self.assertEqual(call_kwargs["width"], 832)
        self.assertEqual(call_kwargs["height"], 1216)
        self.assertEqual(call_kwargs["num_inference_steps"], 28)
        self.assertEqual(call_kwargs["guidance_scale"], 5.0)
        self.assertNotIn("ip_adapter_image", call_kwargs)

    def test_load_image_runtime_lustify_uses_sdxl_pipeline_without_ip_adapter(self):
        mock_diffusers = MagicMock()
        mock_pipe = MagicMock()
        mock_pipe.scheduler.config = {}
        mock_diffusers.StableDiffusionXLPipeline.from_pretrained.return_value = mock_pipe
        mock_diffusers.DPMSolverMultistepScheduler.from_config.return_value = MagicMock()

        with patch.dict(sys.modules, {"diffusers": mock_diffusers}):
            with patch.dict(os.environ, {"IMAGE_MOCK": "0"}, clear=True):
                with patch("torch.cuda.is_available", return_value=True):
                    runtime = load_image_runtime(device="cuda")

        self.assertIsInstance(runtime.active_provider, LustifySDXLProvider)
        self.assertFalse(runtime.ip_adapter_loaded)
        mock_diffusers.StableDiffusionXLPipeline.from_pretrained.assert_called_once_with(
            LUSTIFY_MODEL_ID,
            torch_dtype=unittest.mock.ANY,
            use_safetensors=True,
        )
        mock_pipe.load_ip_adapter.assert_not_called()

    def test_load_image_runtime_falls_back_to_realistic_vision_when_lustify_fails(self):
        mock_diffusers = MagicMock()
        mock_rv_pipe = MagicMock()
        mock_rv_pipe.scheduler.config = {}
        mock_diffusers.StableDiffusionXLPipeline.from_pretrained.side_effect = RuntimeError("SDXL hub error")
        mock_diffusers.StableDiffusionPipeline.from_pretrained.return_value = mock_rv_pipe
        mock_diffusers.AutoencoderKL.from_pretrained.return_value = MagicMock()
        mock_diffusers.DPMSolverMultistepScheduler.from_config.return_value = MagicMock()

        with patch.dict(sys.modules, {"diffusers": mock_diffusers}):
            with patch.dict(os.environ, {"IMAGE_MOCK": "0", "ENABLE_IP_ADAPTER": "false"}, clear=True):
                with patch("torch.cuda.is_available", return_value=True):
                    runtime = load_image_runtime(device="cuda", provider_name="lustify")

        self.assertIsInstance(runtime.active_provider, RealisticVisionV51Provider)


if __name__ == "__main__":
    unittest.main()
