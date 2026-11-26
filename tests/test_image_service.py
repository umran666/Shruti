"""Unit tests for the modular image generation service."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from image_service import (
    DEFAULT_TIMEOUT,
    IMAGE_MODEL_ID,
    MOSS_MODEL_ID,
    QWEN_MODEL_REPO,
    SHRUTI_IDENTITY_ANCHOR,
    ImageConfig,
    ImageService,
    build_prompt,
)


class TestImageService(unittest.TestCase):
    def test_default_config_loading(self):
        self.assertFalse(ImageConfig().fallback_enabled)
        with patch.dict(os.environ, {}, clear=True):
            config = ImageConfig.from_env()
            self.assertEqual(config.provider, "moss")
            self.assertEqual(config.model_id, MOSS_MODEL_ID)
            self.assertFalse(config.fallback_enabled)
            self.assertEqual(config.timeout, DEFAULT_TIMEOUT)

        with patch.dict(os.environ, {"IMAGE_FALLBACK_ENABLED": "true"}, clear=True):
            opt_in_config = ImageConfig.from_env()
            self.assertTrue(opt_in_config.fallback_enabled)

    def test_provider_model_id_resolution(self):
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "moss"}, clear=True):
            self.assertEqual(ImageConfig.from_env().model_id, MOSS_MODEL_ID)
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "qwen"}, clear=True):
            self.assertEqual(ImageConfig.from_env().model_id, QWEN_MODEL_REPO)
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "sd15"}, clear=True):
            self.assertEqual(ImageConfig.from_env().model_id, IMAGE_MODEL_ID)

    def test_env_overrides(self):
        env = {
            "IMAGE_PROVIDER": "flux_klein",
            "HF_TOKEN": "test_hf_token_123",
            "IMAGE_MODEL_ID": "black-forest-labs/FLUX.1-schnell",
            "IMAGE_FALLBACK_ENABLED": "false",
        }
        with patch.dict(os.environ, env, clear=True):
            config = ImageConfig.from_env()
            self.assertEqual(config.provider, "flux_klein")
            self.assertEqual(config.api_key, "test_hf_token_123")
            self.assertEqual(config.model_id, "black-forest-labs/FLUX.1-schnell")
            self.assertFalse(config.fallback_enabled)

    def test_build_prompt_empty_and_context(self):
        empty_prompt = build_prompt("")
        self.assertIn(SHRUTI_IDENTITY_ANCHOR, empty_prompt)
        self.assertIn("casual attire", empty_prompt)

        scene_prompt = build_prompt("drinking coffee in a cafe on a rainy afternoon")
        self.assertIn(SHRUTI_IDENTITY_ANCHOR, scene_prompt)
        self.assertIn("drinking coffee in a cafe", scene_prompt)

    def test_service_status(self):
        config = ImageConfig(provider="realistic_vision", api_key="secret", fallback_enabled=True)
        service = ImageService(config)
        status = service.status
        self.assertEqual(status["provider"], "realistic_vision")
        self.assertTrue(status["has_api_key"])
        self.assertTrue(status["fallback_enabled"])

    def test_cloud_fallback_generation(self):
        config = ImageConfig(provider="realistic_vision", api_key="", fallback_enabled=True)
        service = ImageService(config)
        # Mock runtime as None to test fallback
        service.runtime = None
        with patch.dict(os.environ, {"IMAGE_PROVIDER": "custom"}, clear=True):
            service.config.provider = "custom"
            result = service.generate("sipping chai at sunset", user_name="Alex")

        self.assertIn("url", result)
        self.assertTrue(result["url"].startswith("https://image.pollinations.ai/prompt/"))
        self.assertEqual(result["provider"], "cloud_fallback")
        self.assertIn("Alex", result["caption"])

    def test_hf_inference_generation(self):
        config = ImageConfig(
            provider="flux_klein",
            api_key="valid_token",
            model_id="black-forest-labs/FLUX.1-schnell",
            fallback_enabled=False,
        )
        service = ImageService(config)

        mock_resp = MagicMock()
        mock_resp.headers = {"Content-Type": "image/jpeg"}
        mock_resp.read.return_value = b"\xff\xd8\xff\xe0FAKE_JPEG_BYTES"
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = service.generate("smiling warmly in a cozy sweater", user_name="Alex", session_id="test_sess")
            self.assertTrue(result["url"].startswith("/api/image/view/"))
            self.assertEqual(result["provider"], "hf_inference")
            self.assertEqual(result["model"], "black-forest-labs/FLUX.1-schnell")

    def test_custom_endpoint_generation(self):
        config = ImageConfig(
            provider="custom",
            api_url="https://custom-api.example.com/v1/images",
            api_key="custom_key",
            model_id="custom-model",
            fallback_enabled=False,
        )
        service = ImageService(config)

        mock_resp = MagicMock()
        mock_resp.read.return_value = (
            b'{"data": [{"url": "https://cdn.example.com/generated_photo.jpg"}]}'
        )
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = service.generate("walking through park")
            self.assertEqual(result["url"], "https://cdn.example.com/generated_photo.jpg")
            self.assertEqual(result["provider"], "custom_api")

    def test_failure_without_fallback_raises_error(self):
        config = ImageConfig(
            provider="custom",
            api_url="https://custom-api.example.com/v1/images",
            fallback_enabled=False,
        )
        service = ImageService(config)

        with patch("urllib.request.urlopen", side_effect=RuntimeError("Network down")):
            with self.assertRaises(RuntimeError):
                service.generate("a sunny day")


if __name__ == "__main__":
    unittest.main()
