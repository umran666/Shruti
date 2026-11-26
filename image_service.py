"""Modular, configurable image generation service for Shruti companion photos.

Supports:
- Local OpenMOSS-Team/MOSS-Image-SFT (MOSSImageProvider) and fallback Diffusers providers via ImageRuntime.
- Private ephemeral static file storage with cryptographic capability-token authorization.
- Session-scoped request-ID idempotency (allowing intentional regeneration).
"""

import base64
import json
import logging
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_backend import (
    DEFAULT_NEGATIVE_PROMPT,
    IMAGE_MODEL_ID,
    MOSS_MODEL_ID,
    PRIVATE_GENERATED_DIR,
    QWEN_MODEL_REPO,
    SHRUTI_CANONICAL_PROMPT,
    CanonicalPhotoRequest,
    ImageGenerationProvider,
    ImageJobState,
    ImageRuntime,
    MockImageProvider,
    MOSSImageProvider,
    QwenImage21Provider,
    RealisticVisionV51Provider,
    ensure_storage_dirs,
    get_image_provider,
    load_image_runtime,
    verify_image_output,
)

LOGGER = logging.getLogger("image_service")
REFERENCE_FACECROP_PATH = Path(__file__).resolve().parent / "static" / "shruti_identity_facecrop.png"
CANONICAL_REFERENCE_PATH = Path(__file__).resolve().parent / "static" / "shruti_identity.png"
FALLBACK_REFERENCE_PATH = Path(__file__).resolve().parent / "static" / "Shruti.jpeg"
SHRUTI_IDENTITY_ANCHOR = SHRUTI_CANONICAL_PROMPT
NEGATIVE_PROMPT_DEFAULT = DEFAULT_NEGATIVE_PROMPT
DEFAULT_TIMEOUT = 25  # seconds

__all__ = [
    "CanonicalPhotoRequest",
    "DEFAULT_TIMEOUT",
    "IMAGE_MODEL_ID",
    "MOSS_MODEL_ID",
    "ImageJobState",
    "NEGATIVE_PROMPT_DEFAULT",
    "SHRUTI_IDENTITY_ANCHOR",
    "ImageConfig",
    "ImageGenerationProvider",
    "ImageRuntime",
    "ImageService",
    "MOSSImageProvider",
    "MockImageProvider",
    "QwenImage21Provider",
    "RealisticVisionV51Provider",
    "build_prompt",
    "get_image_provider",
    "load_image_runtime",
    "verify_image_output",
]


@dataclass
class ImageConfig:
    provider: str = "moss"  # moss | moss_image_sft | sd15 | realistic_vision | qwen | mock | flux_klein | z_image_turbo | custom
    api_key: str = ""
    api_url: str = ""
    model_id: str = MOSS_MODEL_ID
    fallback_enabled: bool = False
    timeout: int = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls) -> "ImageConfig":
        provider = os.environ.get("IMAGE_PROVIDER", "moss").strip().lower()
        api_key = (
            os.environ.get("IMAGE_API_KEY")
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HF_INFERENCE_TOKEN")
            or ""
        ).strip()
        api_url = os.environ.get("IMAGE_API_URL", "").strip()
        model_id = os.environ.get("IMAGE_MODEL_ID", "").strip()

        if not model_id:
            if provider in ("moss", "moss_image_sft", "moss-image-sft", "moss_image", "moss_sft"):
                model_id = MOSS_MODEL_ID
            elif provider in ("sd15", "realistic_vision", "realistic_vision_v51"):
                model_id = IMAGE_MODEL_ID
            elif provider in ("qwen", "qwen_image_2.1"):
                model_id = QWEN_MODEL_REPO
            elif provider in ("mock", "mock_runtime"):
                model_id = "mock_synthetic_generator"
            elif provider == "flux_klein":
                model_id = "black-forest-labs/FLUX.1-schnell"
            elif provider == "z_image_turbo":
                model_id = "stabilityai/sdxl-turbo"
            else:
                model_id = IMAGE_MODEL_ID

        fallback_str = os.environ.get("IMAGE_FALLBACK_ENABLED", "false").strip().lower()
        fallback_enabled = fallback_str in ("1", "true", "yes")

        return cls(
            provider=provider,
            api_key=api_key,
            api_url=api_url,
            model_id=model_id,
            fallback_enabled=fallback_enabled,
        )


def build_prompt(user_or_scene_context: str = "", is_selfie: bool = True) -> str:
    """Combine Shruti's canonical appearance with contextual scene details."""
    clean_scene = re.sub(r"[^\w\s,.-]", " ", user_or_scene_context).strip()
    clean_scene = " ".join(clean_scene.split())

    if not clean_scene:
        return f"{SHRUTI_IDENTITY_ANCHOR}, cozy warm indoor ambient lighting, casual attire"

    if is_selfie:
        return (
            f"{SHRUTI_IDENTITY_ANCHOR}, close-up candid smartphone selfie, "
            f"sweet natural eye contact with camera, cozy ambient lighting, authentic 35mm photo, {clean_scene}"
        )

    return (
        f"{SHRUTI_IDENTITY_ANCHOR}, {clean_scene}, "
        f"preserving facial identity of reference Shruti.jpeg, candid photograph, authentic natural lighting"
    )


class ImageService:
    def __init__(self, config: ImageConfig | None = None, runtime: ImageRuntime | None = None):
        self.config = config or ImageConfig.from_env()
        self.runtime = runtime
        self._cache: dict[str, dict[str, Any]] = {}
        self._image_registry: dict[str, dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        self.call_count = 0
        ensure_storage_dirs()

    @property
    def status(self) -> dict[str, Any]:
        runtime_status = self.runtime.status if self.runtime is not None else {}
        return {
            "provider": self.config.provider,
            "model_id": self.config.model_id,
            "has_api_key": bool(self.config.api_key),
            "fallback_enabled": self.config.fallback_enabled,
            "reference_image_available": REFERENCE_FACECROP_PATH.is_file() or CANONICAL_REFERENCE_PATH.is_file(),
            "cached_images": len(self._cache),
            "local_runtime_active": self.runtime is not None,
            **runtime_status,
        }

    def get_authorized_image(self, image_id: str, token: str) -> tuple[Path | None, str]:
        """Forward capability-token authorization lookup to runtime or local registry."""
        if self.runtime is not None and hasattr(self.runtime, "get_authorized_image"):
            return self.runtime.get_authorized_image(image_id, token)

        clean_id = image_id.strip()
        clean_tok = token.strip()
        if not clean_id or not clean_tok:
            return None, "unauthorized"

        with self._cache_lock:
            meta = self._image_registry.get(clean_id)
            if not meta:
                return None, "unauthorized"
            expected_token = meta.get("token", "")
            if not expected_token or not secrets.compare_digest(expected_token, clean_tok):
                return None, "unauthorized"
            path = Path(meta["file_path"])
            if not path.is_file():
                return None, "expired"
            return path, "ok"

    def generate(
        self,
        scene: str = "",
        user_name: str = "",
        request_id: str = "",
        session_id: str = "",
        *,
        negative_prompt: str = NEGATIVE_PROMPT_DEFAULT,
        is_selfie: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate an image using session-isolated request-ID idempotency and capability-token protection."""
        req_id = request_id.strip() if request_id.strip() else uuid.uuid4().hex
        sess_id = session_id.strip() or "default"
        cache_key = f"{sess_id}:{req_id}"

        with self._cache_lock:
            if cache_key in self._cache:
                LOGGER.info("Returning cached image result for key: %s", cache_key)
                return dict(self._cache[cache_key])
            self.call_count += 1

        full_prompt = build_prompt(scene, is_selfie=is_selfie)
        caption = self._build_caption(scene, user_name)

        def _store_and_return(res: dict[str, Any]) -> dict[str, Any]:
            res["caption"] = caption
            res["request_id"] = req_id
            res["session_id"] = sess_id
            if "identity_mode" not in res:
                res["identity_mode"] = "prompt_anchor_fallback"
                res["drift_disclosure"] = "Using text prompt anchor. Slight facial variance may occur across different scenes."
            with self._cache_lock:
                if len(self._cache) >= 256:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[cache_key] = res
            return res

        # 1. Custom HTTP endpoint (if explicitly configured)
        if self.config.api_url:
            try:
                result = self._generate_custom(full_prompt, negative_prompt, sess_id)
                return _store_and_return(result)
            except Exception as exc:
                LOGGER.warning("Custom image API failed: %s", exc)
                if not self.config.fallback_enabled:
                    raise

        # 2. Hugging Face Inference API (if API key / HF token is present)
        if self.config.api_key and self.config.provider in (
            "flux_klein",
            "z_image_turbo",
        ):
            try:
                result = self._generate_hf(full_prompt, negative_prompt, sess_id)
                return _store_and_return(result)
            except Exception as exc:
                LOGGER.warning("HF Inference API failed: %s", exc)
                if not self.config.fallback_enabled:
                    raise

        # 3. Local Diffusers ImageRuntime (MOSS-Image-SFT, Qwen-Image-2.1, or Realistic Vision V5.1)
        if self.config.provider in (
            "moss",
            "moss_image_sft",
            "moss-image-sft",
            "moss_image",
            "moss_sft",
            "realistic_vision",
            "sd15",
            "qwen",
            "qwen_image_2.1",
            "auto",
            "mock",
            "mock_runtime",
        ):
            if self.runtime is None:
                try:
                    self.runtime = load_image_runtime(device="cuda", provider_name=self.config.provider)
                except Exception as exc:
                    LOGGER.warning("Could not initialize local ImageRuntime: %s", exc)
            if self.runtime is not None:
                result = self.runtime.generate(
                    scene=scene,
                    user_name=user_name,
                    request_id=req_id,
                    session_id=sess_id,
                    negative_prompt=negative_prompt,
                    is_selfie=is_selfie,
                    **kwargs,
                )
                return _store_and_return(result)

        # 4. Resilient Cloud Fallback (zero-config, high availability)
        if self.config.fallback_enabled:
            result = self._generate_cloud_fallback(full_prompt, sess_id)
            return _store_and_return(result)

        raise RuntimeError("Image generation failed and fallback is disabled.")

    def _build_caption(self, scene: str, user_name: str) -> str:
        clean = scene.strip()
        name = user_name.strip() or "you"
        if not clean:
            return f"A little selfie for {name} 💕"
        return f"Just thinking of {name}... here's a photo! 📸✨"

    def _save_private_image_bytes(self, data: bytes, session_id: str, suffix: str = ".webp") -> tuple[str, str]:
        """Save raw image bytes into private storage and register session authorization."""
        ensure_storage_dirs()
        image_id = uuid.uuid4().hex
        capability_token = secrets.token_urlsafe(32)
        filename = f"{image_id}{suffix}"
        target_path = PRIVATE_GENERATED_DIR / filename
        target_path.write_bytes(data)

        with self._cache_lock:
            self._image_registry[image_id] = {
                "image_id": image_id,
                "session_id": session_id,
                "token": capability_token,
                "file_path": str(target_path),
                "created_at": time.time(),
            }

        private_url = f"/api/image/view/{image_id}?token={capability_token}"
        return image_id, private_url

    def _token_for_private_image(self, image_id: str, private_url: str) -> str:
        """Resolve capability token for a saved private image without breaking 2-tuple helper callers."""
        with self._cache_lock:
            meta = self._image_registry.get(image_id)
            if meta and meta.get("token"):
                return str(meta["token"])
        parsed_query = urllib.parse.parse_qs(urllib.parse.urlsplit(private_url).query)
        tokens = parsed_query.get("token")
        return str(tokens[0]) if tokens else ""

    def _generate_hf(self, prompt: str, negative_prompt: str, session_id: str) -> dict[str, Any]:
        """Query Hugging Face Inference API with model and token."""
        url = f"https://api-inference.huggingface.co/models/{self.config.model_id}"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Shruti-Soft-Chat/2.0",
        }
        payload = {
            "inputs": prompt,
            "parameters": {
                "negative_prompt": negative_prompt,
                "guidance_scale": 6.0,
                "num_inference_steps": 20,
            },
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            data = resp.read()

            if "image" in content_type:
                img_id, priv_url = self._save_private_image_bytes(
                    data, session_id, suffix=".webp" if "webp" in content_type else ".jpg"
                )
                return {
                    "image_id": img_id,
                    "url": priv_url,
                    "token": self._token_for_private_image(img_id, priv_url),
                    "provider": "hf_inference",
                    "model": self.config.model_id,
                }
            parsed = json.loads(data.decode("utf-8"))
            if isinstance(parsed, dict) and "image" in parsed:
                img_data = parsed["image"]
                if img_data.startswith("data:image"):
                    b64 = img_data.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64)
                    img_id, priv_url = self._save_private_image_bytes(raw_bytes, session_id, suffix=".webp")
                    return {
                        "image_id": img_id,
                        "url": priv_url,
                        "token": self._token_for_private_image(img_id, priv_url),
                        "provider": "hf_inference",
                        "model": self.config.model_id,
                    }
                return {"url": img_data, "provider": "hf_inference", "model": self.config.model_id}

            raise ValueError(f"Unexpected response from HF Inference: {content_type}")

    def _generate_custom(self, prompt: str, negative_prompt: str, session_id: str) -> dict[str, Any]:
        """Query custom OpenAI-compatible or REST image generation endpoint."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Shruti-Soft-Chat/2.0",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "prompt": prompt,
            "model": self.config.model_id,
            "n": 1,
            "size": "512x768",
            "response_format": "b64_json",
        }

        req = urllib.request.Request(
            self.config.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))

            if "data" in data and len(data["data"]) > 0:
                item = data["data"][0]
                if "b64_json" in item:
                    raw_bytes = base64.b64decode(item["b64_json"])
                    img_id, priv_url = self._save_private_image_bytes(raw_bytes, session_id, suffix=".webp")
                    return {
                        "image_id": img_id,
                        "url": priv_url,
                        "token": self._token_for_private_image(img_id, priv_url),
                        "provider": "custom_api",
                        "model": self.config.model_id,
                    }
                if "url" in item:
                    return {
                        "url": item["url"],
                        "provider": "custom_api",
                        "model": self.config.model_id,
                    }

            if "image" in data:
                return {
                    "url": data["image"],
                    "provider": "custom_api",
                    "model": self.config.model_id,
                }

            raise ValueError("Unrecognized response format from custom image endpoint.")

    def _generate_cloud_fallback(self, prompt: str, session_id: str) -> dict[str, Any]:
        """Free, zero-config high availability cloud image endpoint."""
        safe_prompt = urllib.parse.quote(prompt[:400])
        model_name = "flux" if self.config.provider == "flux_klein" else "turbo"
        fallback_url = (
            f"https://image.pollinations.ai/prompt/{safe_prompt}?"
            f"width=512&height=768&nologo=true&model={model_name}&seed=42"
        )

        return {
            "url": fallback_url,
            "provider": "cloud_fallback",
            "model": f"{self.config.provider}-fallback",
            "identity_mode": "prompt_anchor_fallback",
            "drift_disclosure": "Cloud fallback active. Facial identity estimated via text prompt anchor.",
        }
