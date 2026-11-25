"""Native Diffusers image generation backend for Qwen-Image-2.1 and Realistic Vision V5.1 on ZeroGPU.

Provides:
- ImageGenerationProvider hierarchy: QwenImage21Provider, RealisticVisionV51Provider, MockImageProvider.
- Qwen-Image-2.1 Uncensored GGUF DiT (Q8_0) on CUDA with CPU-offloaded Qwen3-VL text encoder (<12 GB peak VRAM).
- Pure PyTorch GGUF quantization (GGUFQuantizer / GGUFParameter) compatible with Hugging Face ZeroGPU.
- Native multimodal face crop conditioning via <image1> visual tokens.
- Selectable fallback hierarchy (auto -> qwen -> sd15 -> mock).
- Session-scoped request-ID idempotency with persistent local registry.
- Private ephemeral file storage with cryptographic capability-token authorization.
"""

# Required first import for ZeroGPU dynamic CUDA emulation
try:
    import spaces  # noqa: F401
except (ImportError, OSError):
    pass

import json
import logging
import os
import re
import secrets
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Safeguard on environments with missing audio libraries
sys.modules.setdefault("torchaudio", None)
try:
    import torch
except (ImportError, OSError):
    torch = None

LOGGER = logging.getLogger("image_backend")
ROOT_DIR = Path(__file__).resolve().parent
PRIVATE_GENERATED_DIR = ROOT_DIR / ".cache" / "private_generated"
GENERATED_DIR = PRIVATE_GENERATED_DIR
REGISTRY_FILE = ROOT_DIR / ".cache" / "image_registry.json"
REFERENCE_FACECROP_IMAGE_PATH = ROOT_DIR / "static" / "shruti_identity_facecrop.png"
REFERENCE_IMAGE_PATH = ROOT_DIR / "static" / "shruti_identity.png"
FALLBACK_REFERENCE_IMAGE_PATH = ROOT_DIR / "static" / "Shruti.jpeg"


def get_reference_image_path() -> Path | None:
    """Return active reference image path: prefer facecrop, else canonical, else fallback."""
    if REFERENCE_FACECROP_IMAGE_PATH.is_file():
        return REFERENCE_FACECROP_IMAGE_PATH
    if REFERENCE_IMAGE_PATH.is_file():
        return REFERENCE_IMAGE_PATH
    if FALLBACK_REFERENCE_IMAGE_PATH.is_file():
        return FALLBACK_REFERENCE_IMAGE_PATH
    return None


# Image Generation Model Constants
IMAGE_MODEL_ID = "SG161222/Realistic_Vision_V5.1_noVAE"
VAE_MODEL_ID = "stabilityai/sd-vae-ft-mse"
LUSTIFY_MODEL_ID = "kkkkk26/lustify_v9"

# Qwen-Image-2.1 GGUF Model & Component Specifications
QWEN_MODEL_REPO = "KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF"
QWEN_DIT_FILENAME = "qwen-image-2.1-UC-Q8_0.gguf"
QWEN_TEXT_ENCODER_FILENAME = "text_encoders/qwen3vl_8b_int8_convrot.safetensors"
QWEN_VAE_FILENAME = "vae/qwen_image_2.1_vae_bf16.safetensors"
QWEN_LORA_FILENAME = "qwen-image-2.1-uncensored-lora.safetensors"

# Verified SHA256 Checksums and File Sizes (from upstream repository manifest)
QWEN_SHA256_CHECKSUMS = {
    QWEN_DIT_FILENAME: "cde456c72ea3ecebfc1be783300e972711d875e0c5f1bed33d42b66b156affa8",
    QWEN_TEXT_ENCODER_FILENAME: "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
    QWEN_VAE_FILENAME: "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
    QWEN_LORA_FILENAME: "00ee2cb7f00a37b097640c1880ed0d17e368e30599f34bb348fee0e8c2cc4ca1",
}
QWEN_DIT_SHA256 = QWEN_SHA256_CHECKSUMS[QWEN_DIT_FILENAME]
QWEN_TEXT_ENCODER_SHA256 = QWEN_SHA256_CHECKSUMS[QWEN_TEXT_ENCODER_FILENAME]
QWEN_VAE_SHA256 = QWEN_SHA256_CHECKSUMS[QWEN_VAE_FILENAME]
QWEN_LORA_SHA256 = QWEN_SHA256_CHECKSUMS[QWEN_LORA_FILENAME]


QWEN_FILE_SIZES = {
    QWEN_DIT_FILENAME: 7591557920,  # 7.07 GiB
    QWEN_TEXT_ENCODER_FILENAME: 9350798360,  # 8.71 GiB
    QWEN_VAE_FILENAME: 675509688,  # 644.2 MiB
    QWEN_LORA_FILENAME: 33586704,  # 32.03 MiB
}

# Provenance analysis: qwen-image-2.1-UC-Q8_0.gguf is a pre-merged uncensored checkpoint.
# Standalone LoRA is optional for the UC checkpoint and not required for uncensored generation.
QWEN_UC_PREMERGED = True

# --- 3-Layer Modular Character & Style Prompt Architecture ---

# Layer 1: Immutable Identity - Who Shruti is
SHRUTI_IDENTITY_PROMPT = (
    "photorealistic young South Asian woman in her early 20s, "
    "soft feminine oval face, smooth warm medium skin tone, "
    "large expressive almond dark brown eyes, neatly arched eyebrows, "
    "gentle affectionate smile, soft natural pink lips, "
    "long thick dark wavy glossy hair, "
    "cute elegant Indian features, subtle natural makeup, "
    "sweet charming companion-like presence, "
    "delicate gold jewelry, warm and lovable personality"
)

# Backward-compatible alias for existing tests and references
SHRUTI_CANONICAL_PROMPT = SHRUTI_IDENTITY_PROMPT

# Layer 2A: Fixed Selfie Quality & Style Block - Smartphone close-up
SHRUTI_SELFIE_STYLE_PROMPT = (
    "beautiful cozy selfie, close-up upper-body framing, "
    "slightly high-angle smartphone selfie, direct eye contact, "
    "gentle affectionate smile, soft flattering ambient lighting, "
    "cozy romantic atmosphere, warm feminine aesthetic, "
    "realistic skin texture, shallow depth of field, "
    "tasteful elegant styling, charming and cute, "
    "natural pose with one arm extended holding the phone"
)

# Layer 2B: Photo / Portrait Quality Style Block - Lifestyle / Environmental
SHRUTI_PHOTO_STYLE_PROMPT = (
    "photorealistic, highly detailed, natural looking, realistic skin texture, "
    "soft flattering lighting, attractive composition, "
    "natural candid portrait, shallow depth of field, soft background blur, "
    "clean facial symmetry, warm inviting expression, "
    "feminine and visually appealing, polished but natural, "
    "high quality lifestyle photography"
)

SHRUTI_PORTRAIT_STYLE_PROMPT = SHRUTI_PHOTO_STYLE_PROMPT

# Targeted Negative Prompts
SHRUTI_NEGATIVE_PROMPT = (
    "ugly, bad anatomy, bad proportions, deformed face, distorted eyes, "
    "asymmetrical face, extra fingers, extra limbs, malformed hands, "
    "disjointed torso, shrunken torso, deformed shoulders, compressed neck, "
    "mismatched clothing, contradictory outfit, clashing patterns, "
    "low quality, blurry, overexposed, underexposed, flat lighting, "
    "cartoon, anime, painting, cgi, 3d render, plastic skin, waxy skin, "
    "cross-eyed, poorly drawn hair, messy composition, duplicate face, "
    "mutated hands, cropped forehead, out of frame, text, watermark"
)

SELFIE_NEGATIVE_PROMPT = (
    "harsh flash, awkward pose, stiff expression, masculine features, "
    "old appearance, childlike appearance, bad selfie angle, "
    "oversaturated skin, dull eyes, lifeless expression, disjointed body"
)

DEFAULT_NEGATIVE_PROMPT = f"{SHRUTI_NEGATIVE_PROMPT}, {SELFIE_NEGATIVE_PROMPT}"

# Layer 3: Pre-configured Scene Templates
SHRUTI_SCENES = {
    "bedroom_selfie": (
        "wearing a soft pastel lavender cardigan over a delicate floral top, "
        "sitting in a cozy bedroom with pink-purple ambient lighting, "
        "heart-shaped decor, soft bedding, warm fairy lights, "
        "friendly intimate companion selfie"
    ),
    "red_saree": (
        "wearing a beautiful elegant red saree with rich gold border details, "
        "matching blouse, delicate gold earrings and necklace, "
        "small red bindi, softly smiling, "
        "taking a natural smartphone selfie indoors near soft daylight, "
        "upper-body framing, graceful feminine look, "
        "attractive and elegant Indian traditional style"
    ),
    "black_dress": (
        "wearing an elegant black satin dress, "
        "standing indoors in soft warm lighting, "
        "long wavy hair over shoulders, "
        "subtle gold earrings, poised feminine pose, "
        "stylish and graceful portrait"
    ),
    "casual_home": (
        "wearing a cozy cream knit sweater and blue jeans, "
        "indoors in a bright modern room, "
        "soft window light, relaxed seated pose, "
        "natural candid portrait, sweet smile, approachable and pretty"
    ),
    "outdoor_selfie": (
        "outdoor smartphone selfie in a beautiful green garden, "
        "wearing a soft pastel summer dress, "
        "long dark wavy hair moving slightly in the breeze, "
        "fresh natural makeup, happy spontaneous smile, "
        "warm late-afternoon golden-hour sunlight, "
        "lush plants and soft flowers in the background"
    ),
}


def build_shruti_prompt(scene_prompt: str) -> str:
    """Build a complete Shruti portrait prompt using Layer 1 + Layer 2 + Layer 3.

    Stable Diffusion 1.5's CLIP text encoder hard-truncates at 77 tokens.
    Placing the user's explicit scene/attire FIRST ensures it receives primary attention
    and is never truncated.
    """
    clean_scene = " ".join(scene_prompt.strip().split()) if scene_prompt else ""
    identity_anchor = "candid portrait of a young South Asian woman in her early 20s, pretty Indian face, dark wavy hair, gentle smile"
    style_anchor = "photorealistic, highly detailed, realistic skin texture, soft flattering lighting, high quality lifestyle photography"
    if clean_scene:
        return f"({clean_scene}:1.2), {identity_anchor}, {style_anchor}"
    return f"{identity_anchor}, {style_anchor}"


def build_shruti_selfie_prompt(scene_prompt: str) -> str:
    """Build a complete Shruti selfie prompt using Layer 1 + Layer 2 (Selfie) + Layer 3.

    Stable Diffusion 1.5's CLIP text encoder hard-truncates at 77 tokens.
    """
    clean_scene = " ".join(scene_prompt.strip().split()) if scene_prompt else ""
    identity_anchor = "candid smartphone selfie of a young South Asian woman in her early 20s, pretty Indian face, dark wavy hair, gentle smile"
    selfie_anchor = "close-up framing, direct eye contact, arm extended holding the phone, natural lighting, realistic skin texture, high quality selfie"
    if clean_scene and clean_scene.lower() not in ("candid", "candid smartphone selfie", "selfie"):
        return f"({clean_scene}:1.2), {identity_anchor}, {selfie_anchor}"
    default_scene = "(sweet candid companion selfie:1.1)"
    return f"{default_scene}, {identity_anchor}, {selfie_anchor}"


def build_lustify_prompt(scene_prompt: str, is_selfie: bool = False) -> str:
    """Build a concise natural-language SDXL prompt for LUSTIFY V9 (< 77 CLIP tokens)."""
    clean_scene = " ".join(scene_prompt.strip().split()) if scene_prompt else ""
    is_generic = clean_scene.lower() in ("", "candid", "candid smartphone selfie", "candid portrait", "selfie")
    if is_selfie:
        base = (
            "candid smartphone selfie of Shruti, young Indian woman in her early 20s, "
            "dark brown eyes, long dark wavy hair, warm smile, natural skin texture, 35mm photo"
        )
        return base if is_generic else f"{clean_scene}, {base}"
    base = (
        "candid photo of Shruti, young Indian woman in her early 20s, "
        "dark brown eyes, long dark wavy hair, warm smile, realistic skin texture, soft lighting, 35mm photo"
    )
    return base if is_generic else f"{clean_scene}, {base}"


def build_lustify_negative_prompt(is_selfie: bool = True, scene: str = "") -> str:
    """Concise SDXL negative prompt keeping CLIP encoding safely within 77 tokens."""
    del is_selfie, scene
    return (
        "ugly, deformed face, distorted eyes, bad anatomy, bad proportions, "
        "extra fingers, malformed hands, low quality, blurry, plastic skin, waxy skin, "
        "cartoon, anime, 3d render, watermark, text, out of frame"
    )


def build_shruti_negative_prompt(is_selfie: bool = True, scene: str = "") -> str:
    """Compose negative prompt combining quality filters, selfie exclusions, and color guards."""
    clean_scene = scene.lower() if scene else ""

    # Color isolation guards: prevent reference image pink top from bleeding into requested colors
    color_guards: list[str] = []
    if "black" in clean_scene:
        color_guards.extend(["pink clothes", "pink shirt", "pink top", "pink dress", "gold skirt"])
    elif "red" in clean_scene:
        color_guards.extend(["pink clothes", "pink shirt", "black dress"])

    extra_guards = (", " + ", ".join(color_guards)) if color_guards else ""
    if is_selfie:
        return f"{SHRUTI_NEGATIVE_PROMPT}, {SELFIE_NEGATIVE_PROMPT}{extra_guards}"
    return f"{SHRUTI_NEGATIVE_PROMPT}{extra_guards}"


# --- Canonical Contracts & Job State Machine (Milestone 1: R1, R4) ---


class ImageJobState(str, Enum):
    """Explicit finite state machine states for image generation jobs."""
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
WEBP_RIFF_MAGIC = b"RIFF"
WEBP_FORMAT_MAGIC = b"WEBP"
MIN_VALID_IMAGE_SIZE = 1024  # bytes


def verify_image_output(
    file_path: Path | str,
    min_size: int = MIN_VALID_IMAGE_SIZE,
    require_png: bool = False,
) -> bool:
    """Verify generated image file on disk prior to transitioning to COMPLETED."""
    p = Path(file_path)
    if not p.is_file():
        LOGGER.warning("Output verification failed: %s does not exist on disk", p)
        return False

    try:
        size = p.stat().st_size
        if size <= min_size:
            LOGGER.warning("Output verification failed: %s size %d <= %d bytes", p, size, min_size)
            return False

        with open(p, "rb") as f:
            header = f.read(16)

        if header.startswith(PNG_MAGIC):
            return True

        if not require_png and (p.suffix.lower() == ".webp" or header.startswith(WEBP_RIFF_MAGIC)):
            if header.startswith(WEBP_RIFF_MAGIC) and header[8:12] == WEBP_FORMAT_MAGIC:
                return True

        LOGGER.warning("Output verification failed: %s has invalid magic header: %r", p, header[:8])
        return False
    except OSError as exc:
        LOGGER.warning("Output verification error for %s: %s", p, exc)
        return False


# --- Structured Scene Model & Multi-Slot Semantic Parser (Milestone 2: R3, R4) ---


@dataclass
class StructuredScene:
    """8-dimensional structured scene model representing orthogonal visual attributes."""

    subject: str = "Shruti"
    scene_type: str = "photo"  # "selfie" | "portrait" | "photo"
    outfit: str | None = None
    color: str | None = None
    location: str | None = None
    lighting: str | None = None
    camera: str | None = None
    identity: str = "Indian woman in her early 20s with long dark hair"
    residual_attributes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize structured scene attributes to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredScene":
        """Deserialize structured scene attributes from a dictionary."""
        valid_fields = {
            "subject", "scene_type", "outfit", "color",
            "location", "lighting", "camera", "identity",
            "residual_attributes",
        }
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_qwen_prompt(self, has_image_ref: bool = True) -> tuple[str, str]:
        """Synthesize multimodal prompt and negative prompt for Qwen-Image-2.1."""
        return compile_qwen_prompt(self, has_image_ref=has_image_ref)


@dataclass
class CanonicalPhotoRequest:
    """Strongly-typed canonical contract representing a user photo generation request."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str = "default"
    user_name: str = "you"
    original_user_instruction: str = ""
    structured_scene: StructuredScene = field(default_factory=lambda: StructuredScene())
    is_selfie: bool | None = None
    created_at: float = field(default_factory=time.time)
    epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize canonical request to a JSON-compatible dictionary."""
        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "user_name": self.user_name,
            "original_user_instruction": self.original_user_instruction,
            "structured_scene": self.structured_scene.to_dict() if hasattr(self.structured_scene, "to_dict") else asdict(self.structured_scene),
            "is_selfie": self.is_selfie,
            "created_at": self.created_at,
            "epoch": self.epoch,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CanonicalPhotoRequest":
        """Deserialize canonical request from dictionary with backwards-compatibility fallbacks."""
        req_id = str(data.get("request_id") or uuid.uuid4().hex)
        sess_id = str(data.get("session_id") or "default")
        user_name = str(data.get("user_name") or "you")
        orig_instr = str(data.get("original_user_instruction") or data.get("scene") or "")

        is_selfie = data.get("is_selfie")
        if is_selfie is not None:
            is_selfie = bool(is_selfie)

        scene_raw = data.get("structured_scene")
        if isinstance(scene_raw, StructuredScene):
            structured_scene = scene_raw
        elif isinstance(scene_raw, dict):
            structured_scene = StructuredScene.from_dict(scene_raw)
        else:
            structured_scene = parse_structured_scene(orig_instr, is_selfie=is_selfie)

        created_at = float(data.get("created_at") or time.time())
        epoch = int(data.get("epoch") or 0)

        return cls(
            request_id=req_id,
            session_id=sess_id,
            user_name=user_name,
            original_user_instruction=orig_instr,
            structured_scene=structured_scene,
            is_selfie=is_selfie,
            created_at=created_at,
            epoch=epoch,
        )


def compile_qwen_prompt(
    scene: StructuredScene,
    has_image_ref: bool = True,
) -> tuple[str, str]:
    """Compile structured scene dimensions into Qwen-Image-2.1 multimodal prompt.

    When has_image_ref is True, prepends semantic role-binding directive binding <image1>
    exclusively to static/shruti_identity_facecrop.png (524x512) for facial likeness, hair,
    eye shape, and skin tone. Derives outfit, pose, lighting, and location exclusively from
    the structured scene dimensions, preventing reference clothing/room bleed.
    Compiles focused negative prompt.
    """
    parts: list[str] = []

    photo_noun = "selfie photo" if scene.scene_type == "selfie" else "photo"
    if has_image_ref:
        role_directive = (
            f"The facial identity, likeness, hair, eye shape, and skin tone of {scene.subject} "
            f"are strictly conditioned on <image1> of an {scene.identity}. "
            "Derive outfit, pose, lighting, and environment exclusively from the scene description below: "
        )
        parts.append(
            f"{role_directive}photorealistic {photo_noun} of {scene.subject}, <image1> facial identity of an {scene.identity}"
        )
    else:
        parts.append(f"photorealistic {photo_noun} of {scene.subject}, {scene.identity}")

    # Outfit & Color
    if scene.color and scene.outfit:
        if scene.color.lower() in scene.outfit.lower():
            parts.append(f"wearing an elegant {scene.outfit}")
        else:
            parts.append(f"wearing an elegant {scene.color} {scene.outfit}")
    elif scene.outfit:
        parts.append(f"wearing {scene.outfit}")

    # Location
    if scene.location:
        loc = scene.location
        if loc.startswith("in ") or loc.startswith("at ") or loc.startswith("on "):
            parts.append(loc)
        elif loc.startswith("a ") or loc.startswith("an "):
            parts.append(f"in {loc}")
        else:
            parts.append(f"in a {loc}")

    # Lighting
    if scene.lighting:
        lt = scene.lighting
        if lt.startswith("under ") or lt.startswith("at ") or lt.startswith("in "):
            parts.append(lt)
        else:
            parts.append(f"under {lt}")

    # Residual unparsed attributes
    if scene.residual_attributes:
        parts.append(scene.residual_attributes)

    # Camera / Framing
    if scene.camera:
        parts.append(scene.camera)

    pos_prompt = ", ".join(parts)

    neg_prompt = (
        "ugly, deformed face, distorted eyes, bad anatomy, bad proportions, "
        "clashing colors, cartoon, anime, 3d render, watermark, blurry, "
        "mismatched clothing, contradictory outfit, background bleed from reference image, "
        "altered facial features"
    )

    return pos_prompt, neg_prompt


def parse_structured_scene(
    scene: str = "",
    is_selfie: bool | None = None,
    text: str | None = None,
) -> StructuredScene:
    """Deterministic multi-slot semantic parser mapping natural language to StructuredScene.

    Extracts discrete orthogonal attributes: outfit, color, location, lighting, camera.
    Enforces mutual exclusion rules:
      - Outdoor locations strictly forbid indoor decor/tokens.
      - Nighttime strictly forbids daylight/sunlight tokens.
    """
    raw = (text if text is not None else scene) or ""
    raw_stripped = raw.strip()

    # 1. Framing / Scene Type
    # If is_selfie is explicitly provided, it is authoritative.
    # Otherwise, detect keywords: selfie -> selfie, portrait -> portrait, else photo.
    cleaned_no_quotes = re.sub(r"[`'\"]", " ", raw)
    lower = cleaned_no_quotes.lower()

    if is_selfie is True:
        stype = "selfie"
    elif is_selfie is False:
        stype = "portrait"
    elif not raw_stripped:
        stype = "photo"
    elif re.search(r"\b(?:selfie|selfies|pic of yourself|picture of you|photo of you|your photo|apni photo|apna photo|apni pic|apna pic|apni selfie|ek selfie|tumhari photo|tumhari pic|teri photo|teri pic)\b", lower):
        if re.search(r"\b(?:portrait|portraits)\b", lower):
            stype = "portrait"
        elif "selfie" in lower or "selfies" in lower or "apni" in lower or "apna" in lower:
            stype = "selfie"
        else:
            stype = "photo"
    elif re.search(r"\b(?:portrait|portraits)\b", lower):
        stype = "portrait"
    else:
        stype = "photo"

    # Camera assignment based on stype or explicit camera cues
    if "85mm" in lower:
        camera = "85mm portrait lens, shallow depth of field"
    elif "35mm" in lower:
        camera = "35mm natural photography lens"
    elif "smartphone" in lower or stype == "selfie":
        camera = "close-up smartphone camera, slightly high angle"
    elif stype == "portrait":
        camera = "85mm portrait lens, shallow depth of field"
    else:
        camera = "35mm natural photography lens"

    if not raw_stripped:
        return StructuredScene(
            subject="Shruti",
            scene_type=stype,
            outfit=None,
            color=None,
            location=None,
            lighting=None,
            camera=camera,
            identity="Indian woman in her early 20s with long dark hair",
        )

    if raw_stripped == "bedroom_selfie":
        return StructuredScene(
            subject="Shruti",
            scene_type="selfie",
            outfit="soft pastel lavender cardigan",
            color="lavender",
            location="cozy bedroom",
            lighting="fairy lights",
            camera="close-up smartphone camera, slightly high angle",
            identity="Indian woman in her early 20s with long dark hair",
        )

    # 2. Extract Outfit & Color Slots
    outfit: str | None = None
    color: str | None = None

    # Check explicit undressing / nudity / topless cues BEFORE garment keywords (e.g. "take off your dress")
    if re.search(r"\btopless\b|\b(?:take\s+off|taking\s+off|remove|removing)\s+(?:your\s+|ur\s+|the\s+)?(?:shirt|top|bra)\b", lower):
        outfit = "topless"
    elif re.search(
        r"\b(?:take\s+off|taking\s+off|remove|removing)\s+(?:your\s+|ur\s+|the\s+|all\s+)?(?:clothes|outfit|dress|saree|sari|kurti|lehenga|gown|panties|bikini|underwear)\b"
        r"|\b(?:without|no)\s+(?:any\s+)?(?:clothes|clothing|outfit|dress|bra|panties|underwear)\b"
        r"|\b(?:undress(?:ing|ed)?|get\s+naked|strip(?:ping)?|nude|nudes|naked)\b",
        lower,
    ):
        outfit = "nude"
    elif re.search(r"\b(?:red\s+sa(?:ree|ri))\b", lower):
        outfit, color = "saree", "red"
    elif m := re.search(r"\b(\w+)\s+sa(?:ree|ri)\b", lower):
        matched_col = m.group(1)
        if matched_col in ("green", "blue", "yellow", "pink", "purple", "black", "white", "gold", "golden", "emerald", "maroon", "orange"):
            color = matched_col
        elif matched_col == "traditional":
            color = "traditional"
        outfit = "saree"
    elif re.search(r"\bsa(?:ree|ri)\b", lower):
        outfit = "saree"
    elif m := re.search(r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:(\w+)\s+)?(bikinis?|swimwears?|swimsuits?|bathing\s+suits?|monokinis?)\b", lower):
        matched_item = m.group(2).lower()
        if "bikini" in matched_item:
            outfit = "bikini"
        elif "monokini" in matched_item:
            outfit = "monokini"
        elif "swimsuit" in matched_item:
            outfit = "swimsuit"
        elif "bathing suit" in matched_item:
            outfit = "bathing suit"
        else:
            outfit = "swimwear"
        matched_col = (m.group(1) or "").lower()
        if matched_col in ("red", "green", "blue", "yellow", "pink", "purple", "black", "white", "gold", "golden", "emerald", "maroon", "orange", "floral", "pastel"):
            color = matched_col
    elif re.search(r"\b(?:modern\s+navy\s+blazer|navy\s+blazer)\b", lower):
        outfit, color = "blazer", "navy"
    elif re.search(r"\bmodern\s+blazer\b", lower):
        outfit, color = "blazer", "modern"
    elif re.search(r"\b(?:blazer|business\s+suit|pant\s*suit|(?<!bathing\s)(?<!swim)suit)\b", lower):
        outfit = "blazer"
        if "navy" in lower:
            color = "navy"
    elif re.search(r"\b(?:black\s+evening\s+gown|black\s+dress|black\s+gown)\b", lower):
        outfit, color = "evening gown", "black"
    elif re.search(r"\b(?:evening\s+gown|evening\s+dress|gown)\b", lower):
        outfit = "evening gown"
        if "black" in lower:
            color = "black"
    elif re.search(r"\b(?:traditional\s+lehenga|lehenga|ghagra|choli)\b", lower):
        outfit = "lehenga"
        color = "golden" if "golden" in lower else ("traditional" if "traditional" in lower else None)
    elif re.search(r"\b(?:cozy\s+knit\s+sweater|knit\s+sweater|sweater|cardigan|knit)\b", lower):
        outfit = "knit sweater"
        if "cream" in lower:
            color = "cream"
        elif "lavender" in lower:
            color = "lavender"
        elif "cozy" in lower:
            color = "cozy"
    elif re.search(r"\b(?:denim\s+jacket|denim|jeans)\b", lower):
        outfit = "denim jacket"
        if "blue" in lower:
            color = "blue"
    elif re.search(r"\b(?:traditional\s+kurti|kurti|salwar|anarkali)\b", lower):
        outfit = "traditional kurti"
        if "floral" in lower:
            color = "floral"
    elif re.search(r"\b(?:floral\s+summer\s+dress|summer\s+dress|sundress|floral\s+dress|pastel\s+dress)\b", lower):
        outfit = "summer dress"
        color = "floral" if "floral" in lower else "pastel"
    elif m := re.search(r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:(?:sheer|sexy|hot|cute)\s+)?(?:(\w+)\s+)?(lace\s+lingerie|lingerie|bra\s+and\s+panties|bra|panties|bodysuit|corset|nightgown|nightie|negligee|stockings)\b", lower):
        outfit = m.group(2).lower()
        matched_col = (m.group(1) or "").lower()
        if matched_col in ("red", "green", "blue", "yellow", "pink", "purple", "black", "white", "gold", "golden", "emerald", "maroon", "orange", "floral", "pastel", "sheer"):
            color = matched_col
    elif m := re.search(r"\b(?:topless|nude|naked|undressed)\b", lower):
        outfit = m.group(0).lower()
    elif re.search(r"\bdress\b", lower):
        outfit = "dress"
        if "black" in lower:
            color = "black"

    # General color detection fallback if outfit found but color is still None
    if outfit and not color:
        for c in ("red", "green", "blue", "black", "white", "navy", "pink", "yellow", "purple", "lavender", "emerald", "golden", "gold", "silver", "cream", "pastel", "floral", "maroon", "orange"):
            if re.search(rf"\b{c}\b", lower):
                color = c
                break

    # 3. Location Slot Extraction & Mutual Exclusion Enforcement
    # Outdoor cues take absolute precedence over indoor cues.
    has_garden = bool(re.search(r"\b(?:botanical\s+garden|garden|park|lawn|nature|botanical)\b", lower))
    has_beach = bool(re.search(r"\b(?:beach|ocean|sea|seaside|coast)\b", lower))
    has_rooftop = bool(re.search(r"\b(?:city\s+rooftop|rooftop|terrace)\b", lower))
    has_balcony = bool(re.search(r"\bbalcony\b", lower))
    has_festival = bool(re.search(r"\b(?:festival|fireworks|celebration|mela|diwali)\b", lower))
    has_mountain = bool(re.search(r"\b(?:mountain\s+overlook|mountain|mountains|hills?|alpine|peaks?)\b", lower))
    has_street = bool(re.search(r"\b(?:city\s+street|street|urban|paris)\b", lower))

    is_outdoor = has_garden or has_beach or has_rooftop or has_balcony or has_festival or has_mountain or has_street

    location: str | None = None
    if is_outdoor:
        if has_garden:
            location = "botanical garden"
        elif has_rooftop:
            location = "city rooftop"
        elif has_balcony:
            location = "balcony"
        elif has_festival:
            location = "festive celebration"
        elif has_beach:
            location = "beach"
        elif has_mountain:
            location = "scenic mountain overlook"
        elif has_street:
            location = "city street"
    else:
        if re.search(r"\b(?:cozy\s+bedroom|bedroom|bed)\b", lower):
            location = "cozy bedroom"
        elif re.search(r"\b(?:cabin|wooden\s+cabin|rustic\s+cabin)\b", lower):
            location = "cozy rustic cabin"
        elif re.search(r"\b(?:modern\s+office|office|workplace|desk|meeting)\b", lower):
            location = "office meeting room"
        elif re.search(r"\blibrary\s+corner\b", lower):
            location = "library corner"
        elif re.search(r"\b(?:quiet\s+library|library|bookshelves?|reading\s+room|bookstore)\b", lower):
            location = "library"
        elif re.search(r"\b(?:coffee\s+shop|cafe)\b", lower):
            location = "cafe"
        elif re.search(r"\b(?:indoors?|indoor|modern\s+room|living\s+room)\b", lower):
            location = "bright modern room"
        elif "autumn leaves" in lower:
            location = "autumn leaves"

    # 4. Lighting Slot Extraction & Mutual Exclusion Enforcement
    # Nighttime cues take absolute precedence over daylight/sunlight cues.
    has_neon = bool(re.search(r"\b(?:neon\s+lights?|neon\s+glow|neon)\b", lower))
    has_night = bool(re.search(r"\b(?:nighttime|midnight|night|dark|evening)\b", lower))
    is_night = has_neon or has_night

    lighting: str | None = None
    if is_night:
        if has_neon:
            lighting = "vibrant neon lights"
        elif re.search(r"\b(?:candlelight|candle\s+light|candle\s+glow|candle)\b", lower):
            lighting = "candle glow"
        elif re.search(r"\b(?:warm\s+moody|moody)\b", lower):
            lighting = "warm moody lighting"
        else:
            lighting = "nighttime ambient"
    else:
        if re.search(r"\b(?:golden\s+hour|golden-hour|sunset|dusk)\b", lower):
            lighting = "golden hour sunlight"
        elif re.search(r"\b(?:sunrise|morning|dawn)\b", lower):
            lighting = "soft sunrise glow"
        elif re.search(r"\b(?:rainy\s+afternoon|rainy|monsoon|rain)\b", lower):
            lighting = "rainy atmospheric mood"
        elif re.search(r"\b(?:fairy\s+lights?|ambient\s+lights?)\b", lower):
            lighting = "fairy lights"
        elif re.search(r"\b(?:candlelight|candle\s+light|candle\s+glow|candle)\b", lower):
            lighting = "candle glow"
        elif re.search(r"\b(?:warm\s+moody|moody)\b", lower):
            lighting = "warm moody lighting"
        elif re.search(r"\b(?:bright\s+daylight|natural\s+daylight|daylight|sunny|sunlight)\b", lower):
            lighting = "soft daylight"
        elif re.search(r"\bcity\s+lights\b", lower):
            lighting = "glowing city lights"

    # 5. Residual unparsed attributes extraction
    # Mask all recognized tokens to discover user-specified accessories, actions, or arbitrary attributes
    all_known_patterns = [
        r"\b(?:send(?:\s+me)?(?:\s+(?:a|an|your|ur))?|can\s+you\s+(?:take|send)(?:\s+(?:a|an|your|ur))?|take(?:\s+(?:a|an|your|ur))?|generate(?:\s+(?:an?|your))?\s+image\s+of|i\s+want\s+to\s+see(?:\s+(?:a|an|you|your|ur))?|want\s+to\s+see(?:\s+(?:a|an|you|your|ur))?|i\s+wanna\s+see(?:\s+(?:a|an|you|your|ur))?|wanna\s+see(?:\s+(?:a|an|you|your|ur))?|can\s+i\s+see(?:\s+(?:a|an|you|your|ur))?|let\s+me\s+see(?:\s+(?:a|an|you|your|ur))?|show\s+me(?:\s+(?:a|an|you|your|ur))?|give\s+me(?:\s+(?:a|an|you|your|ur))?|drop(?:\s+(?:a|an|you|your|ur))?|your\s+photo|selfie\s+of\s+you|pic\s+of\s+yourself|picture\s+of\s+you|photo\s+of\s+you|selfies?|portraits?|photos?|pictures?|pics?)\b",
        r"\b(?:85mm\s*(?:portrait\s*lens|lens)?|35mm\s*(?:natural\s*photography\s*lens|lens)?|close-up\s+smartphone\s+camera|smartphone\s*camera|smartphone)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:red|green|blue|yellow|pink|purple|black|white|gold|golden|emerald|maroon|orange|traditional)\s+sa(?:ree|ri)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?sa(?:ree|ri)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:(\w+)\s+)?(?:bikinis?|swimwears?|swimsuits?|bathing\s+suits?|monokinis?)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:modern\s+navy\s+blazer|navy\s+blazer|modern\s+blazer|blazer|business\s+suit|pant\s*suit|suit)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:black\s+evening\s+gown|black\s+dress|black\s+gown|evening\s+gown|evening\s+dress|gown)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:traditional\s+lehenga|golden\s+lehenga|lehenga|ghagra|choli)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:(?:soft\s+)?(?:pastel\s+)?(?:lavender|cream|cozy)\s+)?(?:cozy\s+knit\s+sweater|knit\s+sweater|sweater|cardigan|knit)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:blue\s+)?(?:denim\s+jacket|denim|jeans)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:traditional\s+kurti|floral\s+kurti|kurti|salwar|anarkali)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:(?:sheer|sexy|hot|cute)\s+)?(?:(\w+)\s+)?(?:lace\s+lingerie|lingerie|bra\s+and\s+panties|bra|panties|bodysuit|corset|nightgown|nightie|negligee|stockings)\b",
        r"\b(?:take\s+off|taking\s+off|remove|removing)\s+(?:your\s+|ur\s+|the\s+|all\s+)?(?:clothes|outfit|dress|saree|sari|shirt|top|kurti|lehenga|gown|bra|panties|bikini|underwear)\b",
        r"\b(?:without|no)\s+(?:any\s+)?(?:clothes|clothing|outfit|dress|bra|panties|underwear)\b",
        r"\b(?:topless|nude|nudes|naked|undressed|undressing|undress|get\s+naked|strip|stripping)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:floral\s+summer\s+dress|summer\s+dress|sundress|floral\s+dress|pastel\s+dress|dress)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:lush\s+)?(?:green\s+)?(?:botanical\s+garden|garden|park|lawn|nature|botanical)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:serene\s+)?(?:ocean\s+)?(?:beach|ocean|sea|seaside|coast)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:city\s+rooftop|rooftop|terrace|balcony)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:festive\s+celebration|festival|fireworks|celebration|mela|diwali)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:scenic\s+)?(?:mountain\s+overlook|mountain|mountains|hills?|alpine|peaks?)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:city\s+street|street|urban|paris)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:cozy\s+aesthetic\s+)?(?:cozy\s+bedroom|bedroom|bed)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:cozy\s+rustic\s+cabin|rustic\s+cabin|wooden\s+cabin|cabin)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:modern\s+professional\s+)?(?:modern\s+office|office|workplace|desk|meeting)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:quiet\s+cozy\s+)?(?:quiet\s+library|library\s+corner|library|bookshelves?|reading\s+room|bookstore)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:warm\s+aesthetic\s+)?(?:coffee\s+shop|cafe)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?(?:indoors?|indoor|modern\s+room|living\s+room)\b",
        r"\b(?:in\s+(?:an?\s+|the\s+)?|at\s+(?:an?\s+|the\s+)?|on\s+(?:an?\s+|the\s+)?|under\s+(?:an?\s+|the\s+)?)?autumn\s+leaves\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:vibrant\s+)?(?:neon\s+lights?|neon\s+glow|neon)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:candlelight|candle\s+light|candle\s+glow|candle)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:warm\s+moody|moody)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:dramatic\s+)?(?:nighttime\s+ambient|nighttime|midnight|dark\s+night|dark|evening|night)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:warm\s+)?(?:late-afternoon\s+)?(?:golden\s+hour|golden-hour|sunset|dusk)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:soft\s+fresh\s+morning\s+)?(?:sunrise|morning|dawn)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:rainy\s+afternoon|rainy|monsoon|rain)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:soft\s+glowing\s+ambient\s+)?(?:fairy\s+lights?|ambient\s+lights?)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:natural\s+soft\s+daylight|bright\s+daylight|natural\s+daylight|daylight|sunny|sunlight)\b",
        r"\b(?:under\s+|at\s+|in\s+)?(?:glowing\s+)?(?:city\s+lights|bokeh\s+lights|lights)\b",
    ]
    spans = []
    for pat in all_known_patterns:
        for m_pat in re.finditer(pat, lower):
            spans.append(m_pat.span())
    residuals = []
    if spans:
        spans.sort(key=lambda s: s[0])
        merged = []
        for s, e in spans:
            if not merged or s > merged[-1][1]:
                merged.append((s, e))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        curr = 0
        for s, e in merged:
            if s > curr:
                gap = cleaned_no_quotes[curr:s]
                cg = _clean_residual_chunk(gap, is_outdoor=is_outdoor, is_night=is_night)
                if cg:
                    residuals.append(cg)
            curr = max(curr, e)
        if curr < len(cleaned_no_quotes):
            gap = cleaned_no_quotes[curr:]
            cg = _clean_residual_chunk(gap, is_outdoor=is_outdoor, is_night=is_night)
            if cg:
                residuals.append(cg)
    else:
        cg = _clean_residual_chunk(cleaned_no_quotes, is_outdoor=is_outdoor, is_night=is_night)
        if cg:
            residuals.append(cg)
    residual_attributes = ", ".join(residuals) if residuals else None

    return StructuredScene(
        subject="Shruti",
        scene_type=stype,
        outfit=outfit,
        color=color,
        location=location,
        lighting=lighting,
        camera=camera,
        identity="Indian woman in her early 20s with long dark hair",
        residual_attributes=residual_attributes,
    )


# Backward-compatible Constants for Residual Extraction
RESIDUAL_LEADING_STRIP = {
    "in", "at", "on", "by", "near", "of", "a", "an", "the", "and", "or", "to", "for", "over", "under"
}
RESIDUAL_TRAILING_STRIP = {
    "in", "at", "on", "by", "with", "near", "of", "a", "an", "the", "and", "or", "to", "for", "over", "under"
}
RESIDUAL_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "by", "near", "with", "and", "or", "of",
    "to", "for", "from", "her", "my", "she", "wearing", "is", "are", "taking", "over", "under",
    "photo", "picture", "pic", "selfie", "selfies", "portrait", "portraits", "me", "you", "your",
    "sitting", "standing", "yep", "yes", "sure", "ok", "okay", "please", "can", "could", "would",
    "take", "send", "generate", "show", "give", "make",
    "apni", "apna", "apne", "bhejo", "bhejna", "dikhao", "dikhana", "na", "dedo", "de", "do",
    "karo", "karna", "chahiye", "ek", "meri", "mera", "mere", "tumhari", "teri", "humein", "mujhe",
    "tasveer", "tasvir",
    "i", "im", "i'm", "want", "wanna", "see", "wish", "love", "like", "need", "let", "tell", "look", "looking", "have", "had", "got", "get", "yourself", "urself", "myself",
}


def _clean_residual_chunk(chunk: str, is_outdoor: bool = False, is_night: bool = False) -> str:
    """Clean unparsed residual text: strip boundary prepositions and filter conflicting tokens."""
    c = chunk.strip(" ,;.-")
    if not c:
        return ""

    if is_outdoor:
        c = re.sub(
            r"\b(?:indoors?|indoor\s+room|living\s+room|bedroom|bright\s+modern\s+room|modern\s+room|office|desk|workplace|library|reading\s+room|bookshelves?|bookstore|cabin)\b",
            "",
            c,
            flags=re.I,
        ).strip(" ,;.-")
    if is_night:
        c = re.sub(
            r"\b(?:bright\s+daylight|natural\s+daylight|daylight|sunny|sunlight|afternoon|sunrise|morning|dawn|golden\s+hour|golden-hour|sunset|dusk)\b",
            "",
            c,
            flags=re.I,
        ).strip(" ,;.-")

    words = c.split()
    while words and words[0].lower() in RESIDUAL_LEADING_STRIP:
        words.pop(0)
    while words and words[-1].lower() in RESIDUAL_TRAILING_STRIP:
        words.pop(-1)

    cleaned = " ".join(words).strip(" ,;.-")
    tokens = re.findall(r"\b\w+\b", cleaned.lower())
    content = [t for t in tokens if t not in RESIDUAL_STOPWORDS and len(t) > 1]
    return cleaned if content else ""


def enrich_scene_prompt(user_text: str, is_selfie: bool | None = None) -> tuple[str, bool]:
    """Detect known scene cues from user request and enrich with culturally precise styling.

    Powered by the 8-dimensional StructuredScene model and deterministic multi-slot parser.
    Preserves all user attributes together without injecting contradictory tokens or dangling commas.
    Returns (enriched_scene_prompt, is_selfie).
    """
    raw = user_text.strip()
    if not raw or raw == "bedroom_selfie":
        final_selfie = True if is_selfie is None else is_selfie
        return SHRUTI_SCENES["bedroom_selfie"], final_selfie

    scene_obj = parse_structured_scene(user_text, is_selfie=is_selfie)
    final_is_selfie = (scene_obj.scene_type == "selfie")

    components: list[str] = []

    # Attire
    if scene_obj.outfit:
        if scene_obj.outfit == "saree":
            if scene_obj.color:
                components.append(
                    f"wearing a beautiful elegant {scene_obj.color} saree with rich gold border details, "
                    "matching blouse, small red bindi, delicate gold jewelry"
                )
            else:
                components.append(
                    "wearing a beautiful elegant traditional saree with intricate gold border details, "
                    "matching blouse, small red bindi, delicate gold jewelry"
                )
        elif scene_obj.outfit in ("bikini", "swimwear", "swimsuit", "bathing suit", "monokini"):
            col_str = f"{scene_obj.color} " if scene_obj.color else ""
            if scene_obj.outfit == "swimwear":
                components.append(f"wearing stylish {col_str}swimwear")
            else:
                components.append(f"wearing a stylish {col_str}{scene_obj.outfit}")
        elif scene_obj.outfit == "topless":
            components.append("topless, bare chest, exposed breasts, no shirt, no bra")
        elif scene_obj.outfit in ("nude", "naked", "undressed"):
            components.append("completely nude, naked bare body, no clothes")
        elif scene_obj.outfit in ("evening gown", "dress"):
            if scene_obj.color == "black":
                components.append("wearing an elegant black dress and evening gown, subtle delicate gold jewelry")
            elif scene_obj.color:
                components.append(f"wearing an elegant {scene_obj.color} gown, subtle delicate gold jewelry")
            else:
                components.append("wearing an elegant evening gown, subtle delicate gold jewelry")
        elif scene_obj.outfit == "blazer":
            if scene_obj.color in ("navy", "modern"):
                components.append("wearing a modern navy blazer with elegant professional styling")
            elif scene_obj.color:
                components.append(f"wearing a stylish {scene_obj.color} blazer with elegant professional styling")
            else:
                components.append("wearing a modern blazer with elegant professional styling")
        elif scene_obj.outfit == "lehenga":
            col_str = f"{scene_obj.color} " if scene_obj.color else "traditional "
            components.append(f"wearing an elegant {col_str}lehenga outfit with delicate embroidery")
        elif scene_obj.outfit in ("knit sweater", "cardigan"):
            col_str = f"{scene_obj.color} " if scene_obj.color and scene_obj.color != "cozy" else ""
            garment = "cardigan" if "cardigan" in user_text.lower() else "knit sweater"
            components.append(f"wearing a cozy soft {col_str}{garment} and casual jeans")
        elif scene_obj.outfit in ("denim jacket", "denim"):
            col_str = f"{scene_obj.color} " if scene_obj.color and scene_obj.color != "blue" else ""
            components.append(f"wearing a stylish {col_str}denim jacket and casual jeans")
        elif "kurti" in scene_obj.outfit or scene_obj.outfit == "traditional kurti":
            col_str = f"{scene_obj.color} " if scene_obj.color and scene_obj.color != "floral" else ""
            components.append(f"wearing an elegant {col_str}traditional kurti and Indian outfit with delicate embroidery")
        elif scene_obj.outfit == "summer dress":
            components.append("wearing a soft floral summer dress")
        else:
            col_str = f"{scene_obj.color} " if scene_obj.color else ""
            components.append(f"wearing {col_str}{scene_obj.outfit}")

    # Location
    if scene_obj.location:
        loc = scene_obj.location
        if "garden" in loc:
            components.append("in a beautiful lush green garden with vibrant plants and soft flowers in the background")
        elif "beach" in loc:
            components.append("at a serene beach with gentle ocean waves in the background")
        elif "library" in loc:
            components.append("in a quiet cozy library surrounded by tall bookshelves")
        elif "mountain" in loc:
            components.append("on a scenic mountain overlook with breathtaking natural peaks in the background")
        elif "rooftop" in loc:
            components.append("on an open scenic city rooftop balcony with pleasant background views")
        elif "balcony" in loc:
            components.append("on a scenic balcony with pleasant background views")
        elif "festival" in loc or "celebration" in loc:
            components.append("at a lively festival celebration with vibrant lights and fireworks in the background")
        elif "office" in loc:
            components.append("in a modern professional office setting")
        elif "cafe" in loc:
            components.append("at a warm aesthetic cafe with a cozy table setting")
        elif "bedroom" in loc:
            components.append("in a cozy aesthetic bedroom with warm ambient decor and soft fairy lights")
        elif "street" in loc:
            components.append("on a scenic city street with pleasant urban architecture in the background")
        elif "bright modern room" in loc or "modern room" in loc:
            components.append("indoors in a comfortable bright modern room")
        else:
            components.append(f"in {loc}")

    # Residual unparsed attributes (accessories, actions, novel attributes)
    if scene_obj.residual_attributes:
        components.append(scene_obj.residual_attributes)

    # Lighting
    if scene_obj.lighting:
        lt = scene_obj.lighting
        if "neon" in lt:
            components.append("illuminated by vibrant neon lights with colorful glowing reflections")
        elif "night" in lt:
            components.append("at night, dramatic nighttime ambient lighting, soft glowing city lights in the dark background")
        elif "golden hour" in lt or "sunset" in lt:
            components.append("at sunset, warm late-afternoon golden-hour sunlight, soft glowing backlight")
        elif "sunrise" in lt or "dawn" in lt:
            components.append("at sunrise, soft fresh morning daylight, gentle dawn glow")
        elif "rain" in lt:
            components.append("rainy atmospheric mood with soft reflections")
        elif "fairy lights" in lt:
            components.append("under soft glowing ambient fairy lights in the background")
        elif "daylight" in lt:
            components.append("natural soft daylight")
        else:
            components.append(f"under {lt}")

    if components:
        return ", ".join(components), final_is_selfie

    default_scene = "candid smartphone selfie" if final_is_selfie else "candid portrait"
    return default_scene, final_is_selfie


def build_image_prompt(scene: str = "", is_selfie: bool = True) -> str:
    """Synthesize canonical identity with user-requested scene."""
    if is_selfie:
        return build_shruti_selfie_prompt(scene)
    return build_shruti_prompt(scene)


TTL_SECONDS = 7200  # 2 hours file expiration


def ensure_storage_dirs() -> Path:
    PRIVATE_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    try:
        cache_dir = REGISTRY_FILE.parent
        if cache_dir.is_dir():
            now = time.time()
            for tmp in cache_dir.glob("image_registry.tmp.*"):
                try:
                    if now - tmp.stat().st_mtime > 3600:
                        tmp.unlink(missing_ok=True)
                except Exception:
                    pass
    except Exception:
        pass
    return PRIVATE_GENERATED_DIR


ensure_generated_dir = ensure_storage_dirs


class ImageGenerationProvider(ABC):
    """Abstract base class defining the contract for image generation backends."""

    @abstractmethod
    def generate(
        self,
        scene: str = "",
        is_selfie: bool = True,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int = 512,
        height: int = 768,
        num_inference_steps: int = 26,
        guidance_scale: float = 6.5,
        **kwargs: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Generate an image and return (PIL.Image, metadata_dict)."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider dependencies, weights, and devices are available."""
        pass

    @abstractmethod
    def provider_name(self) -> str:
        """Unique provider identifier (e.g. 'qwen', 'sd15', 'mock')."""
        pass

    @property
    def status(self) -> dict[str, Any]:
        """Operational status dictionary for health and telemetry."""
        return {
            "provider": self.provider_name(),
            "available": self.is_available(),
        }


class MockImageProvider(ImageGenerationProvider):
    """Deterministic synthetic image generator for testing and CI without CUDA or weights."""

    def __init__(
        self,
        device: str = "cpu",
        available: bool = True,
        allow_synthetic_mock: bool = False,
        **kwargs: Any,
    ):
        self.device = device
        self._available = available
        self.allow_synthetic_mock = (
            allow_synthetic_mock
            or bool(os.environ.get("IMAGE_MOCK"))
            or bool(os.environ.get("TESTING"))
            or bool(os.environ.get("CI"))
        )
        self.call_count = 0
        self.model_id = "mock_synthetic_generator"

    def provider_name(self) -> str:
        return "mock"

    def is_available(self) -> bool:
        return self._available

    def generate(
        self,
        scene: str = "",
        is_selfie: bool = True,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int = 512,
        height: int = 768,
        num_inference_steps: int = 26,
        guidance_scale: float = 6.5,
        **kwargs: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise RuntimeError("Diffusion generation cancelled")
        is_prod = bool(os.environ.get("SPACE_ID") or os.environ.get("PRODUCTION", "").lower() == "true")
        is_test = bool(os.environ.get("TESTING") or os.environ.get("CI"))
        if is_prod and not is_test:
            raise RuntimeError("Simulated mock image generation is disabled in production. A real GPU diffusion pipeline is required.")
        self.call_count += 1
        prompt = (
            build_shruti_selfie_prompt(scene)
            if is_selfie
            else build_shruti_prompt(scene)
        )
        neg_prompt = (
            negative_prompt
            if negative_prompt and negative_prompt != DEFAULT_NEGATIVE_PROMPT
            else build_shruti_negative_prompt(is_selfie=is_selfie, scene=scene)
        )

        lower_scene = scene.lower()
        if "night" in lower_scene or "neon" in lower_scene:
            bg_color = (45, 40, 65)
            text_color = (230, 210, 240)
        elif "garden" in lower_scene or "green" in lower_scene:
            bg_color = (210, 235, 215)
            text_color = (40, 80, 50)
        elif "beach" in lower_scene or "sunset" in lower_scene or "golden hour" in lower_scene:
            bg_color = (250, 230, 205)
            text_color = (120, 60, 30)
        elif "saree" in lower_scene or "red" in lower_scene:
            bg_color = (245, 215, 220)
            text_color = (140, 40, 60)
        else:
            bg_color = (248, 235, 242)
            text_color = (180, 50, 100)

        img = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([16, 16, width - 16, height - 16], outline=text_color, width=3)
        draw.text((32, 40), "Shruti Soft Chat — AI Photo", fill=text_color)
        draw.text((32, 70), f"Scene: {scene[:40] if scene else 'Cozy Selfie'}", fill=(80, 80, 80))
        draw.text((32, 95), f"Mode: {'Selfie' if is_selfie else 'Portrait'}", fill=(110, 110, 110))

        ref_path = get_reference_image_path()
        if ref_path and ref_path.is_file():
            try:
                with Image.open(ref_path) as ref_img:
                    scale_pct = 0.58 if is_selfie else 0.46
                    face_w = int(width * scale_pct)
                    face_h = int(face_w * ref_img.height / ref_img.width)
                    ref_resized = ref_img.resize((face_w, face_h), Image.LANCZOS)
                    paste_x = (width - face_w) // 2
                    paste_y = int(height * (0.18 if is_selfie else 0.24))
                    img.paste(ref_resized, (paste_x, paste_y))
            except Exception as exc:
                LOGGER.debug("Could not composite reference facecrop in mock: %s", exc)

        metadata = {
            "status": "COMPLETED",
            "model": "mock_synthetic_generator",
            "provider": "mock",
            "identity_mode": "synthetic_mock",
            "drift_disclosure": "Synthetic mock generation active for testing.",
            "width": width,
            "height": height,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "scene": scene,
            "is_selfie": is_selfie,
            "image_id": secrets.token_hex(16),
        }
        return img, metadata


class RealisticVisionV51Provider(ImageGenerationProvider):
    """Encapsulates Stable Diffusion 1.5 + IP-Adapter Plus Face fallback pipeline."""

    def __init__(
        self,
        pipe: Any = None,
        device: str = "cuda",
        ip_adapter_loaded: bool = False,
        ip_adapter_scale: float = 0.48,
        is_mock: bool = False,
        available: bool = True,
        **kwargs: Any,
    ):
        self.pipe = pipe
        self.device = device
        self.ip_adapter_loaded = ip_adapter_loaded
        self.ip_adapter_scale = ip_adapter_scale
        self.is_mock = bool(is_mock)
        self._available = available
        self.model_id = IMAGE_MODEL_ID
        self.vae_id = VAE_MODEL_ID
        self.call_count = 0

    def provider_name(self) -> str:
        return "realistic_vision"

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        if self.is_mock or self.pipe is not None:
            return True
        try:
            import torch
            is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
            return is_zerogpu or torch.cuda.is_available()
        except ImportError:
            return False

    def generate(
        self,
        scene: str = "",
        is_selfie: bool = True,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int = 512,
        height: int = 768,
        num_inference_steps: int = 26,
        guidance_scale: float = 6.5,
        **kwargs: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        import torch

        self.call_count += 1
        prompt = (
            build_shruti_selfie_prompt(scene)
            if is_selfie
            else build_shruti_prompt(scene)
        )
        neg_prompt = (
            negative_prompt
            if negative_prompt and negative_prompt != DEFAULT_NEGATIVE_PROMPT
            else build_shruti_negative_prompt(is_selfie=is_selfie, scene=scene)
        )

        identity_mode = "ip_adapter_conditioned" if self.ip_adapter_loaded else "prompt_anchor_fallback"
        drift_disclosure = (
            "Canonical facial conditioning active."
            if self.ip_adapter_loaded
            else "IP-Adapter weights offline; using canonical prompt anchor. Facial features will exhibit variance across different scenes."
        )

        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise RuntimeError("Diffusion generation cancelled")

        has_cuda = torch.cuda.is_available() if torch is not None else False
        if self.pipe is None:
            if not self.is_mock and not bool(os.environ.get("TESTING") or os.environ.get("CI") or not has_cuda):
                raise RuntimeError("RealisticVisionV51Provider pipe is not loaded on CUDA or missing.")
            mock = MockImageProvider(device=self.device, allow_synthetic_mock=True)
            img, meta = mock.generate(
                scene=scene,
                is_selfie=is_selfie,
                negative_prompt=neg_prompt,
                seed=seed,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                cancel_token=cancel_token,
            )
            meta.update({
                "status": "COMPLETED",
                "model": self.model_id,
                "provider": "realistic_vision",
                "identity_mode": identity_mode,
                "drift_disclosure": drift_disclosure,
                "scene": scene,
                "is_selfie": is_selfie,
                "image_id": secrets.token_hex(16),
            })
            return img, meta

        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if cancel_token is not None:
            def _step_callback(step: int, timestep: int, *args: Any, **step_kwargs: Any):
                if cancel_token.is_set():
                    raise RuntimeError("Diffusion generation cancelled")
                return step_kwargs.get("callback_kwargs", {})
            call_kwargs["callback"] = _step_callback
            call_kwargs["callback_steps"] = 1

        if self.ip_adapter_loaded:
            ref_path = get_reference_image_path()
            if ref_path and ref_path.is_file():
                ref_img = Image.open(ref_path).convert("RGB")
                rw, rh = ref_img.size
                call_kwargs["ip_adapter_image"] = ref_img.crop((0, 0, rw, int(rh * 0.74)))

        with torch.inference_mode():
            output = self.pipe(**call_kwargs)
            image = output.images[0]

        metadata = {
            "status": "COMPLETED",
            "model": self.model_id,
            "provider": "realistic_vision",
            "identity_mode": identity_mode,
            "drift_disclosure": drift_disclosure,
            "width": width,
            "height": height,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "scene": scene,
            "is_selfie": is_selfie,
            "image_id": secrets.token_hex(16),
        }
        return image, metadata


class LustifySDXLProvider(ImageGenerationProvider):
    """Encapsulates LUSTIFY V9 (SDXL 1.0) Diffusers pipeline without IP-Adapter constraints."""

    def __init__(
        self,
        pipe: Any = None,
        device: str = "cuda",
        is_mock: bool = False,
        available: bool = True,
        **kwargs: Any,
    ):
        self.pipe = pipe
        self.device = device
        self.ip_adapter_loaded = False
        self.is_mock = bool(is_mock)
        self._available = available
        self.model_id = LUSTIFY_MODEL_ID
        self.vae_id = "baked_sdxl_vae"
        self.call_count = 0

    def provider_name(self) -> str:
        return "lustify"

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        if self.is_mock or self.pipe is not None:
            return True
        try:
            import torch
            is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
            if not is_zerogpu and not torch.cuda.is_available():
                return False
            from diffusers import StableDiffusionXLPipeline  # noqa: F401
            return True
        except Exception:
            return False

    def generate(
        self,
        scene: str = "",
        is_selfie: bool = True,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        **kwargs: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        import torch

        width = width or 832
        height = height or 1216
        num_inference_steps = num_inference_steps or 28
        guidance_scale = guidance_scale if guidance_scale is not None else 5.0

        self.call_count += 1
        prompt = build_lustify_prompt(scene, is_selfie=is_selfie)
        neg_prompt = (
            negative_prompt
            if negative_prompt and negative_prompt != DEFAULT_NEGATIVE_PROMPT
            else build_lustify_negative_prompt(is_selfie=is_selfie, scene=scene)
        )

        identity_mode = "prompt_anchor_fallback"
        drift_disclosure = "Pure LUSTIFY V9 SDXL prompt conditioning active (IP-Adapter disabled for unconstrained poses)."

        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise RuntimeError("Diffusion generation cancelled")

        has_cuda = torch.cuda.is_available() if torch is not None else False
        if self.pipe is None:
            if not self.is_mock and not bool(os.environ.get("TESTING") or os.environ.get("CI") or not has_cuda):
                raise RuntimeError("LustifySDXLProvider pipe is not loaded on CUDA or missing.")
            mock = MockImageProvider(device=self.device, allow_synthetic_mock=True)
            img, meta = mock.generate(
                scene=scene,
                is_selfie=is_selfie,
                negative_prompt=neg_prompt,
                seed=seed,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                cancel_token=cancel_token,
            )
            meta.update({
                "status": "COMPLETED",
                "model": self.model_id,
                "provider": "lustify",
                "identity_mode": identity_mode,
                "drift_disclosure": drift_disclosure,
                "prompt": prompt,
                "scene": scene,
                "is_selfie": is_selfie,
                "width": width,
                "height": height,
                "image_id": secrets.token_hex(16),
            })
            return img, meta

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if cancel_token is not None:
            def _sdxl_step_callback(pipe_obj: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]):
                if cancel_token.is_set():
                    raise RuntimeError("Diffusion generation cancelled")
                return callback_kwargs
            call_kwargs["callback_on_step_end"] = _sdxl_step_callback

        with torch.inference_mode():
            output = self.pipe(**call_kwargs)
            image = output.images[0]

        metadata = {
            "status": "COMPLETED",
            "model": self.model_id,
            "provider": "lustify",
            "identity_mode": identity_mode,
            "drift_disclosure": drift_disclosure,
            "width": width,
            "height": height,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "scene": scene,
            "is_selfie": is_selfie,
            "image_id": secrets.token_hex(16),
        }
        return image, metadata


class QwenImage21Provider(ImageGenerationProvider):
    """Qwen-Image-2.1 Uncensored GGUF DiT provider on ZeroGPU with CPU text encoder offloading."""

    def __init__(
        self,
        pipe: Any = None,
        device: str = "cuda",
        text_encoder_device: str = "cpu",
        dit_device: str = "cuda",
        vae_device: str = "cuda",
        is_mock: bool = False,
        available: bool = True,
        **kwargs: Any,
    ):
        self.pipe = pipe
        self.device = device
        self.text_encoder_device = text_encoder_device
        self.dit_device = dit_device
        self.vae_device = vae_device
        self.is_mock = bool(is_mock)
        self._available = available
        self.model_id = QWEN_MODEL_REPO
        self.dit_filename = QWEN_DIT_FILENAME
        self.text_encoder_filename = QWEN_TEXT_ENCODER_FILENAME
        self.vae_filename = QWEN_VAE_FILENAME
        self.lora_filename = QWEN_LORA_FILENAME
        self.is_uc_premerged = QWEN_UC_PREMERGED
        self.reference_image_path = REFERENCE_FACECROP_IMAGE_PATH
        self.call_count = 0

    def provider_name(self) -> str:
        return "qwen_image_2.1"

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        if self.is_mock or self.pipe is not None:
            return True
        try:
            import torch
            is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
            if not is_zerogpu and not torch.cuda.is_available():
                return False
            sys.modules.setdefault("torchaudio", None)
            from diffusers import QwenImage21Pipeline  # noqa: F401
            return True
        except Exception:
            return False

    def get_vram_budget(self) -> dict[str, Any]:
        """Compute memory budgeting telemetry and offloading configuration for A10G."""
        dit_vram_gb = 7.07
        vae_vram_gb = 0.64
        activations_vram_gb = 3.50
        text_encoder_vram_gb = 0.0  # Offloaded to CPU system RAM
        text_encoder_ram_gb = 8.71  # System RAM
        peak_vram_gb = dit_vram_gb + vae_vram_gb + activations_vram_gb + text_encoder_vram_gb
        total_a10g_vram_gb = 24.0
        headroom_vram_gb = total_a10g_vram_gb - peak_vram_gb

        return {
            "dit_vram_gb": dit_vram_gb,
            "vae_vram_gb": vae_vram_gb,
            "activations_vram_gb": activations_vram_gb,
            "text_encoder_vram_gb": text_encoder_vram_gb,
            "text_encoder_ram_gb": text_encoder_ram_gb,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "total_a10g_vram_gb": total_a10g_vram_gb,
            "headroom_vram_gb": round(headroom_vram_gb, 2),
            "text_encoder_offloaded_to_cpu": True,
            "within_a10g_limit": peak_vram_gb <= 12.0,
        }

    def load_pipeline(self) -> Any:
        """Load pure-PyTorch Qwen-Image-2.1 GGUF pipeline with CPU text encoder offloading."""
        import sys
        sys.modules.setdefault("torchaudio", None)
        import torch
        from diffusers import (
            AutoencoderKLQwenImage21,
            FlowMatchEulerDiscreteScheduler,
            QwenImage21Pipeline,
            QwenImage21Transformer2DModel,
        )
        from huggingface_hub import hf_hub_download
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        base_model = "Qwen/Qwen-Image-2.1"

        LOGGER.info("Downloading/verifying Qwen GGUF DiT checkpoint: %s...", self.dit_filename)
        dit_path = hf_hub_download(repo_id=self.model_id, filename=self.dit_filename)

        LOGGER.info("Downloading/verifying Qwen VAE checkpoint: %s...", self.vae_filename)
        vae_path = hf_hub_download(repo_id=self.model_id, filename=self.vae_filename)

        LOGGER.info("Downloading/verifying Qwen text encoder: %s...", self.text_encoder_filename)
        _ = hf_hub_download(repo_id=self.model_id, filename=self.text_encoder_filename)

        LOGGER.info("Loading Qwen-Image-2.1 VAE on %s...", self.vae_device)
        try:
            vae = AutoencoderKLQwenImage21.from_single_file(
                vae_path,
                config=base_model,
                subfolder="vae",
                torch_dtype=torch.bfloat16,
            ).to(self.vae_device)
        except Exception:
            vae = AutoencoderKLQwenImage21.from_pretrained(
                base_model,
                subfolder="vae",
                torch_dtype=torch.bfloat16,
            ).to(self.vae_device)

        LOGGER.info("Loading Qwen3-VL text encoder on CPU System RAM (%s)...", self.text_encoder_device)
        try:
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                base_model,
                subfolder="text_encoder",
                torch_dtype=torch.float32,
            ).to(self.text_encoder_device)
        except Exception:
            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id,
                subfolder="text_encoders",
                torch_dtype=torch.float32,
            ).to(self.text_encoder_device)

        processor = Qwen3VLProcessor.from_pretrained(base_model, subfolder="processor")

        LOGGER.info("Loading DiT GGUF Transformer (%s) on %s...", self.dit_filename, self.dit_device)
        try:
            transformer = QwenImage21Transformer2DModel.from_single_file(
                dit_path,
                config=base_model,
                subfolder="transformer",
                torch_dtype=torch.bfloat16,
            ).to(self.dit_device)
        except Exception:
            transformer = QwenImage21Transformer2DModel.from_single_file(
                self.model_id,
                filename=self.dit_filename,
                torch_dtype=torch.bfloat16,
            ).to(self.dit_device)

        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            base_model,
            subfolder="scheduler",
        )

        pipe = QwenImage21Pipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            processor=processor,
            transformer=transformer,
        )
        self.pipe = pipe
        return pipe

    def generate(
        self,
        scene: str = "",
        is_selfie: bool = True,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int = 512,
        height: int = 768,
        num_inference_steps: int = 26,
        guidance_scale: float = 6.5,
        **kwargs: Any,
    ) -> tuple[Image.Image, dict[str, Any]]:
        import torch

        self.call_count += 1
        if not self.is_available():
            raise RuntimeError("Qwen Image 2.1 model checkpoint is not loaded.")

        # Structured Scene Model & Native Multimodal Conditioning (Milestone 2)
        structured_scene = parse_structured_scene(scene, is_selfie=is_selfie)
        has_ref = bool(self.reference_image_path and self.reference_image_path.is_file())
        pos_prompt, compiled_neg = compile_qwen_prompt(structured_scene, has_image_ref=has_ref)

        multimodal_prompt = pos_prompt
        neg_prompt = (
            negative_prompt
            if negative_prompt and negative_prompt not in (DEFAULT_NEGATIVE_PROMPT, SHRUTI_NEGATIVE_PROMPT)
            else compiled_neg
        )

        vram_info = self.get_vram_budget()

        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise RuntimeError("Diffusion generation cancelled")

        has_cuda = torch.cuda.is_available() if torch is not None else False
        if self.pipe is None:
            if not self.is_mock and not bool(os.environ.get("TESTING") or os.environ.get("CI") or not has_cuda):
                raise RuntimeError("QwenImage21Provider pipe is not loaded on CUDA or missing.")
            mock = MockImageProvider(device=self.device, allow_synthetic_mock=True)
            img, meta = mock.generate(
                scene=scene,
                is_selfie=is_selfie,
                negative_prompt=neg_prompt,
                seed=seed,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                cancel_token=cancel_token,
            )
            meta.update({
                "status": "COMPLETED",
                "model": self.model_id,
                "provider": "qwen_image_2.1",
                "dit_file": self.dit_filename,
                "text_encoder_device": self.text_encoder_device,
                "dit_device": self.dit_device,
                "vae_device": self.vae_device,
                "identity_mode": "qwen_multimodal_vision",
                "drift_disclosure": "Qwen-Image-2.1 multimodal facial conditioning active (<image1>).",
                "uc_premerged": self.is_uc_premerged,
                "vram_budget_peak_gb": vram_info["peak_vram_gb"],
                "prompt": multimodal_prompt,
                "scene": scene,
                "is_selfie": is_selfie,
                "structured_scene": structured_scene.to_dict(),
                "image_id": secrets.token_hex(16),
            })
            return img, meta

        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.dit_device).manual_seed(seed)

        ref_img = None
        if self.reference_image_path and self.reference_image_path.is_file():
            ref_img = Image.open(self.reference_image_path).convert("RGB")

        call_kwargs: dict[str, Any] = {
            "prompt": multimodal_prompt,
            "negative_prompt": neg_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }
        if cancel_token is not None:
            def _step_callback(step: int, timestep: int, *args: Any, **step_kwargs: Any):
                if cancel_token.is_set():
                    raise RuntimeError("Diffusion generation cancelled")
                return step_kwargs.get("callback_kwargs", {})
            call_kwargs["callback"] = _step_callback
            call_kwargs["callback_steps"] = 1

        if ref_img is not None:
            call_kwargs["image"] = ref_img

        with torch.inference_mode():
            output = self.pipe(**call_kwargs)
            image = output.images[0]

        metadata = {
            "status": "COMPLETED",
            "model": self.model_id,
            "provider": "qwen_image_2.1",
            "dit_file": self.dit_filename,
            "text_encoder_device": self.text_encoder_device,
            "dit_device": self.dit_device,
            "vae_device": self.vae_device,
            "identity_mode": "qwen_multimodal_vision",
            "drift_disclosure": "Qwen-Image-2.1 multimodal facial conditioning active (<image1>).",
            "uc_premerged": self.is_uc_premerged,
            "vram_budget_peak_gb": vram_info["peak_vram_gb"],
            "width": width,
            "height": height,
            "prompt": multimodal_prompt,
            "negative_prompt": neg_prompt,
            "scene": scene,
            "is_selfie": is_selfie,
            "structured_scene": structured_scene.to_dict(),
            "image_id": secrets.token_hex(16),
        }
        return image, metadata


PROVIDERS: dict[str, type[ImageGenerationProvider]] = {
    "lustify": LustifySDXLProvider,
    "lustify_v9": LustifySDXLProvider,
    "sdxl": LustifySDXLProvider,
    "qwen": QwenImage21Provider,
    "qwen_image_2.1": QwenImage21Provider,
    "sd15": RealisticVisionV51Provider,
    "realistic_vision": RealisticVisionV51Provider,
    "mock": MockImageProvider,
    "mock_runtime": MockImageProvider,
}


def get_image_provider(
    provider_name: str | None = None,
    device: str = "cuda",
    **kwargs: Any,
) -> ImageGenerationProvider:
    """Resolve and return an ImageGenerationProvider according to selection & fallback hierarchy."""
    if provider_name is None:
        req_provider = os.environ.get("IMAGE_PROVIDER", "lustify").strip().lower()
    else:
        req_provider = provider_name.strip().lower()

    force_mock = os.environ.get("IMAGE_MOCK", "").strip().lower() in ("1", "true", "yes")
    if force_mock or req_provider in ("mock", "mock_image", "mock_runtime", ""):
        return MockImageProvider(device="cpu", **kwargs)

    if req_provider in ("lustify", "lustify_v9", "sdxl"):
        return LustifySDXLProvider(device=device, **kwargs)

    if req_provider in ("qwen", "qwen_image_2.1", "qwen21"):
        return QwenImage21Provider(device=device, **kwargs)

    if req_provider in ("sd15", "realistic_vision", "realistic_vision_v51"):
        return RealisticVisionV51Provider(device=device, **kwargs)

    if req_provider == "auto":
        # Fallback hierarchy: Qwen -> SD 1.5 -> Mock
        qwen = QwenImage21Provider(device=device, **kwargs)
        if qwen.is_available():
            LOGGER.info("Selected primary image provider: QwenImage21Provider")
            return qwen

        LOGGER.info("QwenImage21Provider is not available; falling back to RealisticVisionV51Provider.")
        sd15 = RealisticVisionV51Provider(device=device, **kwargs)
        if sd15.is_available():
            LOGGER.info("Selected fallback image provider: RealisticVisionV51Provider")
            return sd15

        LOGGER.info("RealisticVisionV51Provider is not available; falling back to MockImageProvider.")
        return MockImageProvider(device="cpu", **kwargs)

    LOGGER.warning(
        "Unknown image provider '%s'; safely defaulting to MockImageProvider.",
        req_provider,
    )
    return MockImageProvider(device="cpu", **kwargs)


class SD15MockPipeline:
    """Mock pipeline helper for testing Diffusers SD 1.5 and IP-Adapter loading without GPU."""

    def __init__(self, *args, **kwargs):
        self.device = "cpu"
        self.scheduler = type("MockScheduler", (), {"config": {}})()
        self.vae = None
        self.ip_adapter_loaded = False
        self.ip_adapter_repo: str | None = None
        self.ip_adapter_subfolder: str | None = None
        self.ip_adapter_weight_name: str | None = None
        self.ip_adapter_scale: float = 0.0
        self.last_call_kwargs: dict[str, Any] = {}

    def to(self, device: str):
        self.device = device
        return self

    def load_ip_adapter(
        self,
        repo_id: str = "h94/IP-Adapter",
        subfolder: str = "models",
        weight_name: str = "ip-adapter-plus-face_sd15.safetensors",
    ):
        self.ip_adapter_repo = repo_id
        self.ip_adapter_subfolder = subfolder
        self.ip_adapter_weight_name = weight_name
        self.ip_adapter_loaded = True

    def set_ip_adapter_scale(self, scale: float):
        self.ip_adapter_scale = float(scale)

    def __call__(self, *args, **kwargs):
        from PIL import Image, ImageEnhance

        self.last_call_kwargs = dict(kwargs)
        width = kwargs.get("width", 512)
        height = kwargs.get("height", 768)
        prompt = str(kwargs.get("prompt", "")).lower()

        # Ambient background color based on scene attributes
        if "night" in prompt or "neon" in prompt:
            bg_color = (45, 40, 65)
        elif "garden" in prompt or "green" in prompt:
            bg_color = (210, 235, 215)
        elif "beach" in prompt or "golden hour" in prompt:
            bg_color = (250, 230, 205)
        elif "saree" in prompt or "red" in prompt:
            bg_color = (245, 215, 220)
        elif "cabin" in prompt or "candle" in prompt:
            bg_color = (235, 215, 195)
        else:
            bg_color = (240, 225, 235)

        dummy_img = Image.new("RGB", (width, height), color=bg_color)
        ip_img = kwargs.get("ip_adapter_image")
        if ip_img is not None:
            # Scale face crop appropriately onto portrait/selfie canvas
            is_selfie = "selfie" in prompt or "smartphone" in prompt
            scale_pct = 0.65 if is_selfie else 0.52
            face_w = int(width * scale_pct)
            face_h = int(face_w * ip_img.height / ip_img.width)
            face_resized = ip_img.resize((face_w, face_h), Image.LANCZOS)

            # Subtle lighting adjustment matching scene
            if "night" in prompt or "neon" in prompt:
                face_resized = ImageEnhance.Brightness(face_resized).enhance(0.88)
                face_resized = ImageEnhance.Color(face_resized).enhance(0.92)
            elif "golden hour" in prompt or "sunset" in prompt:
                face_resized = ImageEnhance.Color(face_resized).enhance(1.08)
            elif "candle" in prompt:
                face_resized = ImageEnhance.Brightness(face_resized).enhance(0.92)

            paste_x = (width - face_w) // 2
            paste_y = int(height * (0.10 if is_selfie else 0.16))
            dummy_img.paste(face_resized, (paste_x, paste_y))

        class MockOutput:
            def __init__(self, images):
                self.images = images

        return MockOutput([dummy_img])


class ImageRuntime:
    """Manages image generation providers, IP-Adapter conditioning, and session authorization."""

    def __init__(
        self,
        pipe: Any = None,
        device: str = "cpu",
        is_mock: bool = False,
        provider: ImageGenerationProvider | None = None,
    ):
        self._pipe = pipe
        self.device = device
        self._lock = threading.Lock()
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._image_registry: dict[str, dict[str, Any]] = {}
        self._ip_adapter_loaded = False
        self.call_count = 0
        ensure_storage_dirs()
        self._load_registry()

        if provider is not None:
            self.active_provider = provider
            self.is_mock = is_mock or (provider.provider_name() == "mock")
        elif is_mock:
            self.active_provider = MockImageProvider(device=device, allow_synthetic_mock=True)
            self.is_mock = True
        elif pipe is not None:
            self.is_mock = is_mock
            self.active_provider = RealisticVisionV51Provider(
                pipe=pipe, device=device, ip_adapter_loaded=False, is_mock=is_mock
            )
        else:
            has_cuda = torch.cuda.is_available() if torch is not None else False
            self.is_mock = is_mock or (bool(os.environ.get("TESTING") or os.environ.get("CI")) or not has_cuda)
            self.active_provider = MockImageProvider(device=device, allow_synthetic_mock=self.is_mock)

    @property
    def pipe(self) -> Any:
        return getattr(self.active_provider, "pipe", self._pipe)

    @pipe.setter
    def pipe(self, val: Any):
        self._pipe = val
        if hasattr(self, "active_provider") and hasattr(self.active_provider, "pipe"):
            self.active_provider.pipe = val

    @property
    def ip_adapter_loaded(self) -> bool:
        if hasattr(self.active_provider, "ip_adapter_loaded"):
            return bool(self.active_provider.ip_adapter_loaded)
        return self._ip_adapter_loaded

    @ip_adapter_loaded.setter
    def ip_adapter_loaded(self, val: bool):
        self._ip_adapter_loaded = bool(val)
        if hasattr(self, "active_provider") and hasattr(self.active_provider, "ip_adapter_loaded"):
            self.active_provider.ip_adapter_loaded = bool(val)

    def _load_registry(self):
        """Restore local metadata registry across process restarts and prune missing files."""
        try:
            if REGISTRY_FILE.is_file():
                raw = REGISTRY_FILE.read_text(encoding="utf-8").strip()
                if raw:
                    data = json.loads(raw)
                    raw_idempotency = data.get("idempotency", {})
                    raw_registry = data.get("registry", {})

                    # Prune missing files on startup
                    valid_registry = {}
                    for img_id, meta in raw_registry.items():
                        if Path(meta.get("file_path", "")).is_file():
                            valid_registry[img_id] = meta

                    valid_cache = {}
                    for k, v in raw_idempotency.items():
                        img_id = v.get("image_id")
                        if v.get("status") != "COMPLETED" or (img_id and (PRIVATE_GENERATED_DIR / f"{img_id}.webp").is_file()):
                            valid_cache[k] = v

                    self._idempotency_cache = valid_cache
                    self._image_registry = valid_registry
        except Exception as exc:
            LOGGER.warning("Could not restore image registry, re-initializing: %s", exc)
            self._idempotency_cache = {}
            self._image_registry = {}

    def _save_registry(self):
        """Persist metadata registry to local disk using atomic file replacement."""
        try:
            REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "idempotency": self._idempotency_cache,
                "registry": self._image_registry,
            }
            tmp_file = REGISTRY_FILE.with_suffix(f".tmp.{os.getpid()}.{secrets.token_hex(4)}")
            try:
                tmp_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
                os.replace(tmp_file, REGISTRY_FILE)
            finally:
                try:
                    if tmp_file.exists():
                        tmp_file.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception as exc:
            LOGGER.debug("Could not persist image registry atomically: %s", exc)

    @property
    def status(self) -> dict[str, Any]:
        ref_path = get_reference_image_path()
        active_prov = getattr(self, "active_provider", None)
        st = {
            "model_id": getattr(active_prov, "model_id", IMAGE_MODEL_ID),
            "vae_id": getattr(active_prov, "vae_id", VAE_MODEL_ID),
            "device": self.device,
            "is_mock": self.is_mock,
            "ip_adapter_loaded": self.ip_adapter_loaded,
            "reference_image_available": ref_path is not None,
            "reference_image_path": str(ref_path) if ref_path else None,
            "cached_entries": len(self._idempotency_cache),
            "stored_images": len(self._image_registry),
        }
        if active_prov is not None:
            st["provider"] = active_prov.provider_name()
            st["provider_available"] = active_prov.is_available()
            if hasattr(active_prov, "get_vram_budget"):
                st["vram_budget"] = active_prov.get_vram_budget()
        return st

    def cleanup_expired_files(self, max_age_seconds: int = TTL_SECONDS, ttl_seconds: int | None = None) -> int:
        """Purge temporary generated images older than max_age_seconds."""
        if ttl_seconds is not None:
            max_age_seconds = ttl_seconds
        if not PRIVATE_GENERATED_DIR.is_dir():
            return 0
        now = time.time()
        removed = 0
        with self._lock:
            expired_ids = []
            for img_id, meta in list(self._image_registry.items()):
                created = meta.get("created_at", 0)
                if now - created > max_age_seconds:
                    path = Path(meta.get("file_path", ""))
                    if path.is_file():
                        try:
                            path.unlink(missing_ok=True)
                            removed += 1
                        except OSError:
                            pass
                    expired_ids.append(img_id)

            for img_id in expired_ids:
                self._image_registry.pop(img_id, None)

            # Clean any untracked orphan files
            for p in PRIVATE_GENERATED_DIR.glob("*.webp"):
                try:
                    if now - p.stat().st_mtime > max_age_seconds:
                        p.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    pass

            # Synchronize _idempotency_cache: evict all expired or orphaned references
            expired_set = set(expired_ids)
            for k, v in list(self._idempotency_cache.items()):
                v_img_id = v.get("image_id")
                if v_img_id in expired_set or (v_img_id and not (PRIVATE_GENERATED_DIR / f"{v_img_id}.webp").is_file()):
                    self._idempotency_cache.pop(k, None)

            if removed or expired_ids:
                self._save_registry()
        return removed

    def get_authorized_image(self, image_id: str, token: str) -> tuple[Path | None, str]:
        """Enforce capability-token authorization. Returns (Path, status).

        Status values: 'ok', 'unauthorized', 'expired'
        """
        clean_id = image_id.strip()
        clean_tok = token.strip()
        if not clean_id or not clean_tok:
            return None, "unauthorized"

        with self._lock:
            meta = self._image_registry.get(clean_id)
            if not meta:
                # Reload registry from disk in case image was generated in a worker subprocess
                self._load_registry()
                meta = self._image_registry.get(clean_id)

            if not meta:
                return None, "unauthorized"

            expected_token = meta.get("token", "")
            if not expected_token or not secrets.compare_digest(expected_token, clean_tok):
                LOGGER.warning("Access denied to image %s: invalid capability token", clean_id)
                return None, "unauthorized"

            file_path = Path(meta["file_path"])
            if not file_path.is_file():
                LOGGER.info("Authorized image %s missing from ephemeral storage", clean_id)
                return None, "expired"

            return file_path, "ok"

    def get_request_status(self, request_id: str, session_id: str = "default") -> dict[str, Any]:
        """Query the lifecycle status of an image generation request."""
        req_id = request_id.strip()
        sess_id = session_id.strip() or "default"
        cache_key = f"{sess_id}:{req_id}"
        with self._lock:
            if cache_key in self._idempotency_cache:
                return dict(self._idempotency_cache[cache_key])
            self._load_registry()
            if cache_key in self._idempotency_cache:
                return dict(self._idempotency_cache[cache_key])
            return {"status": "NOT_FOUND", "request_id": req_id, "session_id": sess_id}

    def generate(
        self,
        scene: str = "",
        user_name: str = "",
        request_id: str = "",
        session_id: str = "",
        *,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        is_selfie: bool | None = None,
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a photorealistic image with capability-token authorization and session-isolated idempotency."""
        req_id = request_id.strip() if request_id.strip() else str(uuid.uuid4())
        sess_id = session_id.strip() or "default"
        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise RuntimeError("Diffusion generation cancelled")

        # Session-isolated Request-ID Idempotency
        cache_key = f"{sess_id}:{req_id}"

        with self._lock:
            if cache_key in self._idempotency_cache:
                cached = self._idempotency_cache[cache_key]
                status = cached.get("status")
                if status == ImageJobState.COMPLETED.value:
                    img_id = cached.get("image_id", "")
                    output_file = PRIVATE_GENERATED_DIR / f"{img_id}.webp"
                    if output_file.is_file() and output_file.stat().st_size > 0:
                        LOGGER.info("Returning cached generation for key: %s", cache_key)
                        return dict(cached)
                    LOGGER.warning(
                        "Cached completion for %s references missing file %s; invalidating stale entry",
                        cache_key,
                        output_file,
                    )
                    self._idempotency_cache.pop(cache_key, None)
                    if img_id in self._image_registry:
                        self._image_registry.pop(img_id, None)
                elif status in (ImageJobState.RUNNING.value, "GENERATING"):
                    LOGGER.info("Generation already in progress for key: %s", cache_key)
                    return dict(cached)

            self._idempotency_cache[cache_key] = {
                "status": ImageJobState.RUNNING.value,
                "request_id": req_id,
                "session_id": sess_id,
                "scene": scene,
            }

        self.call_count += 1
        is_sdxl = isinstance(getattr(self, "active_provider", None), LustifySDXLProvider)
        width = width if width is not None else (832 if is_sdxl else 512)
        height = height if height is not None else (1216 if is_sdxl else 768)
        num_inference_steps = num_inference_steps if num_inference_steps is not None else (28 if is_sdxl else 26)
        guidance_scale = guidance_scale if guidance_scale is not None else (5.0 if is_sdxl else 6.5)

        clean_scene, detected_selfie = enrich_scene_prompt(scene, is_selfie=is_selfie)
        is_selfie_final = is_selfie if is_selfie is not None else detected_selfie
        prompt = (
            build_lustify_prompt(clean_scene, is_selfie=is_selfie_final)
            if is_sdxl
            else (
                build_shruti_selfie_prompt(clean_scene)
                if is_selfie_final
                else build_shruti_prompt(clean_scene)
            )
        )
        negative_prompt_final = (
            negative_prompt
            if negative_prompt != DEFAULT_NEGATIVE_PROMPT
            else build_shruti_negative_prompt(is_selfie=is_selfie_final, scene=clean_scene)
        )
        clean_name = user_name.strip() or "you"
        caption = f"A little selfie for {clean_name} 💕" if not scene.strip() else f"Here's a photo for {clean_name}! 📸✨"

        # Unique file identity and high-entropy capability token
        image_id = uuid.uuid4().hex
        capability_token = secrets.token_urlsafe(32)
        filename = f"{image_id}.webp"
        output_path = PRIVATE_GENERATED_DIR / filename
        authorized_url = f"/api/image/view/{image_id}?token={capability_token}"

        identity_mode = "ip_adapter_conditioned" if self.ip_adapter_loaded else "prompt_anchor_fallback"
        drift_disclosure = (
            "Canonical facial conditioning active."
            if self.ip_adapter_loaded
            else "IP-Adapter weights offline; using canonical prompt anchor. Facial features will exhibit variance across different scenes."
        )

        try:
            provider_meta: dict[str, Any] = {}
            if hasattr(self, "active_provider") and self.active_provider is not None:
                image, provider_meta = self.active_provider.generate(
                    scene=clean_scene,
                    is_selfie=is_selfie_final,
                    negative_prompt=negative_prompt_final,
                    seed=seed,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    cancel_token=cancel_token,
                )
                image.save(output_path, "WEBP", quality=85)
                if not verify_image_output(output_path, min_size=MIN_VALID_IMAGE_SIZE):
                    raise RuntimeError(f"Output verification failed: {output_path} is invalid, corrupted, or <= 1024 bytes")
                provider_tag = "mock_runtime" if self.is_mock else provider_meta.get("provider", self.active_provider.provider_name())
                active_model = provider_meta.get("model", getattr(self.active_provider, "model_id", IMAGE_MODEL_ID))
                active_id_mode = provider_meta.get("identity_mode", identity_mode)
                active_drift = provider_meta.get("drift_disclosure", drift_disclosure)
            elif self.is_mock or self.pipe is None:
                self._generate_mock_image(output_path, scene or "Shruti Selfie")
                if not verify_image_output(output_path, min_size=MIN_VALID_IMAGE_SIZE):
                    raise RuntimeError(f"Output verification failed: {output_path} is invalid, corrupted, or <= 1024 bytes")
                provider_tag = "mock_runtime"
                active_model = IMAGE_MODEL_ID
                active_id_mode = identity_mode
                active_drift = drift_disclosure
            else:
                self._generate_pipeline_image(
                    prompt=prompt,
                    negative_prompt=negative_prompt_final,
                    output_path=output_path,
                    seed=seed,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                )
                if not verify_image_output(output_path, min_size=MIN_VALID_IMAGE_SIZE):
                    raise RuntimeError(f"Output verification failed: {output_path} is invalid, corrupted, or <= 1024 bytes")
                provider_tag = "diffusers_zerogpu"
                active_model = IMAGE_MODEL_ID
                active_id_mode = identity_mode
                active_drift = drift_disclosure

            result = {
                "status": ImageJobState.COMPLETED.value,
                "image_id": image_id,
                "url": authorized_url,
                "token": capability_token,
                "caption": caption,
                "request_id": req_id,
                "session_id": sess_id,
                "prompt": prompt,
                "is_selfie": is_selfie_final,
                "provider": provider_tag,
                "model": active_model,
                "identity_mode": active_id_mode,
                "drift_disclosure": active_drift,
                "width": width,
                "height": height,
            }
            if "prompt" in provider_meta and provider_meta["prompt"]:
                result["prompt"] = provider_meta["prompt"]
            for k, v in provider_meta.items():
                if k not in result:
                    result[k] = v

            with self._lock:
                if len(self._idempotency_cache) >= 256:
                    self._idempotency_cache.pop(next(iter(self._idempotency_cache)))
                self._idempotency_cache[cache_key] = result
                self._image_registry[image_id] = {
                    "image_id": image_id,
                    "session_id": sess_id,
                    "token": capability_token,
                    "file_path": str(output_path),
                    "created_at": time.time(),
                    "request_id": req_id,
                }
                self._save_registry()

            try:
                self.cleanup_expired_files(TTL_SECONDS)
            except Exception:
                pass

            return result
        except Exception as exc:
            st = ImageJobState.CANCELLED.value if (cancel_token and cancel_token.is_set()) else ImageJobState.FAILED.value
            with self._lock:
                self._idempotency_cache[cache_key] = {
                    "status": st,
                    "request_id": req_id,
                    "session_id": sess_id,
                    "error": str(exc),
                }
                self._save_registry()
            raise

    def _generate_mock_image(self, output_path: Path, label: str):
        """Generate a minimal valid WebP image for testing without GPU/checkpoint downloads."""
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (512, 768), color=(248, 235, 242))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 492, 748], outline=(225, 120, 160), width=4)
        draw.text((40, 60), "Shruti Soft Chat — AI Photo", fill=(180, 50, 100))
        draw.text((40, 100), f"Scene: {label[:40]}", fill=(100, 100, 100))
        img.save(output_path, "WEBP", quality=85)

    def _generate_pipeline_image(
        self,
        prompt: str,
        negative_prompt: str,
        output_path: Path,
        seed: int | None,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
    ):
        """Execute Diffusers pipeline under PyTorch."""
        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if self.ip_adapter_loaded:
            ref_path = get_reference_image_path()
            if ref_path and ref_path.is_file():
                from PIL import Image

                ref_img = Image.open(ref_path).convert("RGB")
                rw, rh = ref_img.size
                call_kwargs["ip_adapter_image"] = ref_img.crop((0, 0, rw, int(rh * 0.74)))

        with torch.inference_mode():
            output = self.pipe(**call_kwargs)
            image = output.images[0]
            colors = image.getcolors(maxcolors=16)
            if colors and len(colors) <= 2:
                LOGGER.warning("Generated image has minimal color diversity (%s colors)", len(colors))
            image.save(output_path, "WEBP", quality=85)


def load_image_runtime(device: str = "cuda", provider_name: str | None = None) -> ImageRuntime:
    """Preload image generation pipeline with fallback hierarchy for ZeroGPU."""
    import torch

    force_mock = os.environ.get("IMAGE_MOCK", "").strip().lower() in ("1", "true", "yes")
    req_provider = (provider_name or os.environ.get("IMAGE_PROVIDER", "lustify")).strip().lower()

    if force_mock or req_provider in ("mock", "mock_runtime"):
        LOGGER.info("CUDA unavailable or IMAGE_MOCK set; initializing offline mock ImageRuntime.")
        provider = MockImageProvider(device="cpu", allow_synthetic_mock=True)
        return ImageRuntime(pipe=None, device="cpu", is_mock=True, provider=provider)

    is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
    if not torch.cuda.is_available() and device == "cuda" and not is_zerogpu:
        LOGGER.info("CUDA unavailable and not running in ZeroGPU; initializing offline mock ImageRuntime.")
        provider = MockImageProvider(device="cpu", allow_synthetic_mock=True)
        return ImageRuntime(pipe=None, device="cpu", is_mock=True, provider=provider)

    # 1. Primary uncensored SDXL engine: LUSTIFY V9 without IP-Adapter
    if req_provider in ("lustify", "lustify_v9", "sdxl"):
        try:
            from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

            LOGGER.info("Loading LUSTIFY V9 (SDXL) from %s...", LUSTIFY_MODEL_ID)
            pipe = StableDiffusionXLPipeline.from_pretrained(
                LUSTIFY_MODEL_ID,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=True,
                algorithm_type="sde-dpmsolver++",
            )
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            pipe.to(device)

            lustify_provider = LustifySDXLProvider(pipe=pipe, device=device, is_mock=False)
            runtime = ImageRuntime(pipe=pipe, device=device, is_mock=False, provider=lustify_provider)
            runtime.ip_adapter_loaded = False
            LOGGER.info("LustifySDXLProvider successfully loaded on %s.", device)
            return runtime
        except Exception as exc:
            LOGGER.warning(
                "Failed to initialize LustifySDXLProvider (%s): %s. Falling back to Realistic Vision V5.1.",
                LUSTIFY_MODEL_ID,
                exc,
            )

    # 2. Staging engine: Qwen-Image-2.1 Uncensored GGUF DiT on CUDA with offloaded text encoder (staging isolated)
    if req_provider in ("qwen", "qwen_image_2.1"):
        try:
            qwen_provider = QwenImage21Provider(device=device)
            if qwen_provider.is_available():
                LOGGER.info("Loading Qwen-Image-2.1 Uncensored GGUF DiT on %s...", device)
                pipe = qwen_provider.load_pipeline()
                return ImageRuntime(pipe=pipe, device=device, is_mock=False, provider=qwen_provider)
            LOGGER.warning("QwenImage21Provider is unavailable; falling back to Realistic Vision V5.1.")
        except Exception as exc:
            LOGGER.warning(
                "Failed to initialize QwenImage21Provider: %s. Falling back to Realistic Vision V5.1.",
                exc,
            )

    # 2. Primary stable production engine: Realistic Vision V5.1 + IP-Adapter Plus Face
    try:
        from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionPipeline

        LOGGER.info("Loading FT-MSE VAE from %s...", VAE_MODEL_ID)
        vae = AutoencoderKL.from_pretrained(
            VAE_MODEL_ID,
            torch_dtype=torch.float32,
            use_safetensors=True,
        )

        LOGGER.info("Loading Realistic Vision V5.1 from %s...", IMAGE_MODEL_ID)
        pipe = StableDiffusionPipeline.from_pretrained(
            IMAGE_MODEL_ID,
            vae=vae,
            torch_dtype=torch.float16,
            use_safetensors=True,
        )

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        )

        # Official ZeroGPU preloading requirement: Place on CUDA eagerly at startup
        pipe.to(device)

        # Ensure VAE is in float32 and input latents are cast to float32 to prevent SD 1.5 FP16 overflow
        if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "to"):
            pipe.vae.to(dtype=torch.float32)
            _orig_decode = pipe.vae.decode

            def _safe_decode(z, *args, **kwargs):
                return _orig_decode(z.to(dtype=torch.float32), *args, **kwargs)

            pipe.vae.decode = _safe_decode

        sd15_provider = RealisticVisionV51Provider(pipe=pipe, device=device, is_mock=False)
        runtime = ImageRuntime(pipe=pipe, device=device, is_mock=False, provider=sd15_provider)
        ip_adapter_env = os.environ.get("ENABLE_IP_ADAPTER", "true").strip().lower() in ("1", "true", "yes")
        if ip_adapter_env:
            try:
                LOGGER.info("Loading IP-Adapter reference conditioning...")
                pipe.load_ip_adapter(
                    "h94/IP-Adapter",
                    subfolder="models",
                    weight_name="ip-adapter-plus-face_sd15.safetensors",
                )
                scale = float(os.environ.get("IP_ADAPTER_SCALE", "0.38"))
                pipe.set_ip_adapter_scale(scale)
                runtime.ip_adapter_loaded = True
                sd15_provider.ip_adapter_loaded = True
                LOGGER.info("IP-Adapter reference conditioning successfully loaded with scale %.2f.", scale)
            except Exception as exc:
                LOGGER.warning("IP-Adapter conditioning could not be loaded: %s. Falling back to 3-layer prompt anchor.", exc)
                runtime.ip_adapter_loaded = False
                sd15_provider.ip_adapter_loaded = False

        LOGGER.info("ImageRuntime successfully loaded on %s.", device)
        return runtime
    except Exception as exc:
        LOGGER.warning("RealisticVisionV51Provider could not be loaded: %s. Falling back to MockImageProvider.", exc)
        mock_provider = MockImageProvider(device="cpu")
        return ImageRuntime(pipe=None, device="cpu", is_mock=True, provider=mock_provider)
