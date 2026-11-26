"""Native Diffusers image generation backend for MOSS-Image-SFT, Qwen-Image-2.1, and Realistic Vision V5.1 on ZeroGPU.

Provides:
- ImageGenerationProvider hierarchy: MOSSImageProvider, QwenImage21Provider, RealisticVisionV51Provider, MockImageProvider.
- OpenMOSS-Team/MOSS-Image-SFT with MOSSLoRALoader (MultiLoRALinear FP32 accumulation), MOSSImageEditPatch (armV5),
  and optional DiT checkpoint swaps on ZeroGPU large (48 GB) with CPU-offload fallback.
- Qwen-Image-2.1 Uncensored GGUF DiT (Q8_0) on CUDA with CPU-offloaded Qwen3-VL text encoder.
- Selectable provider hierarchy (default moss; auto -> qwen -> sd15 -> mock).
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


class GenerationCancelled(RuntimeError):
    """Raised when an image generation run is cancelled before or during execution."""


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
MOSS_MODEL_ID = "OpenMOSS-Team/MOSS-Image-SFT"

# Complete MOSS-Image-SFT LoRA, Edit Adapter, and Opt-In Checkpoint Registry
MOSS_ASSET_REGISTRY: dict[str, dict[str, Any]] = {
    # Hugging Face LoRAs & Edit Adapter
    "nsfw_uncensored": {
        "key": "nsfw_uncensored",
        "source": "hf",
        "repo_id": "axiomofmind/Moss-image-nsfw-uncensored-lora",
        "filename": "pytorch_lora_weights.safetensors",
        "kind": "lora",
        "group": "style",
        "scale": 0.9,
        "trigger": "moss_xvstyle",
        "role": "Uncensored NSFW LoRA",
    },
    "beauty": {
        "key": "beauty",
        "source": "hf",
        "repo_id": "axiomofmind/Moss-image-beauty-lora",
        "filename": "pytorch_lora_weights.safetensors",
        "kind": "lora",
        "group": "style",
        "scale": 0.6,
        "trigger": "moss_beauty_style",
        "role": "Beauty aesthetic LoRA (prompt-only; incompatible with armV5)",
    },
    "armV5": {
        "key": "armV5",
        "source": "hf",
        "repo_id": "akhaliq/MOSS-Image-Edit-HQ",
        "filename": "weights/armV5/armV5.safetensors",
        "kind": "edit_lora",
        "group": "identity",
        "scale": 0.85,
        "trigger": "",
        "role": "Selfie/Identity-Locked Reference Edit LoRA (Picture 1: + ref_latents)",
    },
    # Civitai.red Turbo DMD LoRAs (3006599)
    "turbo_4step_v2_f32": {
        "key": "turbo_4step_v2_f32",
        "source": "civitai",
        "model_id": 3006599,
        "version_id": 3414934,
        "file_id": 3307673,
        "filename": "moss_image_sft_4step_v2.0.safetensors",
        "kind": "lora",
        "group": "turbo",
        "steps": 4,
        "cfg": 1.0,
        "uncond_skip_layers": (),
        "scale": 1.0,
        "trigger": "",
        "role": "Primary 4-step F32 DMD Turbo LoRA",
    },
    "turbo_4step_v2_bf16": {
        "key": "turbo_4step_v2_bf16",
        "source": "civitai",
        "model_id": 3006599,
        "version_id": 3414934,
        "file_id": 3307675,
        "filename": "moss_image_sft_4_steps_lora_v2_600_avg_rank_72_bf16.safetensors",
        "kind": "lora",
        "group": "turbo",
        "steps": 4,
        "cfg": 1.0,
        "uncond_skip_layers": (),
        "scale": 1.0,
        "trigger": "",
        "role": "4-step BF16 dynamic-rank Turbo LoRA",
    },
    "turbo_8step_latest_f32": {
        "key": "turbo_8step_latest_f32",
        "source": "civitai",
        "model_id": 3006599,
        "version_id": 3478963,
        "file_id": 3384942,
        "filename": "MOSS_Image_SFT_8_steps_dmd_Latest.safetensors",
        "kind": "lora",
        "group": "turbo",
        "steps": 8,
        "cfg": 1.0,
        "uncond_skip_layers": (),
        "scale": 0.7,
        "trigger": "",
        "default": True,
        "role": "Default 8-step F32 DMD Latest Turbo LoRA",
    },
    "turbo_8step_dmd2_f32": {
        "key": "turbo_8step_dmd2_f32",
        "source": "civitai",
        "model_id": 3006599,
        "version_id": 3420002,
        "file_id": 3313796,
        "filename": "lodestones-8-steps-dmd2-lora.safetensors",
        "kind": "lora",
        "group": "turbo",
        "steps": 8,
        "cfg": 1.0,
        "uncond_skip_layers": (),
        "scale": 1.0,
        "trigger": "",
        "role": "8-step F32 DMD2 v2 Turbo LoRA",
    },
    # Civitai.red Realism Enhancer LoRA (3023438, 41 layers, omits Layer 22)
    "realism_enhancer": {
        "key": "realism_enhancer",
        "source": "civitai",
        "model_id": 3023438,
        "version_id": 3433342,
        "file_id": 3329740,
        "filename": "Moss-RealismEnhancer-V1.safetensors",
        "kind": "lora",
        "group": "realism",
        "scale": 0.75,
        "trigger": "",
        "role": "Realism Enhancer LoRA (41 layers, no L22)",
    },
    # Civitai.red Sarcastic TOFU Outfit & Style LoRAs (41 layers, omit Layer 22)
    "patakha_koli_dress": {
        "key": "patakha_koli_dress",
        "source": "civitai",
        "model_id": 3044092,
        "version_id": 3460396,
        "file_id": 3362350,
        "filename": "Patakha_Koli_Moss_v1.safetensors",
        "kind": "lora",
        "group": "outfit",
        "scale": 0.8,
        "trigger": "Patakha_Koli_Dress, a Strapless Low Cut Knot Front Indian Style Bandeau Bikini Top Choli paired with a mini Koli Saree",
        "role": "Sarcastic TOFU Patakha Koli Dress LoRA",
    },
    "choli_and_saya": {
        "key": "choli_and_saya",
        "source": "civitai",
        "model_id": 3044232,
        "version_id": 3460555,
        "file_id": 3362545,
        "filename": "Choli_Saya_Moss_v1.safetensors",
        "kind": "lora",
        "group": "outfit",
        "scale": 0.8,
        "trigger": "Choli_&_Saya, wearing a Choli Indian Style Blouse and a Saya Indian Style Petticoat, Sleeveless",
        "role": "Sarcastic TOFU Choli & Saya LoRA",
    },
    "desi_sensual_vibes": {
        "key": "desi_sensual_vibes",
        "source": "civitai",
        "model_id": 3062590,
        "version_id": 3485948,
        "file_id": 3393914,
        "filename": "Desi_S_Vibes_Moss_v1.safetensors",
        "kind": "lora",
        "group": "outfit",
        "scale": 0.8,
        "trigger": "Desi_Sensual_Vibes",
        "role": "Sarcastic TOFU Desi Sensual Vibes LoRA",
    },
    "desi_gajra_attire": {
        "key": "desi_gajra_attire",
        "source": "civitai",
        "model_id": 3045754,
        "version_id": 3462550,
        "file_id": 3364994,
        "filename": "Desi_GajraAttire_Moss_v1.safetensors",
        "kind": "lora",
        "group": "outfit",
        "scale": 0.8,
        "trigger": "Desi_Gajra_Attire, Gajra, Flower Garland, Hair Bun",
        "role": "Sarcastic TOFU Desi Gajra Attire LoRA",
    },
    # Opt-in Full DiT Checkpoints (NOT LoRAs; downloaded only when explicitly selected)
    "refined_realism_8step_ckpt": {
        "key": "refined_realism_8step_ckpt",
        "source": "civitai",
        "model_id": 3013588,
        "version_id": 3457856,
        "file_id": 3359265,
        "filename": "MOSS_Refined_Realism_bf16_V3_8steps.safetensors",
        "kind": "checkpoint",
        "group": "checkpoint",
        "steps": 8,
        "cfg": 3.0,
        "uncond_skip_layers": (22,),
        "opt_in": True,
        "role": "Full 378-tensor BF16 DiT Checkpoint Swap (8 steps, CFG=3.0)",
    },
    "finalcut_fp16_ckpt": {
        "key": "finalcut_fp16_ckpt",
        "source": "civitai",
        "model_id": 3015709,
        "version_id": 3423234,
        "file_id": 3329530,
        "filename": "moss_image_finalcut_base_sft_fp16.safetensors",
        "kind": "checkpoint",
        "group": "checkpoint",
        "steps": 20,
        "cfg": 3.0,
        "uncond_skip_layers": (22,),
        "opt_in": True,
        "role": "Full 378-tensor F16->BF16 DiT Checkpoint Swap (20 steps, CFG=3.0)",
    },
}

MOSS_ASSET_ALIASES: dict[str, str] = {
    "nsfw": "nsfw_uncensored",
    "nsfw_lora": "nsfw_uncensored",
    "moss_xvstyle": "nsfw_uncensored",
    "beauty_lora": "beauty",
    "moss_beauty_style": "beauty",
    "armv5": "armV5",
    "arm_v5": "armV5",
    "edit": "armV5",
    "turbo4": "turbo_4step_v2_f32",
    "turbo_4step": "turbo_4step_v2_f32",
    "3307673": "turbo_4step_v2_f32",
    "turbo4_bf16": "turbo_4step_v2_bf16",
    "3307675": "turbo_4step_v2_bf16",
    "turbo8": "turbo_8step_latest_f32",
    "turbo_8step": "turbo_8step_latest_f32",
    "turbo8_latest": "turbo_8step_latest_f32",
    "3384942": "turbo_8step_latest_f32",
    "turbo8_dmd2": "turbo_8step_dmd2_f32",
    "3313796": "turbo_8step_dmd2_f32",
    "realism": "realism_enhancer",
    "3023438": "realism_enhancer",
    "patakha_koli": "patakha_koli_dress",
    "3044092": "patakha_koli_dress",
    "choli_saya": "choli_and_saya",
    "3044232": "choli_and_saya",
    "desi_sensual": "desi_sensual_vibes",
    "3062590": "desi_sensual_vibes",
    "desi_gajra": "desi_gajra_attire",
    "3045754": "desi_gajra_attire",
    "3013588": "refined_realism_8step_ckpt",
    "refined_realism": "refined_realism_8step_ckpt",
    "3015709": "finalcut_fp16_ckpt",
    "finalcut": "finalcut_fp16_ckpt",
}

_MOSS_NSFW_RE = re.compile(
    r"\b(?:nsfw|topless|nude|nudes|naked|undress\w*|strip\w*|lingerie|bra|panties|"
    r"boobs|breasts|tits|cleavage|nipples|ass|pussy|boudoir|sheer|bikini|monokini)\b",
    re.IGNORECASE,
)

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


def _resolve_moss_asset_key(key: str) -> str:
    clean = (key or "").strip()
    if clean in MOSS_ASSET_REGISTRY:
        return clean
    return MOSS_ASSET_ALIASES.get(clean.lower(), clean)


def select_moss_loras(
    raw_scene: str = "",
    structured_scene: "StructuredScene | None" = None,
    *,
    is_selfie: bool = True,
    available_assets: dict[str, Any] | set[str] | None = None,
    identity_mode: str = "auto",
    checkpoint: str | None = None,
    lora_preset: str | None = None,
    loras: list[str | tuple[str, float]] | None = None,
    has_reference_image: bool | None = None,
) -> dict[str, Any]:
    """Select MOSS LoRAs, optional checkpoint swap, CFG, step count, and dimensions."""
    if available_assets is None:
        avail_set = {
            k for k, meta in MOSS_ASSET_REGISTRY.items() if meta.get("kind") != "checkpoint"
        }
    else:
        avail_set = set(available_assets.keys() if isinstance(available_assets, dict) else available_assets)

    has_ref = (get_reference_image_path() is not None) if has_reference_image is None else bool(has_reference_image)

    resolved_ckpt: str | None = None
    if checkpoint and str(checkpoint).strip().lower() not in ("", "base", "none", "default"):
        ckpt_key = _resolve_moss_asset_key(str(checkpoint))
        if ckpt_key not in MOSS_ASSET_REGISTRY or MOSS_ASSET_REGISTRY[ckpt_key].get("kind") != "checkpoint":
            raise ValueError(f"Unknown MOSS checkpoint '{checkpoint}'")
        resolved_ckpt = ckpt_key

    preset_key: str | None = None
    if lora_preset and str(lora_preset).strip():
        preset_key = _resolve_moss_asset_key(str(lora_preset))

    parsed_scene = structured_scene or parse_structured_scene(raw_scene, is_selfie=is_selfie)
    raw_lower = (raw_scene or "").lower()

    is_nsfw = (
        parsed_scene.outfit in (
            "topless", "nude", "naked", "undressed", "lace lingerie", "lingerie",
            "bra and panties", "bra", "panties", "bodysuit", "corset", "nightie", "negligee",
        )
        or bool(_MOSS_NSFW_RE.search(raw_lower))
        or preset_key == "nsfw_uncensored"
    )

    outfit_loras: list[str] = []
    if parsed_scene.outfit == "patakha koli dress" or preset_key == "patakha_koli_dress" or re.search(
        r"\b(?:patakha\s*koli|koli\s*(?:dress|saree|sari|choli)|marathi\s+koli)\b", raw_lower
    ):
        if "patakha_koli_dress" in avail_set:
            outfit_loras.append("patakha_koli_dress")
    if parsed_scene.outfit == "choli and saya" or preset_key == "choli_and_saya" or re.search(
        r"\b(?:choli\s*(?:&|and)\s*saya|saya\s*(?:&|and)\s*choli|choli\s+saya|saya)\b", raw_lower
    ):
        if "choli_and_saya" in avail_set:
            outfit_loras.append("choli_and_saya")
    if preset_key == "desi_sensual_vibes" or re.search(
        r"\b(?:desi[_\s]+sensual(?:\s+vibes?)?|sensual\s+vibes?|(?:sheer|sensual|seductive)\s+(?:\w+\s+){0,3}(?:saree|sari))\b",
        raw_lower,
    ):
        if "desi_sensual_vibes" in avail_set:
            outfit_loras.append("desi_sensual_vibes")
    if preset_key == "desi_gajra_attire" or re.search(
        r"\b(?:gajra|desi[_\s]+gajra(?:\s+attire)?|flower\s+garland|jasmine\s+bun)\b", raw_lower
    ):
        if "desi_gajra_attire" in avail_set:
            outfit_loras.append("desi_gajra_attire")

    id_mode_norm = (identity_mode or "auto").strip().lower()
    if loras is not None:
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        for entry in loras:
            if isinstance(entry, (tuple, list)):
                raw_k, raw_scale = entry[0], float(entry[1])
            else:
                raw_k, raw_scale = str(entry), None
            k = _resolve_moss_asset_key(raw_k)
            if k not in MOSS_ASSET_REGISTRY:
                raise ValueError(f"Unknown MOSS LoRA key '{raw_k}'")
            if MOSS_ASSET_REGISTRY[k].get("kind") == "checkpoint":
                raise ValueError(f"'{k}' is a full DiT checkpoint, not a LoRA; pass via checkpoint=...")
            scale = float(raw_scale) if raw_scale is not None else float(MOSS_ASSET_REGISTRY[k]["scale"])
            if k not in seen:
                selected.append((k, scale))
                seen.add(k)
        if "armV5" in seen and "beauty" in seen:
            raise ValueError("Cannot stack armV5 with Beauty LoRA ('beauty'): causes reference clothing/background bleed.")
        if resolved_ckpt and any(MOSS_ASSET_REGISTRY[k].get("group") == "turbo" for k, _ in selected):
            raise ValueError("Cannot stack DMD Turbo LoRAs onto swapped full checkpoints.")
        use_arm_v5 = ("armV5" in seen) or (id_mode_norm in ("armv5", "edit", "identity_locked") and has_ref and resolved_ckpt is None)
        if use_arm_v5 and "beauty" in seen:
            raise ValueError("Cannot stack armV5 with Beauty LoRA ('beauty'): causes reference clothing/background bleed.")
    else:
        if id_mode_norm in ("armv5", "edit", "identity_locked"):
            if preset_key == "beauty":
                raise ValueError("Cannot stack armV5 with Beauty LoRA ('beauty'): causes reference clothing/background bleed.")
            use_arm_v5 = ("armV5" in avail_set) and has_ref and (resolved_ckpt is None)
        elif id_mode_norm == "auto":
            # Default to Free-Pose prompt_only for all automatic photos/selfies so prompts
            # control pose, framing, outfit, and background without reference cloning.
            # Explicit opt-in via identity_mode="armV5"/"edit"/"identity_locked" or loras=["armV5"] still works.
            use_arm_v5 = False
        else:
            use_arm_v5 = False

        turbo_key = "turbo_8step_latest_f32"
        if preset_key and preset_key in MOSS_ASSET_REGISTRY and MOSS_ASSET_REGISTRY[preset_key].get("group") == "turbo":
            if resolved_ckpt is not None:
                raise ValueError("Cannot stack DMD Turbo LoRAs onto swapped full checkpoints.")
            turbo_key = preset_key

        selected = []
        if use_arm_v5:
            selected.append(("armV5", float(MOSS_ASSET_REGISTRY["armV5"]["scale"])))
            if turbo_key in avail_set:
                selected.append((turbo_key, 0.7))
            if "realism_enhancer" in avail_set:
                selected.append(("realism_enhancer", 0.7))
        else:
            if resolved_ckpt is None and turbo_key in avail_set:
                selected.append((turbo_key, float(MOSS_ASSET_REGISTRY[turbo_key]["scale"])))
            if "realism_enhancer" in avail_set:
                realism_scale = 0.45 if is_nsfw else float(MOSS_ASSET_REGISTRY["realism_enhancer"]["scale"])
                selected.append(("realism_enhancer", realism_scale))
            if is_nsfw:
                if "nsfw_uncensored" in avail_set:
                    selected.append(("nsfw_uncensored", float(MOSS_ASSET_REGISTRY["nsfw_uncensored"]["scale"])))
            else:
                if "beauty" in avail_set:
                    selected.append(("beauty", float(MOSS_ASSET_REGISTRY["beauty"]["scale"])))
            for ok in outfit_loras:
                if all(k != ok for k, _ in selected):
                    selected.append((ok, float(MOSS_ASSET_REGISTRY[ok]["scale"])))
            if preset_key and preset_key in avail_set and MOSS_ASSET_REGISTRY[preset_key].get("kind") == "lora":
                if all(k != preset_key for k, _ in selected):
                    selected.append((preset_key, float(MOSS_ASSET_REGISTRY[preset_key]["scale"])))

    active_turbo = next(
        (k for k, _ in selected if MOSS_ASSET_REGISTRY[k].get("group") == "turbo"),
        None,
    )
    if resolved_ckpt is not None:
        ckpt_meta = MOSS_ASSET_REGISTRY[resolved_ckpt]
        steps = int(ckpt_meta["steps"])
        cfg = float(ckpt_meta["cfg"])
        skip_layers = tuple(ckpt_meta["uncond_skip_layers"])
    elif active_turbo is not None:
        turbo_meta = MOSS_ASSET_REGISTRY[active_turbo]
        steps = int(turbo_meta["steps"])
        cfg = float(turbo_meta["cfg"])
        skip_layers = tuple(turbo_meta["uncond_skip_layers"])
    else:
        steps = 30
        cfg = 3.0
        skip_layers = (22,)

    triggers: list[str] = []
    for k, _ in selected:
        trig = str(MOSS_ASSET_REGISTRY[k].get("trigger", "")).strip()
        if trig and trig not in triggers:
            triggers.append(trig)

    effective_mode = "armV5" if use_arm_v5 else "prompt_only"
    width, height = (1024, 1024) if use_arm_v5 else (832, 1216)

    return {
        "identity_mode": effective_mode,
        "loras": selected,
        "checkpoint": resolved_ckpt,
        "steps": steps,
        "guidance_scale": cfg,
        "uncond_skip_layers": skip_layers,
        "width": width,
        "height": height,
        "is_nsfw": is_nsfw,
        "outfit_loras": outfit_loras,
        "triggers": triggers,
        "outfit": parsed_scene.outfit,
    }


def build_moss_prompt(
    scene_prompt: str,
    is_selfie: bool = False,
    *,
    identity_mode: str = "prompt_only",
    active_loras: list[str] | list[tuple[str, float]] | None = None,
    outfit: str | None = None,
) -> str:
    """Build natural-language prompt for MOSS-Image-SFT with active LoRA triggers."""
    clean_scene = " ".join(scene_prompt.strip().split()) if scene_prompt else ""
    triggers: list[str] = []
    for entry in (active_loras or ()):
        key = entry[0] if isinstance(entry, (tuple, list)) else str(entry)
        key = _resolve_moss_asset_key(key)
        meta = MOSS_ASSET_REGISTRY.get(key)
        if meta:
            trig = str(meta.get("trigger", "")).strip()
            if trig and trig not in triggers:
                triggers.append(trig)

    if identity_mode == "armV5":
        photo_kind = "smartphone selfie" if is_selfie else "photo"
        scene_clause = f"; {clean_scene}" if clean_scene else ""
        body = (
            f"A candid photorealistic {photo_kind} of the exact same young South Asian woman from Picture 1, "
            f"keeping her face, eyes, and features identical{scene_clause}, {SHRUTI_IDENTITY_PROMPT}"
        )
    else:
        lora_keys = {
            _resolve_moss_asset_key(entry[0] if isinstance(entry, (tuple, list)) else str(entry))
            for entry in (active_loras or ())
        }
        is_nsfw_prompt = (
            "nsfw_uncensored" in lora_keys
            or outfit in (
                "topless",
                "nude",
                "naked",
                "undressed",
                "lace lingerie",
                "lingerie",
                "bra and panties",
                "bra",
                "panties",
                "bodysuit",
                "corset",
                "nightie",
                "negligee",
                "bikini",
                "monokini",
                "swimsuit",
                "swimwear",
            )
            or bool(_MOSS_NSFW_RE.search(clean_scene))
        )
        if is_nsfw_prompt:
            compact_identity = (
                "young South Asian woman in her early 20s, smooth warm medium skin tone, "
                "expressive dark brown eyes, long thick dark wavy hair, soft natural beauty"
            )
            if outfit == "topless":
                shot_lead = (
                    "a mirror selfie photograph showing her bare chest and torso from head to hips"
                    if is_selfie
                    else "a medium three-quarter photograph showing her bare chest and torso from head to hips"
                )
            elif outfit in ("nude", "naked", "undressed") or re.search(r"\b(?:nude|naked|undress\w*|strip\w*)\b", clean_scene, re.I):
                shot_lead = (
                    "a full-length mirror selfie photograph showing her completely nude bare body from head to thighs"
                    if is_selfie
                    else "a medium full-body photograph showing her completely nude bare body from head to thighs"
                )
            else:
                shot_lead = (
                    "a mirror selfie photograph showing her figure from head to thighs"
                    if is_selfie
                    else "a medium three-quarter full-figure photograph from head to thighs"
                )
            body_style = (
                "soft warm bedroom ambient lighting, realistic skin texture, natural relaxed posture, "
                "uncropped figure framing, authentic candid photograph"
            )
            if clean_scene:
                body = f"{shot_lead}, {clean_scene}, {compact_identity}, {body_style}"
            else:
                body = f"{shot_lead}, {compact_identity}, {body_style}"
        else:
            raw_style = SHRUTI_SELFIE_STYLE_PROMPT if is_selfie else SHRUTI_PHOTO_STYLE_PROMPT
            generic_scenes = {"", "candid smartphone selfie", "candid portrait"}
            scene_norm = clean_scene.strip().lower()
            has_specific_scene = bool(clean_scene) and scene_norm not in generic_scenes
            if has_specific_scene:
                # Filter close-up/blur cues so requested backgrounds (e.g. stores, outdoors) stay visible.
                style_parts = [
                    part.strip()
                    for part in raw_style.split(",")
                    if part.strip()
                    and not any(
                        tok in part.lower()
                        for tok in ("close-up", "background blur", "shallow depth of field")
                    )
                ]
                style_block = ", ".join(style_parts) if style_parts else "natural candid lighting, crisp focus"
                shot_lead = (
                    "candid smartphone selfie showing her face, upper body, and surrounding setting clearly"
                    if is_selfie
                    else "candid natural photograph showing her pose, outfit, and surrounding setting clearly"
                )
                body = f"{shot_lead}, {clean_scene}, {SHRUTI_IDENTITY_PROMPT}, {style_block}"
            else:
                fresh_lead = (
                    "fresh candid smartphone selfie, varied cozy indoor setting, natural casual outfit"
                    if is_selfie
                    else "fresh candid portrait photograph, natural setting, casual outfit"
                )
                body = f"{fresh_lead}, {SHRUTI_IDENTITY_PROMPT}, {raw_style}"

    if triggers:
        return f"{', '.join(triggers)}, {body}"
    return body


def build_moss_negative_prompt(guidance_scale: float = 1.0, is_selfie: bool = True, scene: str = "") -> str:
    """Return empty negative prompt for CFG=1.0 Turbo DMD, or SHRUTI_NEGATIVE_PROMPT for CFG>1.0."""
    del scene
    if guidance_scale <= 1.0:
        return ""
    if is_selfie:
        return f"{SHRUTI_NEGATIVE_PROMPT}, {SELFIE_NEGATIVE_PROMPT}"
    return SHRUTI_NEGATIVE_PROMPT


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
    elif re.search(
        r"\b(?:patakha\s*koli(?:\s+(?:dress|saree|sari|choli))?|koli\s+(?:dress|saree|sari|choli)|marathi\s+koli)\b",
        lower,
    ):
        outfit = "patakha koli dress"
    elif re.search(r"\b(?:choli\s*(?:&|and)\s*saya|saya\s*(?:&|and)\s*choli|choli\s+saya|saya)\b", lower):
        outfit = "choli and saya"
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
    has_pool = bool(re.search(r"\b(?:swimming\s+pool|poolside|pool)\b", lower))

    is_outdoor = has_garden or has_beach or has_rooftop or has_balcony or has_festival or has_mountain or has_street or has_pool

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
        elif has_pool:
            location = "poolside"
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
        elif re.search(r"\b(?:shopping\s+mall|mall)\b", lower):
            location = "shopping mall"
        elif re.search(r"\b(?:supermarket|grocery\s+store)\b", lower):
            location = "grocery store"
        elif re.search(r"\b(?:department\s+store|retail\s+store|convenience\s+store|store|boutique)\b|(?<!coffee\s)(?<!book)\bshop\b", lower):
            location = "retail store"
        elif re.search(r"\bkitchen\b", lower):
            location = "kitchen"
        elif re.search(r"\b(?:gym|fitness\s+center|fitness\s+studio|workout\s+room)\b", lower):
            location = "gym"
        elif re.search(r"\b(?:inside\s+(?:a|the)\s+car|in\s+(?:a|the)\s+car|car\s+interior|car)\b", lower):
            location = "car interior"
        elif re.search(r"\b(?:photo\s+studio|art\s+studio|dance\s+studio|studio)\b(?!\s+lighting)", lower):
            location = "studio"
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
        r"\b(?:send(?:\s+me)?(?:\s+(?:a|an|your|ur))?|can\s+you\s+(?:take|send)(?:\s+(?:a|an|your|ur))?|take(?:\s+(?:a|an|your|ur))?|generate(?:\s+(?:an?|your))?\s+image\s+of|i\s+want\s+to\s+see(?:\s+(?:a|an|you|your|ur))?|want\s+to\s+see(?:\s+(?:a|an|you|your|ur))?|i\s+wanna\s+see(?:\s+(?:a|an|you|your|ur))?|wanna\s+see(?:\s+(?:a|an|you|your|ur))?|can\s+i\s+see(?:\s+(?:a|an|you|your|ur))?|let\s+me\s+see(?:\s+(?:a|an|you|your|ur))?|show\s+me(?:\s+(?:a|an|you|your|ur))?|give\s+me(?:\s+(?:a|an|you|your|ur))?|drop(?:\s+(?:a|an|you|your|ur))?|right\s+now|right\s+here|at\s+the\s+moment|your\s+photo|(?:selfie(?:\s+(?:picture|photo|pic|portrait|snap))?|portraits?|photos?|pictures?|pics?|snap|image)s?(?:\s+of\s+(?:you|yourself|urself|yours|shruti))?|(?:shopping\s+mall|mall|supermarket|grocery\s+store|department\s+store|retail\s+store|convenience\s+store|store|boutique|(?<!coffee\s)(?<!book)shop|kitchen|gym|fitness\s+center|fitness\s+studio|workout\s+room|swimming\s+pool|poolside|pool|car\s+interior|car|(?:photo|art|dance)\s+studio|studio(?!\s+lighting)))\b",
        r"\b(?:85mm\s*(?:portrait\s*lens|lens)?|35mm\s*(?:natural\s*photography\s*lens|lens)?|close-up\s+smartphone\s+camera|smartphone\s*camera|smartphone)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:patakha\s*koli(?:\s+(?:dress|saree|sari|choli))?|koli\s+(?:dress|saree|sari|choli)|marathi\s+koli)\b",
        r"\b(?:wearing\s+(?:an?\s+)?|in\s+(?:an?\s+)?)?(?:choli\s*(?:&|and)\s*saya|saya\s*(?:&|and)\s*choli|choli\s+saya|saya)\b",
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
        if scene_obj.outfit == "patakha koli dress":
            col_str = f"{scene_obj.color} " if scene_obj.color else ""
            components.append(
                f"wearing a {col_str}Patakha Koli dress, traditional Marathi Koli bandeau choli and mini Koli saree"
            )
        elif scene_obj.outfit == "choli and saya":
            col_str = f"{scene_obj.color} " if scene_obj.color else ""
            components.append(
                f"wearing a {col_str}traditional sleeveless Indian choli blouse and draped saya petticoat"
            )
        elif scene_obj.outfit == "saree":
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
        elif "mall" in loc:
            components.append("inside a bright stylish shopping mall with storefronts and warm ambient lights in the background")
        elif "grocery" in loc or "supermarket" in loc:
            components.append("in a brightly lit grocery store aisle surrounded by stocked shelves in the background")
        elif "store" in loc:
            components.append("in a brightly lit retail store with merchandise displays and aisles clearly visible in the background")
        elif "kitchen" in loc:
            components.append("in a warm modern home kitchen with sunlit countertops in the background")
        elif "gym" in loc:
            components.append("in a modern bright gym with mirrors and fitness equipment in the background")
        elif "pool" in loc:
            components.append("by a sunlit swimming pool with shimmering water in the background")
        elif "car" in loc:
            components.append("seated inside a modern car interior with daylight through the window")
        elif "studio" in loc:
            components.append("in a well-lit creative indoor studio space")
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
            raise GenerationCancelled("Diffusion generation cancelled")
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
            raise GenerationCancelled("Diffusion generation cancelled")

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
                    raise GenerationCancelled("Diffusion generation cancelled")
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


def normalize_civitai_url(url: str) -> str:
    """Rewrite Civitai web/API civitai.com hosts to civitai.red without touching CDN hosts like b2.civitai.com."""
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == "civitai.com":
        new_host = "civitai.red"
    elif host in ("www.civitai.com", "api.civitai.com"):
        new_host = host[: -len("civitai.com")] + "civitai.red"
    else:
        return url

    auth = ""
    if parsed.username is not None:
        auth = parsed.username
        if parsed.password is not None:
            auth = f"{auth}:{parsed.password}"
        auth = f"{auth}@"
    port = f":{parsed.port}" if parsed.port is not None else ""
    return urlunparse(parsed._replace(netloc=f"{auth}{new_host}{port}"))


def is_allowed_civitai_auth_url(url: str) -> bool:
    """Return True only for HTTPS requests to Civitai web/API hosts (excluding CDN hosts like b2.civitai.com)."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and host in (
        "civitai.red",
        "www.civitai.red",
        "api.civitai.red",
        "civitai.com",
        "www.civitai.com",
        "api.civitai.com",
    )


def validate_safetensors_file(
    path: str | Path,
    expected_bytes: int | None = None,
    min_bytes: int = 1024,
) -> tuple[bool, str]:
    """Validate safetensors header magic/length and optional expected byte-size tolerance."""
    p = Path(path)
    if not p.is_file():
        return False, "missing"
    size = p.stat().st_size
    if size < min_bytes:
        return False, f"too_small:{size}"
    if expected_bytes and abs(size - expected_bytes) > max(4096, int(expected_bytes * 0.02)):
        return False, f"size_mismatch:{size}!={expected_bytes}"
    with open(p, "rb") as f:
        head = f.read(16)
    if len(head) < 16 or head.lstrip().startswith(b"<"):
        return False, f"invalid_header_or_html:{head[:8]!r}"
    header_len = int.from_bytes(head[:8], "little")
    if header_len < 2 or header_len > 100_000_000 or head[8:9] != b"{":
        return False, f"bad_safetensors_header_len:{header_len}"
    return True, f"ok:{size}"


def download_civitai_artifact(
    item: dict[str, Any],
    cache_dir: str | Path,
    *,
    client: Any = None,
    api_key: str | None = None,
    expected_bytes: int | None = None,
    min_bytes: int = 1024,
) -> Path:
    """Download a Civitai artifact with strict HTTPS host checks and redirect auth stripping."""
    from urllib.parse import urljoin, urlparse

    import httpx

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    item_key = str(item.get("key", "artifact"))
    model_id = item["model_id"]
    version_id = item["version_id"]
    file_id = item["file_id"]
    filename = item["filename"]
    dest = cache_path / f"{model_id}_{version_id}_{file_id}_{filename}"

    ok_existing, _ = validate_safetensors_file(dest, expected_bytes=expected_bytes, min_bytes=min_bytes)
    if ok_existing:
        return dest

    key = (api_key if api_key is not None else os.environ.get("CIVITAI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            f"CIVITAI_API_KEY is missing while downloading Civitai asset '{item_key}' ({model_id}/{file_id})"
        )

    raw_url = str(item.get("url") or f"https://civitai.red/api/download/models/{version_id}?fileId={file_id}")
    curr_url = normalize_civitai_url(raw_url)
    part = dest.with_suffix(".safetensors.part")
    part.unlink(missing_ok=True)

    owns_client = client is None
    http_client = client or httpx.Client(follow_redirects=False, timeout=httpx.Timeout(120.0, connect=30.0))
    resp_stream = None
    try:
        for _hop in range(10):
            parsed = urlparse(curr_url)
            if parsed.scheme != "https":
                raise RuntimeError(
                    f"Refusing non-HTTPS Civitai download URL for '{item_key}' ({parsed.scheme}://{parsed.netloc})"
                )
            headers: dict[str, str] = {"User-Agent": "Shruti-MOSS-Runtime/1.0"}
            if is_allowed_civitai_auth_url(curr_url):
                headers["Authorization"] = f"Bearer {key}"

            req = http_client.build_request("GET", curr_url, headers=headers)
            resp = http_client.send(req, stream=True)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "")
                resp.close()
                if not loc:
                    raise RuntimeError(f"Empty redirect location for '{item_key}' from {parsed.netloc}")
                next_url = urljoin(curr_url, loc)
                if "/login" in urlparse(next_url).path.lower():
                    raise RuntimeError(
                        f"Civitai authentication rejected (redirected to /login) for '{item_key}' ({model_id}/{file_id})"
                    )
                curr_url = normalize_civitai_url(next_url)
                continue
            if resp.status_code != 200:
                resp.close()
                raise RuntimeError(
                    f"HTTP {resp.status_code} downloading '{item_key}' from {parsed.netloc}"
                )
            resp_stream = resp
            break

        if resp_stream is None:
            raise RuntimeError(f"Exceeded max redirects downloading '{item_key}'")

        try:
            with open(part, "wb") as f_out:
                for chunk in resp_stream.iter_bytes(chunk_size=1024 * 1024):
                    f_out.write(chunk)
        finally:
            resp_stream.close()

        ok_new, reason_new = validate_safetensors_file(part, expected_bytes=expected_bytes, min_bytes=min_bytes)
        if not ok_new:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file failed safetensors validation for '{item_key}': {reason_new}")
        part.replace(dest)
        return dest
    finally:
        if owns_client:
            http_client.close()


def resolve_moss_assets(
    asset_keys: list[str] | set[str] | None = None,
    *,
    include_checkpoints: list[str] | set[str] | None = None,
    cache_root: str | Path | None = None,
    require_civitai: bool | None = None,
    client: Any = None,
) -> dict[str, Path]:
    """Resolve HF and Civitai MOSS assets, degrading gracefully to HF-only if CIVITAI_API_KEY is absent."""
    from huggingface_hub import hf_hub_download

    hf_root = Path(cache_root or os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    civitai_dir = hf_root / "civitai_moss_assets"
    civitai_dir.mkdir(parents=True, exist_ok=True)

    req_civitai = (
        os.environ.get("MOSS_REQUIRE_CIVITAI", "").strip().lower() in ("1", "true", "yes")
        if require_civitai is None
        else bool(require_civitai)
    )

    desired_keys: list[str] = []
    if asset_keys is None:
        desired_keys = [k for k, m in MOSS_ASSET_REGISTRY.items() if not m.get("opt_in")]
    else:
        desired_keys = [_resolve_moss_asset_key(k) for k in asset_keys]

    env_ckpt = os.environ.get("MOSS_CHECKPOINT", "").strip()
    extra_ckpts = list(include_checkpoints or ())
    if env_ckpt and env_ckpt.lower() not in ("base", "none", "default"):
        extra_ckpts.append(env_ckpt)
    for ck in extra_ckpts:
        rk = _resolve_moss_asset_key(ck)
        if rk in MOSS_ASSET_REGISTRY and rk not in desired_keys:
            desired_keys.append(rk)

    resolved: dict[str, Path] = {}
    api_key = os.environ.get("CIVITAI_API_KEY", "").strip()

    for key in desired_keys:
        meta = MOSS_ASSET_REGISTRY.get(key)
        if not meta:
            continue
        if meta["source"] == "hf":
            try:
                p = Path(hf_hub_download(repo_id=meta["repo_id"], filename=meta["filename"]))
                if p.is_file():
                    resolved[key] = p
            except Exception as exc:
                LOGGER.warning("Could not resolve HF MOSS asset '%s' (%s): %s", key, meta["repo_id"], exc)
        elif meta["source"] == "civitai":
            dest = civitai_dir / f"{meta['model_id']}_{meta['version_id']}_{meta['file_id']}_{meta['filename']}"
            ok_cached, _ = validate_safetensors_file(dest)
            if ok_cached:
                resolved[key] = dest
                continue
            if not api_key:
                if req_civitai:
                    raise RuntimeError(
                        f"CIVITAI_API_KEY is required (MOSS_REQUIRE_CIVITAI=true) for missing asset '{key}'"
                    )
                LOGGER.warning(
                    "CIVITAI_API_KEY not set and Civitai asset '%s' not cached; skipping for HF-only mode.",
                    key,
                )
                continue
            try:
                resolved[key] = download_civitai_artifact(meta, civitai_dir, client=client, api_key=api_key)
            except Exception as exc:
                if req_civitai:
                    raise
                LOGGER.warning("Failed to download Civitai asset '%s'; skipping: %s", key, exc)

    return resolved


_MOSS_LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
_MOSS_LORA_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:transformer\.|diffusion_model\.)?"
    r"layers\.(\d+)\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)\."
    r"(lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)$"
)
_NNModuleBase = torch.nn.Module if torch is not None else object


class _LoRAAdapter(_NNModuleBase):
    """Single low-rank adapter module storing frozen down/up projections."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        scale: float,
        dtype: Any,
        down_w: Any,
        up_w: Any,
    ):
        import torch as _torch
        from torch import nn

        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(scale)
        self.down = nn.Linear(in_features, self.rank, bias=False, dtype=dtype)
        self.up = nn.Linear(self.rank, out_features, bias=False, dtype=dtype)
        with _torch.no_grad():
            self.down.weight.copy_(down_w.to(dtype))
            self.up.weight.copy_(up_w.to(dtype))
        self.requires_grad_(False)


class MultiLoRALinear(_NNModuleBase):
    """Multi-adapter wrapper around nn.Linear preserving .weight and accumulating deltas in FP32."""

    def __init__(self, base: Any):
        super().__init__()
        from torch import nn

        self.base = base
        self.base.requires_grad_(False)
        self.adapters = nn.ModuleDict()
        self._order: list[str] = []

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return getattr(self.base, "bias", None)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def add_adapter(self, name: str, adapter: _LoRAAdapter) -> None:
        self.adapters[name] = adapter
        if name not in self._order:
            self._order.append(name)

    def remove_adapter(self, name: str) -> None:
        if name in self.adapters:
            del self.adapters[name]
        if name in self._order:
            self._order.remove(name)

    def forward(self, x: Any) -> Any:
        import torch as _torch

        out = self.base(x)
        if not self._order:
            return out
        acc = None
        for name in self._order:
            adapter = self.adapters[name]
            if adapter.scale == 0.0:
                continue
            w_dtype = adapter.down.weight.dtype
            x_in = x if x.dtype == w_dtype else x.to(w_dtype)
            delta = adapter.up(adapter.down(x_in)) * (adapter.scale * adapter.alpha / adapter.rank)
            delta_f32 = delta if delta.dtype == _torch.float32 else delta.float()
            acc = delta_f32 if acc is None else (acc + delta_f32)
        if acc is None:
            return out
        return out + acc.to(out.dtype)


class MOSSLoRALoader:
    """Unified MOSS DiT LoRA loader supporting all 4 schemas, dynamic ranks, and omitted Layer 22."""

    @staticmethod
    def parse_lora_state_dict(path: str | Path) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[str, Any]]:
        from safetensors.torch import load_file

        sd = load_file(str(path), device="cpu")
        grouped: dict[tuple[int, str], dict[str, Any]] = {}
        prefixes: set[str] = set()
        key_styles: set[str] = set()
        has_alpha_keys = False
        dtypes: set[str] = set()
        ranks: set[int] = set()
        layers_seen: set[int] = set()
        unmatched: list[str] = []

        for k, t in sd.items():
            m = _MOSS_LORA_KEY_RE.match(k)
            if not m:
                unmatched.append(k)
                continue
            if "transformer." in k:
                prefixes.add("transformer.")
            elif "diffusion_model." in k:
                prefixes.add("diffusion_model.")
            else:
                prefixes.add("<none>")

            layer_idx = int(m.group(1))
            mod_name = m.group(2)
            leaf = m.group(3)
            layers_seen.add(layer_idx)
            slot = grouped.setdefault((layer_idx, mod_name), {})
            if leaf in ("lora_A.weight", "lora_down.weight"):
                key_styles.add("lora_A/B" if leaf.startswith("lora_A") else "lora_down/up")
                slot["down"] = t
                dtypes.add(str(t.dtype).replace("torch.", ""))
                ranks.add(int(t.shape[0]))
            elif leaf in ("lora_B.weight", "lora_up.weight"):
                slot["up"] = t
                dtypes.add(str(t.dtype).replace("torch.", ""))
            elif leaf == "alpha":
                has_alpha_keys = True
                slot["alpha"] = float(t.item())

        if not grouped:
            raise RuntimeError(f"No matching MOSS LoRA keys found in {path}; unmatched sample: {unmatched[:5]}")

        for slot in grouped.values():
            if "down" not in slot or "up" not in slot:
                raise RuntimeError(f"Incomplete LoRA pair in {path}: {list(slot.keys())}")
            if "alpha" not in slot:
                slot["alpha"] = float(slot["down"].shape[0])

        missing_layers = sorted(set(range(42)) - layers_seen)
        meta = {
            "path": str(path),
            "tensor_count": len(sd),
            "module_pairs": len(grouped),
            "prefixes": sorted(prefixes),
            "key_styles": sorted(key_styles),
            "has_alpha_keys": has_alpha_keys,
            "dtypes": sorted(dtypes),
            "ranks_min": min(ranks),
            "ranks_max": max(ranks),
            "ranks_unique": sorted(ranks),
            "layers_present_count": len(layers_seen),
            "missing_layers": missing_layers,
            "unmatched_count": len(unmatched),
            "unmatched_sample": unmatched[:5],
        }
        return grouped, meta

    @staticmethod
    def attach(transformer: Any, name: str, path: str | Path, scale: float = 1.0) -> dict[str, Any]:
        grouped, meta = MOSSLoRALoader.parse_lora_state_dict(path)
        num_layers = len(transformer.layers)
        bad_layers = sorted({idx for (idx, _) in grouped if idx < 0 or idx >= num_layers})
        if bad_layers:
            LOGGER.warning(
                "LoRA '%s' targets out-of-range layer indices %s (transformer has %d layers)",
                name,
                bad_layers,
                num_layers,
            )
            raise ValueError(
                f"LoRA '{name}' targets out-of-range layer indices {bad_layers} for {num_layers}-layer transformer"
            )

        attached_count = 0
        skipped_absent = 0
        for layer_idx, layer in enumerate(transformer.layers):
            for mod in _MOSS_LORA_TARGETS:
                pair = grouped.get((layer_idx, mod))
                if pair is None:
                    skipped_absent += 1
                    continue
                cur = layer.proj[mod]
                if not isinstance(cur, MultiLoRALinear):
                    cur = MultiLoRALinear(cur)
                    layer.proj[mod] = cur
                down_w = pair["down"]
                up_w = pair["up"]
                rank = int(down_w.shape[0])
                in_f = int(down_w.shape[1])
                out_f = int(up_w.shape[0])
                if in_f != cur.in_features or out_f != cur.out_features:
                    raise RuntimeError(
                        f"Shape mismatch at layer {layer_idx}.{mod}: LoRA ({out_f}, {in_f}) vs base ({cur.out_features}, {cur.in_features})"
                    )
                adapter = _LoRAAdapter(
                    in_features=in_f,
                    out_features=out_f,
                    rank=rank,
                    alpha=pair["alpha"],
                    scale=scale,
                    dtype=down_w.dtype,
                    down_w=down_w,
                    up_w=up_w,
                ).to(cur.base.weight.device)
                cur.add_adapter(name, adapter)
                attached_count += 1

        meta["attached_modules"] = attached_count
        meta["skipped_absent_slots"] = skipped_absent
        meta["scale"] = scale
        return meta

    @staticmethod
    def detach(transformer: Any, name: str) -> None:
        for layer in transformer.layers:
            for mod in _MOSS_LORA_TARGETS:
                cur = layer.proj[mod]
                if isinstance(cur, MultiLoRALinear):
                    cur.remove_adapter(name)
                    if len(cur.adapters) == 0:
                        layer.proj[mod] = cur.base

    @staticmethod
    def detach_all(transformer: Any) -> None:
        import torch as _torch

        for layer in transformer.layers:
            for mod in _MOSS_LORA_TARGETS:
                cur = layer.proj[mod]
                if isinstance(cur, MultiLoRALinear):
                    layer.proj[mod] = cur.base
        if _torch is not None and _torch.cuda.is_available():
            _torch.cuda.empty_cache()


def swap_transformer_checkpoint(
    pipe: Any,
    ckpt_path: str | Path,
    target_dtype: Any = None,
) -> dict[str, Any]:
    """Swap MOSSImageTransformer weights from a full ComfyUI/diffusers checkpoint safetensors file."""
    import torch as _torch
    from safetensors.torch import load_file

    dtype_target = target_dtype if target_dtype is not None else _torch.bfloat16
    MOSSLoRALoader.detach_all(pipe.transformer)
    raw_sd = load_file(str(ckpt_path), device="cpu")
    expected_keys = set(pipe.transformer.state_dict().keys())
    mapped: dict[str, Any] = {}
    prefixes_seen: set[str] = set()
    orig_dtypes: set[str] = set()
    qkv_split_count = 0

    for k, v in raw_sd.items():
        orig_dtypes.add(str(v.dtype).replace("torch.", ""))
        if k.startswith("model.diffusion_model."):
            prefixes_seen.add("model.diffusion_model.")
            nk = k[len("model.diffusion_model.") :]
        elif k.startswith("diffusion_model."):
            prefixes_seen.add("diffusion_model.")
            nk = k[len("diffusion_model.") :]
        elif k.startswith("transformer."):
            prefixes_seen.add("transformer.")
            nk = k[len("transformer.") :]
        else:
            prefixes_seen.add("<none>")
            nk = k

        val = v.to(dtype_target) if v.is_floating_point() and v.dtype != dtype_target else v
        if nk.endswith(".proj.qkv.weight") and nk not in expected_keys:
            base_k = nk[: -len(".qkv.weight")]
            q_w, k_w, v_w = val.chunk(3, dim=0)
            mapped[f"{base_k}.q.weight"] = q_w.contiguous()
            mapped[f"{base_k}.k.weight"] = k_w.contiguous()
            mapped[f"{base_k}.v.weight"] = v_w.contiguous()
            qkv_split_count += 1
        else:
            mapped[nk] = val

    if "rope.bands" in expected_keys and "rope.bands" not in mapped:
        mapped["rope.bands"] = pipe.transformer.rope._default_bands(_torch.device("cpu"))

    missing = sorted(expected_keys - set(mapped.keys()))
    unexpected = sorted(set(mapped.keys()) - expected_keys)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")

    pipe.transformer.load_state_dict(mapped, strict=True)
    return {
        "ckpt_path": str(ckpt_path),
        "raw_tensor_count": len(raw_sd),
        "loaded_tensor_count": len(mapped),
        "qkv_fused_layers_split": qkv_split_count,
        "prefixes": sorted(prefixes_seen),
        "orig_dtypes": sorted(orig_dtypes),
        "loaded_dtype": str(dtype_target).replace("torch.", ""),
    }


def restore_base_transformer(pipe: Any, sft_dir: str | Path) -> None:
    """Restore base OpenMOSS-Team/MOSS-Image-SFT transformer weights from snapshot shards."""
    from safetensors.torch import load_file

    MOSSLoRALoader.detach_all(pipe.transformer)
    tr_dir = Path(sft_dir) / "transformer"
    merged: dict[str, Any] = {}
    for shard in sorted(tr_dir.glob("*.safetensors")):
        merged.update(load_file(str(shard), device="cpu"))
    if not merged:
        raise RuntimeError(f"No transformer safetensors shards found in {tr_dir}")
    pipe.transformer.load_state_dict(merged, strict=True)


class MOSSImageEditPatch:
    """Self-contained Qwen3.5-VL Picture 1: + ref_latents RoPE r-axis edit patch (install/uninstall)."""

    def __init__(
        self,
        pipe: Any,
        vlm_max_pixels: int = 262144,
        control_image_max_pixels: int = 524288,
        img_proc: Any = None,
    ):
        self.pipe = pipe
        self.vlm_max_pixels = vlm_max_pixels
        self.control_image_max_pixels = control_image_max_pixels
        if img_proc is not None:
            self.img_proc = img_proc
        else:
            from transformers import Qwen2VLImageProcessor

            self.img_proc = Qwen2VLImageProcessor(
                size={"longest_edge": 16777216, "shortest_edge": 65536},
                patch_size=16,
                temporal_patch_size=2,
                merge_size=2,
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
            )
        self._installed = False
        self._orig_tr_forward = None
        self._orig_block_forwards: list[Any] = []

    @staticmethod
    def _resize_to_area(pil_img: Image.Image, max_pixels: int, mult: int = 1, min_edge: int = 32) -> Image.Image:
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        area = w * h
        scale = 1.0 if area <= max_pixels else (max_pixels / float(area)) ** 0.5
        nw = max(min_edge, int(round(w * scale)))
        nh = max(min_edge, int(round(h * scale)))
        if mult > 1:
            nw = max(mult, (nw // mult) * mult)
            nh = max(mult, (nh // mult) * mult)
            while nw * nh > max_pixels and (nw > mult or nh > mult):
                if nw >= nh and nw > mult:
                    nw -= mult
                elif nh > mult:
                    nh -= mult
                else:
                    break
        if (nw, nh) == (w, h):
            return rgb
        return rgb.resize((nw, nh), Image.Resampling.BICUBIC)

    def encode_prompt_with_refs(self, prompt: str, ref_images: list[Image.Image]) -> tuple[Any, Any]:
        import torch as _torch

        vlm_imgs = [self._resize_to_area(im, self.vlm_max_pixels, mult=1, min_edge=32) for im in ref_images]
        pixels = self.img_proc(images=vlm_imgs, return_tensors="pt")
        grid = pixels["image_grid_thw"]
        counts = (grid.prod(-1) // (self.img_proc.merge_size ** 2)).tolist()
        prefix = "".join(
            f"Picture {i + 1}: <|vision_start|>{'<|image_pad|>' * n}<|vision_end|>"
            for i, n in enumerate(counts)
        )
        formatted = self.pipe.tokenizer.apply_chat_template(
            [{"role": "user", "content": prefix + prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        tok = self.pipe.tokenizer(formatted, return_tensors="pt", truncation=False)
        input_ids = tok["input_ids"]
        image_token_id = int(self.pipe.text_encoder.config.image_token_id)
        mm_token_type_ids = (input_ids == image_token_id).int()
        if int(mm_token_type_ids.sum().item()) != sum(counts):
            raise RuntimeError(
                f"VLM image token mismatch: {int(mm_token_type_ids.sum().item())} != {sum(counts)}"
            )
        dev = self.pipe._execution_device
        te_dtype = self.pipe.text_encoder.dtype
        out = self.pipe.text_encoder(
            input_ids=input_ids.to(dev),
            attention_mask=tok["attention_mask"].to(dev) if "attention_mask" in tok else None,
            pixel_values=pixels["pixel_values"].to(device=dev, dtype=te_dtype),
            image_grid_thw=grid.to(dev),
            mm_token_type_ids=mm_token_type_ids.to(dev),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state[0]
        embeds = out.unsqueeze(0)
        mask = _torch.ones((1, out.shape[0]), dtype=_torch.bool, device=out.device)
        return embeds, mask

    def encode_ref_latent(self, pil_img: Image.Image) -> Any:
        import numpy as np
        import torch as _torch

        img = self._resize_to_area(pil_img, self.control_image_max_pixels, mult=16, min_edge=32)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        x = _torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        dev = self.pipe._execution_device
        x = x.to(device=dev, dtype=self.pipe.vae.dtype)
        with _torch.no_grad():
            z = self.pipe.vae.encode(x).latent_dist.mode()
        b, c, h8, w8 = z.shape
        z = z.reshape(b, c, h8 // 2, 2, w8 // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h8 // 2, w8 // 2)
        bn = self.pipe.vae.bn
        eps = self.pipe.vae.config.batch_norm_eps
        mean = bn.running_mean.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
        std = (bn.running_var.to(device=z.device, dtype=z.dtype) + eps).sqrt().view(1, -1, 1, 1)
        z = (z - mean) / std
        return z[0].float()

    def install(self) -> None:
        if self._installed:
            return
        import pipeline_moss_image as pm
        import torch as _torch
        import torch.nn.functional as F
        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        tr = self.pipe.transformer
        use_hf_old = hasattr(tr, "_old_forward")
        self._orig_tr_forward = tr._old_forward if use_hf_old else tr.forward
        self._orig_block_forwards = [layer.forward for layer in tr.layers]

        def make_edit_block_forward(orig_block_fwd):
            def edit_block_forward(
                block_self,
                x,
                rope,
                modulation,
                isolate_split=None,
                ref_span=None,
                kv_capture=None,
                kv_cache=None,
            ):
                if (
                    not isinstance(modulation, tuple)
                    and isolate_split is None
                    and kv_capture is None
                    and kv_cache is None
                ):
                    return orig_block_fwd(x, rope, modulation)

                if isinstance(modulation, tuple):
                    mod, ref_mod, split = modulation
                    m = mod.unbind(1)
                    r = ref_mod.unbind(1)

                    def affine(h, sc, sh):
                        return _torch.cat(
                            (
                                h[:, :split] * (1 + m[sc][:, None]) + m[sh][:, None],
                                h[:, split:] * (1 + r[sc][:, None]) + r[sh][:, None],
                            ),
                            dim=1,
                        )

                    def gate(h, g):
                        return _torch.cat(
                            (h[:, :split] * m[g][:, None], h[:, split:] * r[g][:, None]),
                            dim=1,
                        )
                else:
                    m = modulation.unbind(1)

                    def affine(h, sc, sh):
                        return h * (1 + m[sc][:, None]) + m[sh][:, None]

                    def gate(h, g):
                        return h * m[g][:, None]

                dtype = block_self.proj["q"].weight.dtype
                y = affine(block_self.norm1(x), 1, 0).to(dtype)
                q = block_self.q_norm(block_self.proj["q"](y).unflatten(-1, (block_self.heads, -1))).flatten(2)
                k = block_self.k_norm(block_self.proj["k"](y).unflatten(-1, (block_self.heads, -1))).flatten(2)
                v = block_self.proj["v"](y)

                shape = (*q.shape[:2], block_self.heads, q.shape[-1] // block_self.heads)
                q_rot = pm._rotate(q.reshape(shape), rope).transpose(1, 2)
                k_rot = pm._rotate(k.reshape(shape), rope).transpose(1, 2)
                v_h = v.reshape(shape).transpose(1, 2)

                if kv_capture is not None and ref_span is not None:
                    kv_capture.append(
                        (
                            k_rot[:, :, ref_span[0] : ref_span[1]].clone(memory_format=_torch.contiguous_format),
                            v_h[:, :, ref_span[0] : ref_span[1]].clone(memory_format=_torch.contiguous_format),
                        )
                    )
                if kv_cache is not None:
                    k_rot = _torch.cat((k_rot, kv_cache[0].to(device=k_rot.device, dtype=k_rot.dtype)), dim=2)
                    v_h = _torch.cat((v_h, kv_cache[1].to(device=v_h.device, dtype=v_h.dtype)), dim=2)

                q_rot = q_rot.to(v_h.dtype)
                k_rot = k_rot.to(v_h.dtype)
                if isolate_split is not None:
                    live = F.scaled_dot_product_attention(q_rot[:, :, :isolate_split], k_rot, v_h)
                    ref = F.scaled_dot_product_attention(
                        q_rot[:, :, isolate_split:],
                        k_rot[:, :, isolate_split:],
                        v_h[:, :, isolate_split:],
                    )
                    attn_out = _torch.cat((live, ref), dim=2)
                else:
                    attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v_h)
                attn_out = attn_out.transpose(1, 2).flatten(2)
                x = x + gate(block_self.proj["o"](attn_out), 2)

                y2 = affine(block_self.norm2(x), 4, 3).to(dtype)
                hidden, ffn_gate = block_self.proj["ffn_up_gate"](y2).chunk(2, -1)
                return x + gate(block_self.proj["ffn_down"](pm._situ(hidden, ffn_gate)), 5)

            return edit_block_forward

        for idx, layer in enumerate(tr.layers):
            orig_fn = self._orig_block_forwards[idx]
            layer.forward = make_edit_block_forward(orig_fn).__get__(layer, type(layer))

        orig_tr_fwd = self._orig_tr_forward

        def _rope_from_coords(coords: Any) -> Any:
            bands = tr.rope.bands
            if bands.dtype != _torch.float32 or bands.device != coords.device:
                bands = tr.rope._default_bands(coords.device)
                tr.rope.bands = bands
            phase = coords.unsqueeze(-1) * bands
            return _torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)

        def _image_coords(r_idx: int, f_val: int, h_sz: int, w_sz: int, device: Any) -> Any:
            hh, ww = _torch.meshgrid(
                _torch.arange(h_sz, device=device, dtype=_torch.float32),
                _torch.arange(w_sz, device=device, dtype=_torch.float32),
                indexing="ij",
            )
            coords = _torch.zeros(h_sz * w_sz, 4, device=device, dtype=_torch.float32)
            coords[:, 0] = float(r_idx)
            coords[:, 1] = float(f_val)
            coords[:, 2] = (hh - (h_sz - 1) / 2.0).flatten()
            coords[:, 3] = (ww - (w_sz - 1) / 2.0).flatten()
            return coords

        def _time_mod(times: Any):
            half = tr.config.freq_dim // 2
            freq = 10000 ** (-_torch.arange(half, device=times.device, dtype=_torch.float64) / half)
            phase = times.double()[:, None] * freq
            embedding = _torch.cat((phase.cos(), phase.sin()), -1).float()
            t_emb = tr.time_embedding(embedding.to(tr.time_embedding[0].weight.dtype)).float()
            mod_out = tr.shared_block_modulation(t_emb.to(tr.shared_block_modulation.weight.dtype)).view(
                times.shape[0], 6, -1
            )
            head_out = tr.video_head_modulation(t_emb.to(tr.video_head_modulation.weight.dtype)).view(
                times.shape[0], 2, -1
            )
            return mod_out, head_out

        def edit_tr_forward(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask=None,
            return_dict=True,
            skip_layers=None,
            ref_latents=None,
            isolate_refs=True,
            ref_kv_cache=None,
        ):
            if ref_latents is None and not (ref_kv_cache and "kv" in ref_kv_cache):
                return orig_tr_fwd(
                    hidden_states,
                    timestep,
                    encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    return_dict=return_dict,
                    skip_layers=skip_layers,
                )

            skip_set = pm._validate_skip_layers(skip_layers, len(tr.layers))
            batch, _, height, width = hidden_states.shape
            if batch != 1:
                raise ValueError("MOSSImageEditPatch supports batch=1 per CFG branch.")
            mask = encoder_attention_mask
            if mask is None:
                mask = _torch.ones(encoder_hidden_states.shape[:2], dtype=_torch.bool, device=hidden_states.device)
            times = _torch.as_tensor(timestep, device=hidden_states.device, dtype=_torch.float32).reshape(-1).expand(batch)
            mod, head = _time_mod(times)

            context = encoder_hidden_states[0:1, mask[0].bool()]
            text_len = context.shape[1]
            num_image = height * width
            num_live = num_image + text_len

            video = hidden_states[0:1].flatten(2).transpose(1, 2)
            video = tr.video_embedder(video.to(tr.video_embedder.weight.dtype).contiguous())

            img_coords = _image_coords(0, text_len, height, width, hidden_states.device)
            txt_coords = _torch.zeros(text_len, 4, device=hidden_states.device, dtype=_torch.float32)
            txt_coords[:, 1] = _torch.arange(text_len, device=hidden_states.device, dtype=_torch.float32)
            live_coords = _torch.cat((img_coords, txt_coords), dim=0)

            reuse_refs = ref_kv_cache is not None and "kv" in ref_kv_cache
            num_ref = 0
            modulation: Any = mod
            isolate_split = None

            if reuse_refs:
                rope = _rope_from_coords(live_coords).to(video.dtype)
                text = tr.text_embedder(context, rope[:, num_image:num_live])
                x = _torch.cat((video, text), dim=1)
            else:
                sample_refs = ref_latents[0] if ref_latents else []
                ref_toks = []
                ref_coords = []
                for r_i, ref_lat in enumerate(sample_refs):
                    _, rh, rw = ref_lat.shape
                    ref_toks.append(ref_lat.flatten(1).transpose(0, 1))
                    ref_coords.append(_image_coords(r_i + 1, text_len, rh, rw, hidden_states.device))
                if not ref_toks:
                    return orig_tr_fwd(
                        hidden_states,
                        timestep,
                        encoder_hidden_states,
                        encoder_attention_mask=encoder_attention_mask,
                        return_dict=return_dict,
                        skip_layers=skip_layers,
                    )
                ref_cat = _torch.cat(ref_toks, dim=0).unsqueeze(0).to(
                    device=hidden_states.device, dtype=tr.video_embedder.weight.dtype
                )
                ref_emb = tr.video_embedder(ref_cat)
                num_ref = ref_emb.shape[1]
                all_coords = _torch.cat((live_coords, _torch.cat(ref_coords, dim=0)), dim=0)
                rope = _rope_from_coords(all_coords).to(video.dtype)
                text = tr.text_embedder(context, rope[:, num_image:num_live])
                x = _torch.cat((video, text, ref_emb), dim=1)
                ref_mod, _ = _time_mod(_torch.zeros_like(times))
                modulation = (mod, ref_mod, num_live)
                if isolate_refs:
                    isolate_split = num_live

            capture = ref_kv_cache is not None and not reuse_refs and num_ref > 0
            captured: dict[int, tuple[Any, Any]] = {}
            for layer_idx, layer in enumerate(tr.layers):
                if layer_idx in skip_set:
                    continue
                if capture:
                    slot: list[tuple[Any, Any]] = []
                    x = layer(
                        x,
                        rope,
                        modulation,
                        isolate_split=isolate_split,
                        ref_span=(num_live, num_live + num_ref),
                        kv_capture=slot,
                    )
                    captured[layer_idx] = slot[0]
                elif reuse_refs:
                    x = layer(x, rope, modulation, kv_cache=ref_kv_cache["kv"][layer_idx])
                else:
                    x = layer(x, rope, modulation, isolate_split=isolate_split)

            if capture:
                ref_kv_cache["kv"] = captured

            x = tr.final_norm_video(x[:, :num_image].to(tr.final_norm_video.weight.dtype))
            x = x * (1 + head[:, 1, None]) + head[:, 0, None]
            x = tr.final_linear_video(x.to(tr.final_linear_video.weight.dtype))
            sample = x.transpose(1, 2).reshape(1, -1, height, width)
            return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

        if use_hf_old:
            tr._old_forward = edit_tr_forward
        else:
            tr.forward = edit_tr_forward
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        tr = self.pipe.transformer
        if self._orig_tr_forward is not None:
            if hasattr(tr, "_old_forward"):
                tr._old_forward = self._orig_tr_forward
            else:
                tr.forward = self._orig_tr_forward
        for idx, layer in enumerate(tr.layers):
            if idx < len(self._orig_block_forwards):
                layer.forward = self._orig_block_forwards[idx]
        self._installed = False
        self._orig_tr_forward = None
        self._orig_block_forwards = []

    def generate(
        self,
        prompt: str,
        ref_images: list[Image.Image],
        *,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 8,
        guidance_scale: float = 1.0,
        negative_prompt: str = "",
        seed: int | None = None,
        uncond_skip_layers: tuple[int, ...] = (),
        cancel_token: Any = None,
    ) -> tuple[Image.Image, dict[str, float]]:
        import torch as _torch
        from diffusers.utils.torch_utils import randn_tensor

        self.install()
        device = self.pipe._execution_device
        effective_seed = seed if seed is not None else int(secrets.randbits(31))

        with _torch.no_grad():
            t_enc0 = time.monotonic()
            pos, pos_mask = self.encode_prompt_with_refs(prompt, ref_images)
            do_cfg = guidance_scale != 1.0
            if do_cfg:
                neg, neg_mask = self.encode_prompt_with_refs(negative_prompt, ref_images)
            ref_lats = [self.encode_ref_latent(im) for im in ref_images]
            encode_secs = time.monotonic() - t_enc0

            t_den0 = time.monotonic()
            gen = _torch.Generator(device="cpu").manual_seed(effective_seed)
            shape = (1, self.pipe.transformer.config.latent_channels, height // 16, width // 16)
            latents = randn_tensor(shape, generator=gen, device=device, dtype=_torch.float32)
            self.pipe.scheduler.set_timesteps(num_inference_steps, device=device)
            cond_cache: dict[str, Any] = {}
            uncond_cache: dict[str, Any] = {}

            for timestep in self.pipe.scheduler.timesteps:
                if cancel_token and cancel_token.is_set():
                    raise GenerationCancelled("Diffusion generation cancelled")
                pred = self.pipe.transformer(
                    latents,
                    timestep,
                    pos,
                    pos_mask,
                    ref_latents=[ref_lats],
                    isolate_refs=True,
                    ref_kv_cache=cond_cache,
                ).sample.float()
                if do_cfg:
                    skip_kw = {"skip_layers": uncond_skip_layers} if uncond_skip_layers else {}
                    uncond = self.pipe.transformer(
                        latents,
                        timestep,
                        neg,
                        neg_mask,
                        ref_latents=[ref_lats],
                        isolate_refs=True,
                        ref_kv_cache=uncond_cache,
                        **skip_kw,
                    ).sample.float()
                    pred = uncond + guidance_scale * (pred - uncond)
                latents = self.pipe.scheduler.step(pred, timestep, latents, return_dict=False)[0]
            denoise_secs = time.monotonic() - t_den0

            t_dec0 = time.monotonic()
            z = latents.to(dtype=self.pipe.vae.dtype)
            bn = self.pipe.vae.bn
            eps = self.pipe.vae.config.batch_norm_eps
            z = z * (bn.running_var + eps).sqrt().to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1) + bn.running_mean.to(
                device=z.device, dtype=z.dtype
            ).view(1, -1, 1, 1)
            b, c, h, w = z.shape
            z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
            img_t = self.pipe.vae.decode(z, return_dict=False)[0].clamp(-1, 1)
            pil_out = self.pipe.image_processor.postprocess(img_t, output_type="pil")[0]
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()
            decode_secs = time.monotonic() - t_dec0

        return pil_out, {
            "encode_secs": round(encode_secs, 3),
            "denoise_secs": round(denoise_secs, 3),
            "decode_secs": round(decode_secs, 3),
        }


class MOSSImageProvider(ImageGenerationProvider):
    """Production provider for OpenMOSS-Team/MOSS-Image-SFT with LoRA stacking & armV5 edit support."""

    def __init__(
        self,
        pipe: Any = None,
        device: str = "cuda",
        is_mock: bool = False,
        available: bool | None = True,
        sft_dir: str | Path | None = None,
        asset_paths: dict[str, Path | str] | None = None,
        offload_mode: str | None = None,
        identity_mode: str = "auto",
        checkpoint: str | None = None,
        **kwargs: Any,
    ):
        self.pipe = pipe
        self.device = device
        self.ip_adapter_loaded = False
        self.is_mock = bool(is_mock)
        self._available = available
        self.model_id = MOSS_MODEL_ID
        self.vae_id = "AutoencoderKLFlux2"
        self.sft_dir = Path(sft_dir) if sft_dir else None
        self.asset_paths: dict[str, Path] = {k: Path(v) for k, v in (asset_paths or {}).items()}
        self.offload_mode = (offload_mode or os.environ.get("MOSS_OFFLOAD_MODE", "auto")).strip().lower()
        self.default_identity_mode = identity_mode
        self.default_checkpoint = checkpoint or os.environ.get("MOSS_CHECKPOINT") or None
        self._active_loras: list[tuple[str, float]] = []
        self._active_checkpoint: str | None = None
        self._edit_patch: MOSSImageEditPatch | None = None
        self._placement_mode = "unloaded"
        self.call_count = 0

    def provider_name(self) -> str:
        return "moss"

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        if self.is_mock or self.pipe is not None:
            return True
        try:
            import torch as _torch

            is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
            if not is_zerogpu and not _torch.cuda.is_available():
                return False
            import diffusers  # noqa: F401
            import safetensors  # noqa: F401
            import transformers  # noqa: F401
            return True
        except Exception:
            return False

    def load_pipeline(self) -> Any:
        """Load MOSS-Image-SFT components explicitly from snapshot dir and place on GPU/CPU offload."""
        import torch as _torch
        from diffusers import AutoencoderKLFlux2
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoTokenizer

        sft_dir = snapshot_download(
            self.model_id,
            ignore_patterns=["assets/*", "*.webp", "*.svg"],
        )
        sft_path = Path(sft_dir)
        self.sft_dir = sft_path

        if str(sft_path) not in sys.path:
            sys.path.insert(0, str(sft_path))
        from pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer

        transformer = MOSSImageTransformer.from_pretrained(
            str(sft_path / "transformer"), torch_dtype=_torch.bfloat16, local_files_only=True
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(sft_path / "tokenizer"), local_files_only=True)
        text_encoder = AutoModel.from_pretrained(
            str(sft_path / "text_encoder"), dtype=_torch.bfloat16, local_files_only=True
        ).eval()
        vae = AutoencoderKLFlux2.from_pretrained(
            str(sft_path / "vae"), torch_dtype=_torch.float32, local_files_only=True
        ).eval()
        scheduler = MOSSImageScheduler.from_pretrained(str(sft_path / "scheduler"), local_files_only=True)
        pipe = MOSSImagePipeline(transformer, scheduler, text_encoder, tokenizer, vae)

        extra_ckpts = [self.default_checkpoint] if self.default_checkpoint else None
        self.asset_paths = resolve_moss_assets(include_checkpoints=extra_ckpts)

        mode = self.offload_mode
        if mode == "cpu_offload":
            pipe.enable_model_cpu_offload()
            self._placement_mode = "cpu_offload"
        elif mode == "resident":
            try:
                pipe.to(self.device)
                self._placement_mode = "resident"
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    LOGGER.warning("Resident MOSS placement OOM; falling back to enable_model_cpu_offload().")
                    if _torch.cuda.is_available():
                        _torch.cuda.empty_cache()
                    pipe.enable_model_cpu_offload()
                    self._placement_mode = "cpu_offload"
                else:
                    raise
        else:
            vram_gb = 0.0
            if _torch.cuda.is_available():
                try:
                    vram_gb = _torch.cuda.get_device_properties(0).total_memory / (1024**3)
                except Exception:
                    vram_gb = 0.0
            if vram_gb >= 40.0 or (str(self.device).startswith("cuda") and vram_gb == 0.0 and bool(os.environ.get("SPACES_ZERO_GPU"))):
                try:
                    pipe.to(self.device)
                    self._placement_mode = "resident"
                except Exception as exc:
                    if "out of memory" in str(exc).lower():
                        LOGGER.warning("MOSS resident load OOM on %.1f GB GPU; falling back to CPU offload.", vram_gb)
                        if _torch.cuda.is_available():
                            _torch.cuda.empty_cache()
                        pipe.enable_model_cpu_offload()
                        self._placement_mode = "cpu_offload"
                    else:
                        raise
            else:
                pipe.enable_model_cpu_offload()
                self._placement_mode = "cpu_offload"

        self.pipe = pipe
        return pipe

    def _has_real_transformer_layers(self) -> bool:
        if self.pipe is None or torch is None:
            return False
        tr = getattr(self.pipe, "transformer", None)
        layers = getattr(tr, "layers", None)
        return isinstance(layers, (list, tuple, torch.nn.ModuleList)) and len(layers) > 0

    def _sync_weights_and_loras(
        self,
        desired_ckpt: str | None,
        desired_loras: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """Sync swapped transformer checkpoint and attached LoRA stack using minimal diffs."""
        if not self._has_real_transformer_layers():
            return desired_loras

        tr = self.pipe.transformer
        if desired_ckpt != self._active_checkpoint:
            if desired_ckpt is None:
                if self.sft_dir and (self.sft_dir / "transformer").is_dir():
                    restore_base_transformer(self.pipe, self.sft_dir)
                else:
                    MOSSLoRALoader.detach_all(tr)
                self._active_checkpoint = None
                self._active_loras = []
            else:
                ckpt_path = self.asset_paths.get(desired_ckpt)
                if ckpt_path and ckpt_path.is_file():
                    swap_transformer_checkpoint(self.pipe, ckpt_path)
                    self._active_checkpoint = desired_ckpt
                    self._active_loras = []
                else:
                    LOGGER.warning("Requested checkpoint '%s' not resolved; keeping base transformer.", desired_ckpt)

        applicable_loras = [
            (k, s)
            for k, s in desired_loras
            if k in self.asset_paths and Path(self.asset_paths[k]).is_file()
        ]

        if applicable_loras != self._active_loras:
            desired_map = dict(applicable_loras)
            current_map = dict(self._active_loras)
            for k in list(current_map.keys()):
                if k not in desired_map or abs(current_map[k] - desired_map[k]) > 1e-6:
                    MOSSLoRALoader.detach(tr, k)
            still_attached = {
                k: s for k, s in self._active_loras
                if k in desired_map and abs(s - desired_map[k]) <= 1e-6
            }
            for k, s in applicable_loras:
                if k not in still_attached:
                    MOSSLoRALoader.attach(tr, k, self.asset_paths[k], scale=s)
            self._active_loras = list(applicable_loras)

        return applicable_loras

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
        self.call_count += 1
        raw_scene = kwargs.get("raw_scene") if kwargs.get("raw_scene") is not None else scene
        structured_scene = kwargs.get("structured_scene")
        identity_mode = str(kwargs.get("identity_mode") or self.default_identity_mode or "auto")
        checkpoint = kwargs.get("checkpoint") if kwargs.get("checkpoint") is not None else self.default_checkpoint
        lora_preset = kwargs.get("lora_preset")
        explicit_loras = kwargs.get("loras")
        reference_image = kwargs.get("reference_image")

        ref_path = Path(reference_image) if reference_image else get_reference_image_path()
        has_ref = ref_path is not None and ref_path.is_file()

        if self.asset_paths:
            available_assets: set[str] | None = {
                k for k, p in self.asset_paths.items() if Path(p).is_file()
            }
        elif self.pipe is not None and self._has_real_transformer_layers():
            available_assets = set()
        else:
            available_assets = None

        plan = select_moss_loras(
            raw_scene=raw_scene,
            structured_scene=structured_scene,
            is_selfie=is_selfie,
            available_assets=available_assets,
            identity_mode=identity_mode,
            checkpoint=checkpoint,
            lora_preset=lora_preset,
            loras=explicit_loras,
            has_reference_image=has_ref,
        )

        final_w = width or plan["width"]
        final_h = height or plan["height"]
        final_steps = num_inference_steps or plan["steps"]
        final_cfg = guidance_scale if guidance_scale is not None else plan["guidance_scale"]
        final_skip = tuple(plan["uncond_skip_layers"])
        effective_id_mode = plan["identity_mode"]

        def _resolve_neg_prompt(cfg_val: float) -> str:
            if (
                cfg_val <= 1.0
                or not negative_prompt
                or negative_prompt == DEFAULT_NEGATIVE_PROMPT
                or negative_prompt.startswith(SHRUTI_NEGATIVE_PROMPT)
            ):
                return build_moss_negative_prompt(guidance_scale=cfg_val, is_selfie=is_selfie, scene=scene)
            return negative_prompt

        drift_disclosure = (
            "Selfie/Identity-Locked mode (armV5) active using reference face crop; "
            "head pose and tight selfie framing follow the reference image."
            if effective_id_mode == "armV5"
            else "Free-Pose/Scene mode active using Shruti identity prompt and LoRA styling."
        )

        cancel_token = kwargs.get("cancel_token") or kwargs.get("cancellation_token") or kwargs.get("cancel_event")
        if cancel_token and cancel_token.is_set():
            raise GenerationCancelled("Diffusion generation cancelled")

        has_cuda = torch.cuda.is_available() if torch is not None else False
        if self.pipe is None:
            if not self.is_mock and not bool(os.environ.get("TESTING") or os.environ.get("CI") or not has_cuda):
                raise RuntimeError("MOSSImageProvider pipe is not loaded on CUDA or missing.")
            prompt = build_moss_prompt(
                scene,
                is_selfie=is_selfie,
                identity_mode=effective_id_mode,
                active_loras=plan["loras"],
                outfit=plan["outfit"],
            )
            neg_prompt = _resolve_neg_prompt(final_cfg)
            mock = MockImageProvider(device=self.device, allow_synthetic_mock=True)
            img, meta = mock.generate(
                scene=scene,
                is_selfie=is_selfie,
                negative_prompt=neg_prompt,
                seed=seed,
                width=final_w,
                height=final_h,
                num_inference_steps=final_steps,
                guidance_scale=final_cfg,
                cancel_token=cancel_token,
            )
            meta.update(
                {
                    "status": "COMPLETED",
                    "model": self.model_id,
                    "provider": "moss",
                    "identity_mode": effective_id_mode,
                    "drift_disclosure": drift_disclosure,
                    "active_loras": [{"key": k, "scale": s} for k, s in plan["loras"]],
                    "checkpoint": plan["checkpoint"],
                    "triggers": plan["triggers"],
                    "num_inference_steps": final_steps,
                    "guidance_scale": final_cfg,
                    "uncond_skip_layers": list(final_skip),
                    "prompt": prompt,
                    "negative_prompt": neg_prompt,
                    "scene": scene,
                    "is_selfie": is_selfie,
                    "width": final_w,
                    "height": final_h,
                    "image_id": secrets.token_hex(16),
                }
            )
            return img, meta

        import torch as _torch

        attached_loras = self._sync_weights_and_loras(plan["checkpoint"], plan["loras"])
        has_real_layers = self._has_real_transformer_layers()
        if has_real_layers:
            planned_ckpt = plan["checkpoint"]
            actual_ckpt = self._active_checkpoint
            attached_keys = {k for k, _ in attached_loras}
            missing_loras = [k for k, _ in plan["loras"] if k not in attached_keys]
            if missing_loras:
                LOGGER.warning(
                    "Requested MOSS LoRA(s) %s unavailable or failed to attach; continuing without them.",
                    missing_loras,
                )
            planned_turbo = next(
                (k for k, _ in plan["loras"] if MOSS_ASSET_REGISTRY[k].get("group") == "turbo"),
                None,
            )
            actual_turbo = next(
                (k for k, _ in attached_loras if MOSS_ASSET_REGISTRY[k].get("group") == "turbo"),
                None,
            )
            if (planned_ckpt is not None and actual_ckpt != planned_ckpt) or (planned_turbo != actual_turbo):
                if actual_ckpt is not None:
                    ckpt_meta = MOSS_ASSET_REGISTRY[actual_ckpt]
                    recomputed_steps = int(ckpt_meta["steps"])
                    recomputed_cfg = float(ckpt_meta["cfg"])
                    recomputed_skip = tuple(ckpt_meta["uncond_skip_layers"])
                elif actual_turbo is not None:
                    turbo_meta = MOSS_ASSET_REGISTRY[actual_turbo]
                    recomputed_steps = int(turbo_meta["steps"])
                    recomputed_cfg = float(turbo_meta["cfg"])
                    recomputed_skip = tuple(turbo_meta["uncond_skip_layers"])
                else:
                    recomputed_steps = 30
                    recomputed_cfg = 3.0
                    recomputed_skip = (22,)
                LOGGER.warning(
                    "MOSS weights fallback (checkpoint %s -> %s, turbo %s -> %s); "
                    "recomputing steps=%d, guidance_scale=%.1f, uncond_skip_layers=%s.",
                    planned_ckpt,
                    actual_ckpt,
                    planned_turbo,
                    actual_turbo,
                    recomputed_steps,
                    recomputed_cfg,
                    recomputed_skip,
                )
                if num_inference_steps is None:
                    final_steps = recomputed_steps
                if guidance_scale is None:
                    final_cfg = recomputed_cfg
                final_skip = recomputed_skip

            if effective_id_mode == "armV5" and "armV5" not in attached_keys:
                LOGGER.warning("armV5 LoRA unavailable; falling back to Free-Pose/Scene prompt_only mode.")
                effective_id_mode = "prompt_only"
                drift_disclosure = "Free-Pose/Scene mode active using Shruti identity prompt and LoRA styling."
                if width is None:
                    final_w = 832
                if height is None:
                    final_h = 1216

        effective_loras = attached_loras if has_real_layers else plan["loras"]
        prompt = build_moss_prompt(
            scene,
            is_selfie=is_selfie,
            identity_mode=effective_id_mode,
            active_loras=effective_loras,
            outfit=plan["outfit"],
        )
        neg_prompt = _resolve_neg_prompt(final_cfg)

        if effective_id_mode == "armV5" and has_ref and has_real_layers and "armV5" in dict(attached_loras):
            if self._edit_patch is None:
                self._edit_patch = MOSSImageEditPatch(self.pipe)
            ref_img = Image.open(ref_path).convert("RGB")
            image, timing = self._edit_patch.generate(
                prompt=prompt,
                ref_images=[ref_img],
                height=final_h,
                width=final_w,
                num_inference_steps=final_steps,
                guidance_scale=final_cfg,
                negative_prompt=neg_prompt,
                seed=seed,
                uncond_skip_layers=final_skip,
                cancel_token=cancel_token,
            )
        else:
            if self._edit_patch is not None and self._edit_patch._installed:
                self._edit_patch.uninstall()
            generator = _torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
            call_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": neg_prompt,
                "width": final_w,
                "height": final_h,
                "num_inference_steps": final_steps,
                "guidance_scale": final_cfg,
                "generator": generator,
                "uncond_skip_layers": final_skip,
            }
            if cancel_token is not None and cancel_token.is_set():
                raise GenerationCancelled("Diffusion generation cancelled")
            scheduler = getattr(self.pipe, "scheduler", None)
            orig_step = getattr(scheduler, "step", None) if cancel_token is not None else None
            if callable(orig_step):
                def _cancellable_step(*args: Any, **step_kwargs: Any):
                    if cancel_token.is_set():
                        raise GenerationCancelled("Diffusion generation cancelled")
                    return orig_step(*args, **step_kwargs)
                scheduler.step = _cancellable_step
            try:
                with _torch.inference_mode():
                    output = self.pipe(**call_kwargs)
                    image = output.images[0]
            finally:
                if callable(orig_step):
                    scheduler.step = orig_step
            timing = {}

        effective_triggers = (
            list(
                dict.fromkeys(
                    str(MOSS_ASSET_REGISTRY[k].get("trigger", "")).strip()
                    for k, _ in effective_loras
                    if str(MOSS_ASSET_REGISTRY[k].get("trigger", "")).strip()
                )
            )
            if has_real_layers
            else plan["triggers"]
        )
        metadata = {
            "status": "COMPLETED",
            "model": self.model_id,
            "provider": "moss",
            "identity_mode": effective_id_mode,
            "drift_disclosure": drift_disclosure,
            "active_loras": [{"key": k, "scale": s} for k, s in effective_loras],
            "checkpoint": self._active_checkpoint if has_real_layers else plan["checkpoint"],
            "triggers": effective_triggers,
            "placement_mode": self._placement_mode,
            "num_inference_steps": final_steps,
            "guidance_scale": final_cfg,
            "uncond_skip_layers": list(final_skip),
            "width": final_w,
            "height": final_h,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "scene": scene,
            "is_selfie": is_selfie,
            "image_id": secrets.token_hex(16),
            **timing,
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
            raise GenerationCancelled("Diffusion generation cancelled")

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
                    raise GenerationCancelled("Diffusion generation cancelled")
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
    "moss": MOSSImageProvider,
    "moss_image_sft": MOSSImageProvider,
    "moss-image-sft": MOSSImageProvider,
    "moss_image": MOSSImageProvider,
    "moss_sft": MOSSImageProvider,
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
        req_provider = os.environ.get("IMAGE_PROVIDER", "moss").strip().lower()
    else:
        req_provider = provider_name.strip().lower()

    force_mock = os.environ.get("IMAGE_MOCK", "").strip().lower() in ("1", "true", "yes")
    if force_mock or req_provider in ("mock", "mock_image", "mock_runtime", ""):
        return MockImageProvider(device="cpu", **kwargs)

    if req_provider in ("moss", "moss_image_sft", "moss-image-sft", "moss_image", "moss_sft"):
        return MOSSImageProvider(device=device, **kwargs)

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
            if hasattr(active_prov, "asset_paths"):
                st["loaded_loras"] = sorted(
                    k for k, p in getattr(active_prov, "asset_paths", {}).items() if Path(p).is_file()
                )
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
            raise GenerationCancelled("Diffusion generation cancelled")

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
        is_moss = isinstance(getattr(self, "active_provider", None), MOSSImageProvider)
        if not is_moss:
            width = width if width is not None else 512
            height = height if height is not None else 768
            num_inference_steps = num_inference_steps if num_inference_steps is not None else 26
            guidance_scale = guidance_scale if guidance_scale is not None else 6.5

        clean_scene, detected_selfie = enrich_scene_prompt(scene, is_selfie=is_selfie)
        is_selfie_final = is_selfie if is_selfie is not None else detected_selfie
        prompt = (
            build_shruti_selfie_prompt(clean_scene)
            if is_selfie_final
            else build_shruti_prompt(clean_scene)
        )
        if is_moss and negative_prompt == DEFAULT_NEGATIVE_PROMPT:
            negative_prompt_final = ""
        else:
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
                provider_kwargs: dict[str, Any] = {
                    "scene": clean_scene,
                    "is_selfie": is_selfie_final,
                    "negative_prompt": negative_prompt_final,
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "num_inference_steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                    "cancel_token": cancel_token,
                }
                if is_moss:
                    provider_kwargs["raw_scene"] = scene
                    provider_kwargs["structured_scene"] = parse_structured_scene(scene, is_selfie=is_selfie)
                    for extra_k in ("identity_mode", "checkpoint", "lora_preset", "loras", "reference_image"):
                        if extra_k in kwargs:
                            provider_kwargs[extra_k] = kwargs[extra_k]
                image, provider_meta = self.active_provider.generate(**provider_kwargs)
                if cancel_token and cancel_token.is_set():
                    raise GenerationCancelled("Diffusion generation cancelled")
                image.save(output_path, "WEBP", quality=85)
                if not verify_image_output(output_path, min_size=MIN_VALID_IMAGE_SIZE):
                    raise RuntimeError(f"Output verification failed: {output_path} is invalid, corrupted, or <= 1024 bytes")
                provider_tag = "mock_runtime" if self.is_mock else provider_meta.get("provider", self.active_provider.provider_name())
                active_model = provider_meta.get("model", getattr(self.active_provider, "model_id", IMAGE_MODEL_ID))
                active_id_mode = provider_meta.get("identity_mode", identity_mode)
                active_drift = provider_meta.get("drift_disclosure", drift_disclosure)
                final_width = provider_meta.get("width", width or 512)
                final_height = provider_meta.get("height", height or 768)
            elif self.is_mock or self.pipe is None:
                self._generate_mock_image(output_path, scene or "Shruti Selfie")
                if not verify_image_output(output_path, min_size=MIN_VALID_IMAGE_SIZE):
                    raise RuntimeError(f"Output verification failed: {output_path} is invalid, corrupted, or <= 1024 bytes")
                provider_tag = "mock_runtime"
                active_model = IMAGE_MODEL_ID
                active_id_mode = identity_mode
                active_drift = drift_disclosure
                final_width = width or 512
                final_height = height or 768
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
                final_width = width or 512
                final_height = height or 768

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
                "width": final_width,
                "height": final_height,
            }
            if "prompt" in provider_meta and provider_meta["prompt"]:
                result["prompt"] = provider_meta["prompt"]
            for k, v in provider_meta.items():
                if k not in result:
                    result[k] = v

            if cancel_token and cancel_token.is_set():
                raise GenerationCancelled("Diffusion generation cancelled")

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
        except GenerationCancelled:
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                pass
            with self._lock:
                cur = self._idempotency_cache.get(cache_key)
                if cur and cur.get("status") in (
                    ImageJobState.RUNNING.value,
                    "GENERATING",
                    ImageJobState.CANCELLED.value,
                ):
                    self._idempotency_cache.pop(cache_key, None)
                self._image_registry.pop(image_id, None)
            raise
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
    req_provider = (provider_name or os.environ.get("IMAGE_PROVIDER", "moss")).strip().lower()

    if force_mock or req_provider in ("mock", "mock_runtime"):
        LOGGER.info("CUDA unavailable or IMAGE_MOCK set; initializing offline mock ImageRuntime.")
        provider = MockImageProvider(device="cpu", allow_synthetic_mock=True)
        return ImageRuntime(pipe=None, device="cpu", is_mock=True, provider=provider)

    is_zerogpu = bool(os.environ.get("SPACES_ZERO_GPU") or os.environ.get("SPACE_ID"))
    if not torch.cuda.is_available() and device == "cuda" and not is_zerogpu:
        LOGGER.info("CUDA unavailable and not running in ZeroGPU; initializing offline mock ImageRuntime.")
        provider = MockImageProvider(device="cpu", allow_synthetic_mock=True)
        return ImageRuntime(pipe=None, device="cpu", is_mock=True, provider=provider)

    # 1. Primary uncensored engine: OpenMOSS-Team/MOSS-Image-SFT
    if req_provider in ("moss", "moss_image_sft", "moss-image-sft", "moss_image", "moss_sft"):
        try:
            moss_provider = MOSSImageProvider(device=device)
            LOGGER.info("Loading MOSS-Image-SFT from %s on %s...", MOSS_MODEL_ID, device)
            pipe = moss_provider.load_pipeline()
            runtime = ImageRuntime(pipe=pipe, device=device, is_mock=False, provider=moss_provider)
            runtime.ip_adapter_loaded = False
            LOGGER.info("MOSSImageProvider successfully loaded on %s.", device)
            return runtime
        except Exception as exc:
            LOGGER.warning(
                "Failed to initialize MOSSImageProvider (%s): %s. Falling back to Realistic Vision V5.1.",
                MOSS_MODEL_ID,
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
