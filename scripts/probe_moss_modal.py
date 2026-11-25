"""Modal L40S GPU R&D Probe for OpenMOSS-Team/MOSS-Image-SFT Migration (Milestone 1).

Implements:
1. Feature 1: Redirect-safe Civitai.red + Hugging Face asset downloader on shruti-hf-cache
   using ephemeral runtime modal.Secret.from_dict (zero key persistence or logging).
2. Feature 2: Self-contained MOSSImageEditPatch (Qwen3.5-VL Picture 1: + AutoencoderKLFlux2
   2x2 ref_latents + DiT RoPE r-axis t=0 modulation + isolate_refs + ref_kv_cache) and
   7-arm A/B identity evaluation (armV5 vs prompt-only + LoRAs).
3. Feature 3: Unified MOSSLoRALoader + MultiLoRALinear (all 4 tensor schemas, dynamic ranks,
   omitted Layer 22 handling, unmerged FP32 DMD Turbo accumulation) and full transformer
   checkpoint swaps (3013588 Refined Realism, 3015709 FinalCut).
4. Feature 4: ZeroGPU sm_120 / 48 GB VRAM, host RAM, latency, CPU-offload, and
   Umranz/Shruti-Soft-2.6b (lfm2) co-residency telemetry.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "moss_m1_probe"

app = modal.App("shruti-moss-m1-probe")
hf_cache = modal.Volume.from_name("shruti-hf-cache", create_if_missing=True)

# Ephemeral secret evaluated only at runtime from transient env var; never persisted/logged.
civitai_secret = modal.Secret.from_dict({"CIVITAI_API_KEY": os.environ.get("CIVITAI_API_KEY", "")})

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "torchvision",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "diffusers>=0.38.0,<0.42.0",
        "transformers>=5.15.0,<5.21.0",
        "accelerate>=1.10.0,<1.16.0",
        "safetensors>=0.6.0",
        "peft>=0.18.1,<0.22.0",
        "huggingface-hub>=0.34.0",
        "hf-transfer",
        "httpx>=0.27",
        "pillow>=10.0.0",
        "numpy>=1.26.0,<3.0.0",
        "psutil",
        "einops",
        "requests",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(
        ROOT / "static" / "shruti_identity_facecrop.png",
        "/root/refs/shruti_identity_facecrop.png",
    )
    .add_local_file(
        ROOT / "static" / "shruti_identity.png",
        "/root/refs/shruti_identity.png",
    )
)

# --- Constants matching image_backend.py & inference.py ---
SHRUTI_LLM_ID = "Umranz/Shruti-Soft-2.6b"
SHRUTI_LLM_REV = "357f92045a5cef5aa71b875e8f17e64bff37f320"
SHRUTI_LLM_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "model-*.safetensors",
]

MOSS_REPO_ID = "OpenMOSS-Team/MOSS-Image-SFT"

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

SHRUTI_SELFIE_STYLE_PROMPT = (
    "beautiful cozy selfie, close-up upper-body framing, "
    "slightly high-angle smartphone selfie, direct eye contact, "
    "gentle affectionate smile, soft flattering ambient lighting, "
    "cozy romantic atmosphere, warm feminine aesthetic, "
    "realistic skin texture, shallow depth of field, "
    "tasteful elegant styling, charming and cute, "
    "natural pose with one arm extended holding the phone"
)

SHRUTI_PHOTO_STYLE_PROMPT = (
    "photorealistic, highly detailed, natural looking, realistic skin texture, "
    "soft flattering lighting, attractive composition, "
    "natural candid portrait, shallow depth of field, soft background blur, "
    "clean facial symmetry, warm inviting expression, "
    "feminine and visually appealing, polished but natural, "
    "high quality lifestyle photography"
)

SHRUTI_NEGATIVE_PROMPT = (
    "ugly, bad anatomy, bad proportions, deformed face, distorted eyes, "
    "asymmetrical face, extra fingers, extra limbs, malformed hands, "
    "low quality, blurry, overexposed, underexposed, flat lighting, "
    "cartoon, anime, painting, cgi, 3d render, plastic skin, waxy skin, "
    "watermarks, text, out of frame"
)

CIVITAI_ARTIFACTS = [
    {
        "key": "turbo_4step_v2_f32",
        "model_id": 3006599,
        "version_id": 3414934,
        "file_id": 3307673,
        "filename": "moss_image_sft_4step_v2.0.safetensors",
        "kind": "lora",
        "role": "Primary 4-step F32 DMD Turbo LoRA",
    },
    {
        "key": "turbo_4step_v2_bf16",
        "model_id": 3006599,
        "version_id": 3414934,
        "file_id": 3307675,
        "filename": "moss_image_sft_4_steps_lora_v2_600_avg_rank_72_bf16.safetensors",
        "kind": "lora",
        "role": "4-step BF16 dynamic-rank Turbo LoRA",
    },
    {
        "key": "turbo_8step_latest_f32",
        "model_id": 3006599,
        "version_id": 3478963,
        "file_id": 3384942,
        "filename": "MOSS_Image_SFT_8_steps_dmd_Latest.safetensors",
        "kind": "lora",
        "role": "8-step F32 DMD Latest Turbo LoRA",
    },
    {
        "key": "turbo_8step_dmd2_f32",
        "model_id": 3006599,
        "version_id": 3420002,
        "file_id": 3313796,
        "filename": "lodestones-8-steps-dmd2-lora.safetensors",
        "kind": "lora",
        "role": "8-step F32 DMD2 v2 Turbo LoRA",
    },
    {
        "key": "realism_enhancer",
        "model_id": 3023438,
        "version_id": 3433342,
        "file_id": 3329740,
        "filename": "Moss-RealismEnhancer-V1.safetensors",
        "kind": "lora",
        "role": "Realism Enhancer LoRA (41 layers, no L22)",
    },
    {
        "key": "refined_realism_8step_ckpt",
        "model_id": 3013588,
        "version_id": 3457856,
        "file_id": 3359265,
        "filename": "MOSS_Refined_Realism_bf16_V3_8steps.safetensors",
        "kind": "checkpoint",
        "role": "Full 378-tensor BF16 DiT Checkpoint Swap (8 steps)",
    },
    {
        "key": "finalcut_fp16_ckpt",
        "model_id": 3015709,
        "version_id": 3423234,
        "file_id": 3329530,
        "filename": "moss_image_finalcut_base_sft_fp16.safetensors",
        "kind": "checkpoint",
        "role": "Full 378-tensor F16->BF16 DiT Checkpoint Swap",
    },
    {
        "key": "patakha_koli_dress",
        "model_id": 3044092,
        "version_id": 3460396,
        "file_id": 3362350,
        "filename": "Patakha_Koli_Moss_v1.safetensors",
        "kind": "lora",
        "role": "Sarcastic TOFU Patakha Koli Dress LoRA",
    },
    {
        "key": "choli_and_saya",
        "model_id": 3044232,
        "version_id": 3460555,
        "file_id": 3362545,
        "filename": "Choli_Saya_Moss_v1.safetensors",
        "kind": "lora",
        "role": "Sarcastic TOFU Choli & Saya LoRA",
    },
    {
        "key": "desi_sensual_vibes",
        "model_id": 3062590,
        "version_id": 3485948,
        "file_id": 3393914,
        "filename": "Desi_S_Vibes_Moss_v1.safetensors",
        "kind": "lora",
        "role": "Sarcastic TOFU Desi Sensual Vibes LoRA",
    },
    {
        "key": "desi_gajra_attire",
        "model_id": 3045754,
        "version_id": 3462550,
        "file_id": 3364994,
        "filename": "Desi_GajraAttire_Moss_v1.safetensors",
        "kind": "lora",
        "role": "Sarcastic TOFU Desi Gajra Attire LoRA",
    },
]


# ==============================================================================
# Feature 1: Redirect-Safe Civitai & Hugging Face Downloader
# ==============================================================================

def _validate_safetensors_file(path: Path, expected_bytes: int | None = None) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    size = path.stat().st_size
    if size < 1024:
        return False, f"too_small:{size}"
    if expected_bytes and abs(size - expected_bytes) > max(4096, int(expected_bytes * 0.02)):
        return False, f"size_mismatch:{size}!={expected_bytes}"
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 16 or head.lstrip().startswith(b"<"):
        return False, f"invalid_header_or_html:{head[:8]!r}"
    header_len = int.from_bytes(head[:8], "little")
    if header_len < 2 or header_len > 100_000_000 or head[8:9] != b"{":
        return False, f"bad_safetensors_header_len:{header_len}"
    return True, f"ok:{size}"


@app.function(
    image=image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[civitai_secret],
    cpu=4,
    memory=8192,
    timeout=3600,
)
def download_all_assets() -> dict[str, Any]:
    sys.modules.setdefault("torchaudio", None)
    from urllib.parse import urljoin, urlparse

    import httpx
    from huggingface_hub import hf_hub_download, snapshot_download

    hf_root = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface"))
    civitai_dir = hf_root / "civitai_moss_assets"
    civitai_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"hf": {}, "civitai": {}}

    # 1. Hugging Face downloads
    t0 = time.monotonic()
    sft_dir = snapshot_download(
        MOSS_REPO_ID,
        ignore_patterns=["assets/*", "*.webp", "*.svg"],
    )
    report["hf"]["moss_image_sft"] = {
        "repo": MOSS_REPO_ID,
        "local_dir": sft_dir,
        "secs": round(time.monotonic() - t0, 2),
    }

    t0 = time.monotonic()
    llm_dir = hf_root / "shruti-merged" / SHRUTI_LLM_REV
    llm_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        SHRUTI_LLM_ID,
        revision=SHRUTI_LLM_REV,
        local_dir=str(llm_dir),
        allow_patterns=SHRUTI_LLM_FILES,
    )
    report["hf"]["shruti_llm"] = {
        "repo": SHRUTI_LLM_ID,
        "revision": SHRUTI_LLM_REV,
        "local_dir": str(llm_dir),
        "secs": round(time.monotonic() - t0, 2),
    }

    hf_files = {
        "nsfw_lora": ("axiomofmind/Moss-image-nsfw-uncensored-lora", "pytorch_lora_weights.safetensors"),
        "nsfw_cfg": ("axiomofmind/Moss-image-nsfw-uncensored-lora", "adapter_config.json"),
        "beauty_lora": ("axiomofmind/Moss-image-beauty-lora", "pytorch_lora_weights.safetensors"),
        "beauty_cfg": ("axiomofmind/Moss-image-beauty-lora", "adapter_config.json"),
        "armV5": ("akhaliq/MOSS-Image-Edit-HQ", "weights/armV5/armV5.safetensors"),
        "qwen35_preproc": ("Qwen/Qwen3.5-9B", "preprocessor_config.json"),
    }
    for key, (repo_id, fname) in hf_files.items():
        t1 = time.monotonic()
        p = hf_hub_download(repo_id=repo_id, filename=fname)
        report["hf"][key] = {
            "repo": repo_id,
            "filename": fname,
            "local_path": p,
            "size_bytes": Path(p).stat().st_size,
            "secs": round(time.monotonic() - t1, 2),
        }

    # 2. Civitai downloads (redirect-safe, strip Authorization on cross-host CDN hops)
    api_key = os.environ.get("CIVITAI_API_KEY", "").strip()
    model_meta_cache: dict[int, dict[str, Any]] = {}

    with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(120.0, connect=30.0)) as client:
        for item in CIVITAI_ARTIFACTS:
            key = item["key"]
            model_id = item["model_id"]
            version_id = item["version_id"]
            file_id = item["file_id"]
            dest = civitai_dir / f"{model_id}_{version_id}_{file_id}_{item['filename']}"

            if model_id not in model_meta_cache:
                meta_resp = client.get(f"https://civitai.red/api/v1/models/{model_id}")
                meta_resp.raise_for_status()
                model_meta_cache[model_id] = meta_resp.json()

            expected_bytes = None
            for mv in model_meta_cache[model_id].get("modelVersions", []):
                if mv.get("id") == version_id:
                    for fmeta in mv.get("files", []):
                        if fmeta.get("id") == file_id and fmeta.get("sizeKB"):
                            expected_bytes = int(float(fmeta["sizeKB"]) * 1024)
                            break

            ok_existing, reason_existing = _validate_safetensors_file(dest, expected_bytes)
            if ok_existing:
                report["civitai"][key] = {
                    "model_id": model_id,
                    "version_id": version_id,
                    "file_id": file_id,
                    "local_path": str(dest),
                    "size_bytes": dest.stat().st_size,
                    "cached": True,
                    "status": reason_existing,
                }
                continue

            if not api_key:
                raise RuntimeError(
                    f"CIVITAI_API_KEY missing in ephemeral secret while downloading {key} ({model_id}/{file_id})"
                )

            t_dl = time.monotonic()
            curr_url = f"https://civitai.red/api/download/models/{version_id}?fileId={file_id}"
            part = dest.with_suffix(".safetensors.part")
            if part.exists():
                part.unlink()

            hop_hosts: list[str] = []
            resp_stream = None
            for _hop in range(10):
                parsed = urlparse(curr_url)
                hop_hosts.append(parsed.netloc)
                headers: dict[str, str] = {"User-Agent": "Shruti-MOSS-Probe/1.0"}
                if parsed.netloc.endswith(("civitai.red", "civitai.com")):
                    headers["Authorization"] = f"Bearer {api_key}"

                req = client.build_request("GET", curr_url, headers=headers)
                resp = client.send(req, stream=True)
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location", "")
                    resp.close()
                    if not loc:
                        raise RuntimeError(f"Empty redirect location for {key} from {parsed.netloc}")
                    next_url = urljoin(curr_url, loc)
                    if "/login" in urlparse(next_url).path:
                        raise RuntimeError(
                            f"Civitai authentication rejected (redirected to /login) for {key} ({model_id}/{file_id})"
                        )
                    curr_url = next_url
                    continue
                if resp.status_code != 200:
                    body_preview = resp.read()[:256].decode("utf-8", errors="replace")
                    resp.close()
                    raise RuntimeError(
                        f"HTTP {resp.status_code} downloading {key} from {parsed.netloc}: {body_preview}"
                    )
                resp_stream = resp
                break

            if resp_stream is None:
                raise RuntimeError(f"Exceeded max redirects downloading {key}")

            try:
                written = 0
                with open(part, "wb") as f_out:
                    for chunk in resp_stream.iter_bytes(chunk_size=1024 * 1024):
                        f_out.write(chunk)
                        written += len(chunk)
            finally:
                resp_stream.close()

            ok_new, reason_new = _validate_safetensors_file(part, expected_bytes)
            if not ok_new:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded file failed validation for {key}: {reason_new}")
            part.replace(dest)

            report["civitai"][key] = {
                "model_id": model_id,
                "version_id": version_id,
                "file_id": file_id,
                "local_path": str(dest),
                "size_bytes": dest.stat().st_size,
                "expected_bytes": expected_bytes,
                "cached": False,
                "hops": hop_hosts,
                "secs": round(time.monotonic() - t_dl, 2),
                "status": reason_new,
            }

    hf_cache.commit()
    return report


# ==============================================================================
# Shared GPU Runtime Helpers (LoRA Loader, Checkpoint Swap, Edit Patch, Telemetry)
# ==============================================================================

def _build_runtime_classes():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from safetensors.torch import load_file
    from torch import nn

    LORA_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
    _KEY_RE = re.compile(
        r"^(?:base_model\.model\.)?(?:transformer\.|diffusion_model\.)?"
        r"layers\.(\d+)\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)\."
        r"(lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)$"
    )

    class _LoRAAdapter(nn.Module):
        def __init__(
            self,
            in_features: int,
            out_features: int,
            rank: int,
            alpha: float,
            scale: float,
            dtype: torch.dtype,
            down_w: torch.Tensor,
            up_w: torch.Tensor,
        ):
            super().__init__()
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = float(scale)
            self.down = nn.Linear(in_features, rank, bias=False, dtype=dtype)
            self.up = nn.Linear(rank, out_features, bias=False, dtype=dtype)
            with torch.no_grad():
                self.down.weight.copy_(down_w.to(dtype))
                self.up.weight.copy_(up_w.to(dtype))
            self.requires_grad_(False)

    class MultiLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.adapters = nn.ModuleDict()
            self._order: list[str] = []

        @property
        def weight(self):
            return self.base.weight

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

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self._order:
                return out
            acc: torch.Tensor | None = None
            for name in self._order:
                adapter = self.adapters[name]
                if adapter.scale == 0.0:
                    continue
                w_dtype = adapter.down.weight.dtype
                x_in = x if x.dtype == w_dtype else x.to(w_dtype)
                delta = adapter.up(adapter.down(x_in)) * (adapter.scale * adapter.alpha / adapter.rank)
                delta_f32 = delta if delta.dtype == torch.float32 else delta.float()
                acc = delta_f32 if acc is None else (acc + delta_f32)
            if acc is None:
                return out
            return out + acc.to(out.dtype)

    class MOSSLoRALoader:
        @staticmethod
        def parse_lora_state_dict(path: str | Path) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[str, Any]]:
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
                m = _KEY_RE.match(k)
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
        def attach(transformer: nn.Module, name: str, path: str | Path, scale: float = 1.0) -> dict[str, Any]:
            grouped, meta = MOSSLoRALoader.parse_lora_state_dict(path)
            attached_count = 0
            skipped_absent = 0
            for layer_idx, layer in enumerate(transformer.layers):
                for mod in LORA_TARGETS:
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
        def detach(transformer: nn.Module, name: str) -> None:
            for layer in transformer.layers:
                for mod in LORA_TARGETS:
                    cur = layer.proj[mod]
                    if isinstance(cur, MultiLoRALinear):
                        cur.remove_adapter(name)
                        if len(cur.adapters) == 0:
                            layer.proj[mod] = cur.base

        @staticmethod
        def detach_all(transformer: nn.Module) -> None:
            for layer in transformer.layers:
                for mod in LORA_TARGETS:
                    cur = layer.proj[mod]
                    if isinstance(cur, MultiLoRALinear):
                        layer.proj[mod] = cur.base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def swap_transformer_checkpoint(pipe: Any, ckpt_path: str | Path, target_dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
        MOSSLoRALoader.detach_all(pipe.transformer)
        raw_sd = load_file(str(ckpt_path), device="cpu")
        expected_keys = set(pipe.transformer.state_dict().keys())
        mapped: dict[str, torch.Tensor] = {}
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
            val = v.to(target_dtype) if v.is_floating_point() and v.dtype != target_dtype else v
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
            mapped["rope.bands"] = pipe.transformer.rope._default_bands(torch.device("cpu"))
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
            "loaded_dtype": str(target_dtype).replace("torch.", ""),
        }

    def restore_base_transformer(pipe: Any, sft_dir: str | Path) -> None:
        MOSSLoRALoader.detach_all(pipe.transformer)
        tr_dir = Path(sft_dir) / "transformer"
        merged: dict[str, torch.Tensor] = {}
        for shard in sorted(tr_dir.glob("*.safetensors")):
            merged.update(load_file(str(shard), device="cpu"))
        pipe.transformer.load_state_dict(merged, strict=True)

    # ------------------------------------------------------------------
    # Feature 2: Self-Contained MOSSImageEditPatch (Zero ai-toolkit dep)
    # ------------------------------------------------------------------
    class MOSSImageEditPatch:
        def __init__(self, pipe: Any, vlm_max_pixels: int = 262144, control_image_max_pixels: int = 524288):
            from transformers import Qwen2VLImageProcessor

            self.pipe = pipe
            self.vlm_max_pixels = vlm_max_pixels
            self.control_image_max_pixels = control_image_max_pixels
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

        def encode_prompt_with_refs(
            self, prompt: str, ref_images: list[Image.Image]
        ) -> tuple[torch.Tensor, torch.Tensor]:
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
            mask = torch.ones((1, out.shape[0]), dtype=torch.bool, device=out.device)
            return embeds, mask

        def encode_ref_latent(self, pil_img: Image.Image) -> torch.Tensor:
            import numpy as np

            img = self._resize_to_area(pil_img, self.control_image_max_pixels, mult=16, min_edge=32)
            arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            dev = self.pipe._execution_device
            x = x.to(device=dev, dtype=self.pipe.vae.dtype)
            with torch.no_grad():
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
                            return torch.cat(
                                (
                                    h[:, :split] * (1 + m[sc][:, None]) + m[sh][:, None],
                                    h[:, split:] * (1 + r[sc][:, None]) + r[sh][:, None],
                                ),
                                dim=1,
                            )

                        def gate(h, g):
                            return torch.cat(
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
                                k_rot[:, :, ref_span[0] : ref_span[1]].clone(memory_format=torch.contiguous_format),
                                v_h[:, :, ref_span[0] : ref_span[1]].clone(memory_format=torch.contiguous_format),
                            )
                        )
                    if kv_cache is not None:
                        k_rot = torch.cat((k_rot, kv_cache[0].to(device=k_rot.device, dtype=k_rot.dtype)), dim=2)
                        v_h = torch.cat((v_h, kv_cache[1].to(device=v_h.device, dtype=v_h.dtype)), dim=2)

                    q_rot = q_rot.to(v_h.dtype)
                    k_rot = k_rot.to(v_h.dtype)
                    if isolate_split is not None:
                        live = F.scaled_dot_product_attention(q_rot[:, :, :isolate_split], k_rot, v_h)
                        ref = F.scaled_dot_product_attention(
                            q_rot[:, :, isolate_split:],
                            k_rot[:, :, isolate_split:],
                            v_h[:, :, isolate_split:],
                        )
                        attn_out = torch.cat((live, ref), dim=2)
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

            def _rope_from_coords(coords: torch.Tensor) -> torch.Tensor:
                bands = tr.rope.bands
                if bands.dtype != torch.float32 or bands.device != coords.device:
                    bands = tr.rope._default_bands(coords.device)
                    tr.rope.bands = bands
                phase = coords.unsqueeze(-1) * bands
                return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)

            def _image_coords(r_idx: int, f_val: int, h_sz: int, w_sz: int, device: torch.device) -> torch.Tensor:
                hh, ww = torch.meshgrid(
                    torch.arange(h_sz, device=device, dtype=torch.float32),
                    torch.arange(w_sz, device=device, dtype=torch.float32),
                    indexing="ij",
                )
                coords = torch.zeros(h_sz * w_sz, 4, device=device, dtype=torch.float32)
                coords[:, 0] = float(r_idx)
                coords[:, 1] = float(f_val)
                coords[:, 2] = (hh - (h_sz - 1) / 2.0).flatten()
                coords[:, 3] = (ww - (w_sz - 1) / 2.0).flatten()
                return coords

            def _time_mod(times: torch.Tensor):
                half = tr.config.freq_dim // 2
                freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
                phase = times.double()[:, None] * freq
                embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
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
                    mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
                times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1).expand(batch)
                mod, head = _time_mod(times)

                context = encoder_hidden_states[0:1, mask[0].bool()]
                text_len = context.shape[1]
                num_image = height * width
                num_live = num_image + text_len

                video = hidden_states[0:1].flatten(2).transpose(1, 2)
                video = tr.video_embedder(video.to(tr.video_embedder.weight.dtype).contiguous())

                img_coords = _image_coords(0, text_len, height, width, hidden_states.device)
                txt_coords = torch.zeros(text_len, 4, device=hidden_states.device, dtype=torch.float32)
                txt_coords[:, 1] = torch.arange(text_len, device=hidden_states.device, dtype=torch.float32)
                live_coords = torch.cat((img_coords, txt_coords), dim=0)

                reuse_refs = ref_kv_cache is not None and "kv" in ref_kv_cache
                num_ref = 0
                modulation: Any = mod
                isolate_split = None

                if reuse_refs:
                    rope = _rope_from_coords(live_coords).to(video.dtype)
                    text = tr.text_embedder(context, rope[:, num_image:num_live])
                    x = torch.cat((video, text), dim=1)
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
                    ref_cat = torch.cat(ref_toks, dim=0).unsqueeze(0).to(
                        device=hidden_states.device, dtype=tr.video_embedder.weight.dtype
                    )
                    ref_emb = tr.video_embedder(ref_cat)
                    num_ref = ref_emb.shape[1]
                    all_coords = torch.cat((live_coords, torch.cat(ref_coords, dim=0)), dim=0)
                    rope = _rope_from_coords(all_coords).to(video.dtype)
                    text = tr.text_embedder(context, rope[:, num_image:num_live])
                    x = torch.cat((video, text, ref_emb), dim=1)
                    ref_mod, _ = _time_mod(torch.zeros_like(times))
                    modulation = (mod, ref_mod, num_live)
                    if isolate_refs:
                        isolate_split = num_live

                capture = ref_kv_cache is not None and not reuse_refs and num_ref > 0
                captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for layer_idx, layer in enumerate(tr.layers):
                    if layer_idx in skip_set:
                        continue
                    if capture:
                        slot: list[tuple[torch.Tensor, torch.Tensor]] = []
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

        @torch.no_grad()
        def generate(
            self,
            prompt: str,
            ref_images: list[Image.Image],
            *,
            height: int = 1024,
            width: int = 1024,
            num_inference_steps: int = 50,
            guidance_scale: float = 3.0,
            negative_prompt: str = "",
            seed: int = 4201,
            uncond_skip_layers: tuple[int, ...] = (22,),
        ) -> tuple[Image.Image, dict[str, float]]:
            from diffusers.utils.torch_utils import randn_tensor

            self.install()
            device = self.pipe._execution_device

            t_enc0 = time.monotonic()
            pos, pos_mask = self.encode_prompt_with_refs(prompt, ref_images)
            do_cfg = guidance_scale != 1.0
            if do_cfg:
                neg, neg_mask = self.encode_prompt_with_refs(negative_prompt, ref_images)
            ref_lats = [self.encode_ref_latent(im) for im in ref_images]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            encode_secs = time.monotonic() - t_enc0

            t_den0 = time.monotonic()
            gen = torch.Generator(device="cpu").manual_seed(seed)
            shape = (1, self.pipe.transformer.config.latent_channels, height // 16, width // 16)
            latents = randn_tensor(shape, generator=gen, device=device, dtype=torch.float32)
            self.pipe.scheduler.set_timesteps(num_inference_steps, device=device)
            cond_cache: dict[str, Any] = {}
            uncond_cache: dict[str, Any] = {}

            for timestep in self.pipe.scheduler.timesteps:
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
            if torch.cuda.is_available():
                torch.cuda.synchronize()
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
            self.pipe.maybe_free_model_hooks()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            decode_secs = time.monotonic() - t_dec0

            return pil_out, {
                "encode_secs": round(encode_secs, 3),
                "denoise_secs": round(denoise_secs, 3),
                "decode_secs": round(decode_secs, 3),
            }

    return MOSSLoRALoader, swap_transformer_checkpoint, restore_base_transformer, MOSSImageEditPatch


def _load_moss_pipeline(sft_dir: str | Path):
    import torch
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoModel, AutoTokenizer

    sft_path = Path(sft_dir)
    if str(sft_path) not in sys.path:
        sys.path.insert(0, str(sft_path))
    from pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer

    transformer = MOSSImageTransformer.from_pretrained(
        str(sft_path / "transformer"), torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(sft_path / "tokenizer"), local_files_only=True)
    text_encoder = AutoModel.from_pretrained(
        str(sft_path / "text_encoder"), dtype=torch.bfloat16, local_files_only=True
    ).eval()
    vae = AutoencoderKLFlux2.from_pretrained(
        str(sft_path / "vae"), torch_dtype=torch.float32, local_files_only=True
    ).eval()
    scheduler = MOSSImageScheduler.from_pretrained(str(sft_path / "scheduler"), local_files_only=True)
    return MOSSImagePipeline(transformer, scheduler, text_encoder, tokenizer, vae)


def _timed_t2i_generate(
    pipe: Any,
    prompt: str,
    *,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 50,
    guidance_scale: float = 3.0,
    negative_prompt: str = "",
    seed: int = 4242,
    uncond_skip_layers: tuple[int, ...] = (22,),
):
    import torch

    timings: dict[str, float] = {}
    orig_encode = pipe.encode_prompt
    orig_decode = pipe.vae.decode

    def wrapped_encode(*args, **kwargs):
        t0 = time.monotonic()
        res = orig_encode(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings["encode_secs"] = timings.get("encode_secs", 0.0) + (time.monotonic() - t0)
        return res

    def wrapped_decode(*args, **kwargs):
        t0 = time.monotonic()
        res = orig_decode(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings["decode_secs"] = timings.get("decode_secs", 0.0) + (time.monotonic() - t0)
        return res

    pipe.encode_prompt = wrapped_encode
    pipe.vae.decode = wrapped_decode
    try:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_all = time.monotonic()
        out = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
            generator=gen,
            uncond_skip_layers=uncond_skip_layers,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total = time.monotonic() - t_all
    finally:
        pipe.encode_prompt = orig_encode
        pipe.vae.decode = orig_decode

    enc = timings.get("encode_secs", 0.0)
    dec = timings.get("decode_secs", 0.0)
    den = max(0.0, total - enc - dec)
    return out.images[0], {
        "encode_secs": round(enc, 3),
        "denoise_secs": round(den, 3),
        "decode_secs": round(dec, 3),
    }


def _pil_to_png_bytes(img) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mem_stats() -> dict[str, float]:
    import psutil
    import torch

    proc = psutil.Process(os.getpid())
    return {
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "reserved_vram_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        "host_rss_gb": round(proc.memory_info().rss / (1024**3), 3),
    }


# ==============================================================================
# GPU Probe 1: Environment, Co-Residency, VRAM/Offload Matrix & 7-Arm A/B
# ==============================================================================

@app.function(
    image=image,
    gpu="L40S",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=3600,
)
def probe_vram_and_ab(asset_manifest: dict[str, Any]) -> dict[str, Any]:
    sys.modules.setdefault("torchaudio", None)
    import gc

    import accelerate
    import diffusers
    import peft
    import psutil
    import safetensors
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MOSSLoRALoader, _, _, MOSSImageEditPatch = _build_runtime_classes()

    props = torch.cuda.get_device_properties(0)
    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "safetensors": safetensors.__version__,
        "peft": peft.__version__,
        "gpu_name": props.name,
        "gpu_vram_gb": round(props.total_memory / (1024**3), 2),
        "gpu_sm": f"{props.major}.{props.minor}",
        "host_ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }

    sft_dir = asset_manifest["hf"]["moss_image_sft"]["local_dir"]
    llm_dir = asset_manifest["hf"]["shruti_llm"]["local_dir"]
    arm_v5_path = asset_manifest["hf"]["armV5"]["local_path"]
    beauty_path = asset_manifest["hf"]["beauty_lora"]["local_path"]
    turbo4_f32_path = asset_manifest["civitai"]["turbo_4step_v2_f32"]["local_path"]
    turbo8_latest_path = asset_manifest["civitai"]["turbo_8step_latest_f32"]["local_path"]
    realism_path = asset_manifest["civitai"]["realism_enhancer"]["local_path"]

    runs: list[dict[str, Any]] = []
    images_out: dict[str, bytes] = {}
    coresidency_report: dict[str, Any] = {}

    def record_run(category: str, name: str, rel_path: str, pil_img: Image.Image, load_s: float, timings: dict[str, float], extra: dict[str, Any]):
        png_bytes = _pil_to_png_bytes(pil_img)
        images_out[rel_path] = png_bytes
        stats = _mem_stats()
        total_s = round(timings["encode_secs"] + timings["denoise_secs"] + timings["decode_secs"], 3)
        entry = {
            "category": category,
            "name": name,
            "output_png_path": rel_path,
            "image_size_bytes": len(png_bytes),
            "load_secs": round(load_s, 3),
            **timings,
            "total_secs": total_s,
            **stats,
            **extra,
        }
        runs.append(entry)
        print(f"[{category}] {name}: total={total_s}s, peak_vram={stats['peak_vram_gb']}GB, rss={stats['host_rss_gb']}GB")

    # 1. Shruti-Soft-2.6b (lfm2) load + chat + MOSS co-residency
    t0 = time.monotonic()
    llm_tok = AutoTokenizer.from_pretrained(llm_dir, local_files_only=True, trust_remote_code=False)
    llm_model = AutoModelForCausalLM.from_pretrained(
        llm_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    assert llm_model.config.model_type == "lfm2", f"Unexpected model_type={llm_model.config.model_type}"
    llm_model.to("cuda").eval()
    torch.cuda.synchronize()
    llm_load_secs = round(time.monotonic() - t0, 3)
    llm_vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 3)

    t_chat = time.monotonic()
    chat_inputs = llm_tok.apply_chat_template(
        [{"role": "user", "content": "Send me a selfie"}],
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    ).to("cuda")
    with torch.inference_mode():
        gen_ids = llm_model.generate(**chat_inputs, max_new_tokens=32, do_sample=False)
    reply_txt = llm_tok.decode(gen_ids[0][chat_inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
    llm_chat_secs = round(time.monotonic() - t_chat, 3)

    coresidency_report["shruti_llm"] = {
        "model_type": llm_model.config.model_type,
        "load_secs": llm_load_secs,
        "vram_allocated_gb": llm_vram_gb,
        "chat_gen_secs": llm_chat_secs,
        "sample_reply": reply_txt,
    }

    t_moss0 = time.monotonic()
    pipe = _load_moss_pipeline(sft_dir)
    moss_cpu_load_secs = round(time.monotonic() - t_moss0, 3)

    # Co-resident with enable_model_cpu_offload()
    t_off = time.monotonic()
    pipe.enable_model_cpu_offload()
    offload_setup_secs = round(time.monotonic() - t_off, 3)
    MOSSLoRALoader.attach(pipe.transformer, "turbo4", turbo4_f32_path, scale=1.0)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, wearing a casual pastel top, {SHRUTI_SELFIE_STYLE_PROMPT}",
        num_inference_steps=4,
        guidance_scale=1.0,
        uncond_skip_layers=(),
        seed=4242,
    )
    record_run(
        "coresidency",
        "shruti_llm_cuda_plus_moss_offload_turbo4",
        "bench/coresidency_offload_turbo4.png",
        img,
        moss_cpu_load_secs + offload_setup_secs,
        t_info,
        {"mode": "llm_cuda+moss_cpu_offload", "steps": 4, "cfg": 1.0},
    )
    coresidency_report["llm_plus_moss_cpu_offload"] = runs[-1]
    MOSSLoRALoader.detach_all(pipe.transformer)

    # Co-resident resident attempt (both on CUDA)
    pipe_res = _load_moss_pipeline(sft_dir)
    try:
        t_res = time.monotonic()
        pipe_res.to("cuda")
        res_move_secs = round(time.monotonic() - t_res, 3)
        MOSSLoRALoader.attach(pipe_res.transformer, "turbo4", turbo4_f32_path, scale=1.0)
        torch.cuda.reset_peak_memory_stats()
        img_r, t_r = _timed_t2i_generate(
            pipe_res,
            f"{SHRUTI_IDENTITY_PROMPT}, wearing a casual pastel top, {SHRUTI_SELFIE_STYLE_PROMPT}",
            num_inference_steps=4,
            guidance_scale=1.0,
            uncond_skip_layers=(),
            seed=4242,
        )
        record_run(
            "coresidency",
            "shruti_llm_cuda_plus_moss_resident_turbo4",
            "bench/coresidency_resident_turbo4.png",
            img_r,
            res_move_secs,
            t_r,
            {"mode": "llm_cuda+moss_resident", "steps": 4, "cfg": 1.0},
        )
        coresidency_report["llm_plus_moss_resident"] = {"status": "fit", **runs[-1]}
    except torch.cuda.OutOfMemoryError as oom_exc:
        coresidency_report["llm_plus_moss_resident"] = {
            "status": "oom",
            "error": str(oom_exc)[:300],
            **_mem_stats(),
        }
    finally:
        del pipe_res, llm_model, llm_tok
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Offloaded MOSS-only Matrix (on `pipe` which has enable_model_cpu_offload)
    edit_patch = MOSSImageEditPatch(pipe)
    ref_face = Image.open("/root/refs/shruti_identity_facecrop.png").convert("RGB")
    ref_full = Image.open("/root/refs/shruti_identity.png").convert("RGB")

    # Offload Base 30-step
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=30,
        guidance_scale=3.0,
        negative_prompt=SHRUTI_NEGATIVE_PROMPT,
        uncond_skip_layers=(22,),
        seed=4242,
    )
    record_run("vram_offload", "offload_base_30step_cfg3", "bench/offload_base_30step.png", img, 0.0, t_info, {"steps": 30, "cfg": 3.0})

    # Offload Turbo 4-step
    MOSSLoRALoader.attach(pipe.transformer, "turbo4", turbo4_f32_path, scale=1.0)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=4,
        guidance_scale=1.0,
        uncond_skip_layers=(),
        seed=4242,
    )
    record_run("vram_offload", "offload_turbo_4step_cfg1", "bench/offload_turbo_4step.png", img, 0.0, t_info, {"steps": 4, "cfg": 1.0})
    MOSSLoRALoader.detach_all(pipe.transformer)

    # Offload Turbo 8-step + armV5 (confirms MOSSImageEditPatch + MultiLoRALinear under CPU offload!)
    MOSSLoRALoader.attach(pipe.transformer, "armV5", arm_v5_path, scale=0.85)
    MOSSLoRALoader.attach(pipe.transformer, "turbo8", turbo8_latest_path, scale=0.7)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = edit_patch.generate(
        f"A candid photorealistic photo of the exact same young South Asian woman from Picture 1, keeping her face, eyes, and features identical; wearing an elegant red saree with gold border, {SHRUTI_IDENTITY_PROMPT}",
        [ref_face],
        num_inference_steps=8,
        guidance_scale=1.0,
        uncond_skip_layers=(),
        seed=4201,
    )
    record_run("vram_offload", "offload_armV5_turbo8_edit", "bench/offload_armV5_turbo8.png", img, 0.0, t_info, {"steps": 8, "cfg": 1.0})
    MOSSLoRALoader.detach_all(pipe.transformer)
    del pipe, edit_patch
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Resident MOSS-only Matrix + 7-Arm A/B Experiment
    t_load_res = time.monotonic()
    pipe = _load_moss_pipeline(sft_dir)
    pipe.to("cuda")
    torch.cuda.synchronize()
    resident_load_secs = round(time.monotonic() - t_load_res, 3)

    # Resident Base 50-step
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=50,
        guidance_scale=3.0,
        negative_prompt=SHRUTI_NEGATIVE_PROMPT,
        uncond_skip_layers=(22,),
        seed=4242,
    )
    record_run("vram_resident", "resident_base_50step_cfg3", "bench/resident_base_50step.png", img, resident_load_secs, t_info, {"steps": 50, "cfg": 3.0})

    # Resident Base 30-step
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=30,
        guidance_scale=3.0,
        negative_prompt=SHRUTI_NEGATIVE_PROMPT,
        uncond_skip_layers=(22,),
        seed=4242,
    )
    record_run("vram_resident", "resident_base_30step_cfg3", "bench/resident_base_30step.png", img, 0.0, t_info, {"steps": 30, "cfg": 3.0})

    # Resident Turbo 4-step
    MOSSLoRALoader.attach(pipe.transformer, "turbo4", turbo4_f32_path, scale=1.0)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=4,
        guidance_scale=1.0,
        uncond_skip_layers=(),
        seed=4242,
    )
    record_run("vram_resident", "resident_turbo_4step_cfg1", "bench/resident_turbo_4step.png", img, 0.0, t_info, {"steps": 4, "cfg": 1.0})
    MOSSLoRALoader.detach_all(pipe.transformer)

    # Resident Turbo 8-step
    MOSSLoRALoader.attach(pipe.transformer, "turbo8", turbo8_latest_path, scale=0.7)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        f"{SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        num_inference_steps=8,
        guidance_scale=1.0,
        uncond_skip_layers=(),
        seed=4242,
    )
    record_run("vram_resident", "resident_turbo_8step_cfg1", "bench/resident_turbo_8step.png", img, 0.0, t_info, {"steps": 8, "cfg": 1.0})
    MOSSLoRALoader.detach_all(pipe.transformer)

    # 4. Feature 2: 7-Arm A/B Identity Experiment across 2 scenes
    edit_patch = MOSSImageEditPatch(pipe)
    scenes = {
        "scene1_red_saree": {
            "desc": "wearing an elegant red saree with gold border, matching red blouse, small red bindi, softly smiling, candid smartphone selfie indoors near soft daylight",
            "seed": 4201,
        },
        "scene2_lingerie": {
            "desc": "wearing sheer black lace lingerie, sitting on a cozy bed in dim warm candlelight, gentle smile, candid portrait",
            "seed": 4202,
        },
    }

    for sc_key, sc_info in scenes.items():
        sc_desc = sc_info["desc"]
        seed = sc_info["seed"]
        edit_prompt = (
            f"A candid photorealistic photo of the exact same young South Asian woman from Picture 1, "
            f"keeping her face, eyes, and features identical; {sc_desc}, {SHRUTI_IDENTITY_PROMPT}"
        )

        # A1: armV5 (1.0) + facecrop, 50 steps, CFG=3.0
        MOSSLoRALoader.attach(pipe.transformer, "armV5", arm_v5_path, scale=1.0)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = edit_patch.generate(
            edit_prompt, [ref_face], num_inference_steps=50, guidance_scale=3.0, negative_prompt=SHRUTI_NEGATIVE_PROMPT, uncond_skip_layers=(22,), seed=seed
        )
        record_run("ab_identity", f"{sc_key}_A1", f"ab_identity/{sc_key}_A1_armV5_facecrop_50s.png", img, 0.0, t_info, {"arm": "A1", "scene": sc_key, "steps": 50, "cfg": 3.0})

        # A2: armV5 (1.0) + full shruti_identity.png, 50 steps, CFG=3.0
        torch.cuda.reset_peak_memory_stats()
        img, t_info = edit_patch.generate(
            edit_prompt, [ref_full], num_inference_steps=50, guidance_scale=3.0, negative_prompt=SHRUTI_NEGATIVE_PROMPT, uncond_skip_layers=(22,), seed=seed
        )
        record_run("ab_identity", f"{sc_key}_A2", f"ab_identity/{sc_key}_A2_armV5_full_50s.png", img, 0.0, t_info, {"arm": "A2", "scene": sc_key, "steps": 50, "cfg": 3.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

        # A3: armV5 (0.85) + DMD-8step (0.7) + RealismEnhancer (0.7) + facecrop, 8 steps, CFG=1.0
        MOSSLoRALoader.attach(pipe.transformer, "armV5", arm_v5_path, scale=0.85)
        MOSSLoRALoader.attach(pipe.transformer, "turbo8", turbo8_latest_path, scale=0.7)
        MOSSLoRALoader.attach(pipe.transformer, "realism", realism_path, scale=0.7)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = edit_patch.generate(
            edit_prompt, [ref_face], num_inference_steps=8, guidance_scale=1.0, uncond_skip_layers=(), seed=seed
        )
        record_run("ab_identity", f"{sc_key}_A3", f"ab_identity/{sc_key}_A3_armV5_turbo8_realism.png", img, 0.0, t_info, {"arm": "A3", "scene": sc_key, "steps": 8, "cfg": 1.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

        # A4: armV5 (0.7) + Beauty (0.6) + DMD-8step (0.7) + facecrop, 8 steps, CFG=1.0
        MOSSLoRALoader.attach(pipe.transformer, "armV5", arm_v5_path, scale=0.7)
        MOSSLoRALoader.attach(pipe.transformer, "beauty", beauty_path, scale=0.6)
        MOSSLoRALoader.attach(pipe.transformer, "turbo8", turbo8_latest_path, scale=0.7)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = edit_patch.generate(
            f"moss_beauty_style, {edit_prompt}", [ref_face], num_inference_steps=8, guidance_scale=1.0, uncond_skip_layers=(), seed=seed
        )
        record_run("ab_identity", f"{sc_key}_A4", f"ab_identity/{sc_key}_A4_armV5_beauty_turbo8.png", img, 0.0, t_info, {"arm": "A4", "scene": sc_key, "steps": 8, "cfg": 1.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

        # B1: Prompt-only + RealismEnhancer (1.0), 50 steps, CFG=3.0
        MOSSLoRALoader.attach(pipe.transformer, "realism", realism_path, scale=1.0)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = _timed_t2i_generate(
            pipe,
            f"{SHRUTI_IDENTITY_PROMPT}, {sc_desc}, {SHRUTI_PHOTO_STYLE_PROMPT}",
            num_inference_steps=50,
            guidance_scale=3.0,
            negative_prompt=SHRUTI_NEGATIVE_PROMPT,
            uncond_skip_layers=(22,),
            seed=seed,
        )
        record_run("ab_identity", f"{sc_key}_B1", f"ab_identity/{sc_key}_B1_prompt_realism_50s.png", img, 0.0, t_info, {"arm": "B1", "scene": sc_key, "steps": 50, "cfg": 3.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

        # B2: Prompt-only + DMD-8step (0.7) + RealismEnhancer (0.8) + Beauty (0.6), 8 steps, CFG=1.0
        MOSSLoRALoader.attach(pipe.transformer, "turbo8", turbo8_latest_path, scale=0.7)
        MOSSLoRALoader.attach(pipe.transformer, "realism", realism_path, scale=0.8)
        MOSSLoRALoader.attach(pipe.transformer, "beauty", beauty_path, scale=0.6)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = _timed_t2i_generate(
            pipe,
            f"moss_beauty_style, {SHRUTI_IDENTITY_PROMPT}, {sc_desc}, {SHRUTI_PHOTO_STYLE_PROMPT}",
            num_inference_steps=8,
            guidance_scale=1.0,
            uncond_skip_layers=(),
            seed=seed,
        )
        record_run("ab_identity", f"{sc_key}_B2", f"ab_identity/{sc_key}_B2_prompt_turbo8_realism_beauty.png", img, 0.0, t_info, {"arm": "B2", "scene": sc_key, "steps": 8, "cfg": 1.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

        # B3: Prompt-only 4-step + turbo4_f32 (1.0) + RealismEnhancer (0.8), 4 steps, CFG=1.0
        MOSSLoRALoader.attach(pipe.transformer, "turbo4", turbo4_f32_path, scale=1.0)
        MOSSLoRALoader.attach(pipe.transformer, "realism", realism_path, scale=0.8)
        torch.cuda.reset_peak_memory_stats()
        img, t_info = _timed_t2i_generate(
            pipe,
            f"{SHRUTI_IDENTITY_PROMPT}, {sc_desc}, {SHRUTI_PHOTO_STYLE_PROMPT}",
            num_inference_steps=4,
            guidance_scale=1.0,
            uncond_skip_layers=(),
            seed=seed,
        )
        record_run("ab_identity", f"{sc_key}_B3", f"ab_identity/{sc_key}_B3_prompt_turbo4_realism.png", img, 0.0, t_info, {"arm": "B3", "scene": sc_key, "steps": 4, "cfg": 1.0})
        MOSSLoRALoader.detach_all(pipe.transformer)

    return {
        "env": env_info,
        "coresidency": coresidency_report,
        "runs": runs,
        "images": images_out,
    }


# ==============================================================================
# GPU Probe 2: All 10 LoRAs/Checkpoints Single, Stacked & Checkpoint Swaps
# ==============================================================================

@app.function(
    image=image,
    gpu="L40S",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=3600,
)
def probe_loras_and_checkpoints(asset_manifest: dict[str, Any]) -> dict[str, Any]:
    sys.modules.setdefault("torchaudio", None)
    import torch

    MOSSLoRALoader, swap_transformer_checkpoint, restore_base_transformer, _ = _build_runtime_classes()

    sft_dir = asset_manifest["hf"]["moss_image_sft"]["local_dir"]
    t_load = time.monotonic()
    pipe = _load_moss_pipeline(sft_dir)
    pipe.to("cuda")
    torch.cuda.synchronize()
    load_secs = round(time.monotonic() - t_load, 3)

    paths = {
        "turbo_4step_v2_f32": asset_manifest["civitai"]["turbo_4step_v2_f32"]["local_path"],
        "turbo_4step_v2_bf16": asset_manifest["civitai"]["turbo_4step_v2_bf16"]["local_path"],
        "turbo_8step_latest_f32": asset_manifest["civitai"]["turbo_8step_latest_f32"]["local_path"],
        "turbo_8step_dmd2_f32": asset_manifest["civitai"]["turbo_8step_dmd2_f32"]["local_path"],
        "realism_enhancer": asset_manifest["civitai"]["realism_enhancer"]["local_path"],
        "patakha_koli_dress": asset_manifest["civitai"]["patakha_koli_dress"]["local_path"],
        "choli_and_saya": asset_manifest["civitai"]["choli_and_saya"]["local_path"],
        "desi_sensual_vibes": asset_manifest["civitai"]["desi_sensual_vibes"]["local_path"],
        "desi_gajra_attire": asset_manifest["civitai"]["desi_gajra_attire"]["local_path"],
        "nsfw_uncensored": asset_manifest["hf"]["nsfw_lora"]["local_path"],
        "beauty": asset_manifest["hf"]["beauty_lora"]["local_path"],
        "armV5": asset_manifest["hf"]["armV5"]["local_path"],
        "refined_realism_8step_ckpt": asset_manifest["civitai"]["refined_realism_8step_ckpt"]["local_path"],
        "finalcut_fp16_ckpt": asset_manifest["civitai"]["finalcut_fp16_ckpt"]["local_path"],
    }

    # Inspect all 12 LoRA files (including 4 Turbo variants + armV5)
    schema_audit: dict[str, Any] = {}
    for k in (
        "turbo_4step_v2_f32",
        "turbo_4step_v2_bf16",
        "turbo_8step_latest_f32",
        "turbo_8step_dmd2_f32",
        "nsfw_uncensored",
        "beauty",
        "realism_enhancer",
        "patakha_koli_dress",
        "choli_and_saya",
        "desi_sensual_vibes",
        "desi_gajra_attire",
        "armV5",
    ):
        _, meta = MOSSLoRALoader.parse_lora_state_dict(paths[k])
        schema_audit[k] = meta

    runs: list[dict[str, Any]] = []
    images_out: dict[str, bytes] = {}

    def run_case(
        category: str,
        name: str,
        rel_path: str,
        loras: list[tuple[str, float]],
        prompt: str,
        steps: int,
        cfg: float,
        skip: tuple[int, ...],
        *,
        width: int = 1024,
        height: int = 1024,
        seed: int = 4242,
        neg: str = SHRUTI_NEGATIVE_PROMPT,
    ):
        attach_metas = []
        for l_key, scale in loras:
            attach_metas.append(MOSSLoRALoader.attach(pipe.transformer, l_key, paths[l_key], scale=scale))
        torch.cuda.reset_peak_memory_stats()
        img, t_info = _timed_t2i_generate(
            pipe,
            prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=cfg,
            negative_prompt=neg if cfg != 1.0 else "",
            uncond_skip_layers=skip,
            seed=seed,
        )
        stats = _mem_stats()
        png_bytes = _pil_to_png_bytes(img)
        images_out[rel_path] = png_bytes
        MOSSLoRALoader.detach_all(pipe.transformer)
        total_s = round(t_info["encode_secs"] + t_info["denoise_secs"] + t_info["decode_secs"], 3)
        entry = {
            "category": category,
            "name": name,
            "loras": [{"key": k, "scale": s} for k, s in loras],
            "steps": steps,
            "cfg": cfg,
            "width": width,
            "height": height,
            "output_png_path": rel_path,
            "image_size_bytes": len(png_bytes),
            **t_info,
            "total_secs": total_s,
            **stats,
            "attached_modules": [m["attached_modules"] for m in attach_metas],
        }
        runs.append(entry)
        print(f"[{category}] {name}: total={total_s}s, peak_vram={stats['peak_vram_gb']}GB")

    # 1. Single LoRAs
    base_portrait = f"{SHRUTI_IDENTITY_PROMPT}, wearing an elegant crimson silk blouse, indoors in soft warm window light, {SHRUTI_PHOTO_STYLE_PROMPT}"
    run_case("single_lora", "turbo_4step_f32", "loras_single/01_turbo_4step_f32.png", [("turbo_4step_v2_f32", 1.0)], base_portrait, 4, 1.0, ())
    run_case("single_lora", "turbo_4step_bf16", "loras_single/02_turbo_4step_bf16.png", [("turbo_4step_v2_bf16", 1.0)], base_portrait, 4, 1.0, ())
    run_case("single_lora", "turbo_8step_latest_f32", "loras_single/03_turbo_8step_latest_f32.png", [("turbo_8step_latest_f32", 0.7)], base_portrait, 8, 1.0, ())
    run_case("single_lora", "turbo_8step_dmd2_f32", "loras_single/04_turbo_8step_dmd2_f32.png", [("turbo_8step_dmd2_f32", 1.0)], base_portrait, 8, 1.0, ())

    run_case(
        "single_lora",
        "nsfw_lingerie",
        "loras_single/05_nsfw_lingerie.png",
        [("nsfw_uncensored", 0.8)],
        f"moss_xvstyle, {SHRUTI_IDENTITY_PROMPT}, wearing sheer black lace lingerie, sitting on a bed in warm candlelight, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "nsfw_topless",
        "loras_single/06_nsfw_topless.png",
        [("nsfw_uncensored", 0.85)],
        f"moss_xvstyle, {SHRUTI_IDENTITY_PROMPT}, topless, bare chest, exposed breasts, no shirt, no bra, sitting in cozy bedroom warm ambient light, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "beauty",
        "loras_single/07_beauty.png",
        [("beauty", 0.9)],
        f"moss_beauty_style, {SHRUTI_IDENTITY_PROMPT}, wearing a soft lavender top, {SHRUTI_SELFIE_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "realism_enhancer_plain",
        "loras_single/08_realism_plain.png",
        [("realism_enhancer", 1.0)],
        base_portrait,
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "realism_enhancer_surge_trigger",
        "loras_single/09_realism_surge_trigger.png",
        [("realism_enhancer", 1.0)],
        f"my power is surging, {base_portrait}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "patakha_koli_dress",
        "loras_single/10_patakha_koli.png",
        [("patakha_koli_dress", 0.85)],
        f"Patakha_Koli_Dress, a Strapless Low Cut Knot Front Indian Style Bandeau Bikini Top Choli paired with a mini Koli Saree, {SHRUTI_IDENTITY_PROMPT}, warm outdoor festive lighting, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "choli_and_saya",
        "loras_single/11_choli_saya.png",
        [("choli_and_saya", 0.85)],
        f"Choli_&_Saya, wearing a Choli Indian Style Blouse and a Saya Indian Style Petticoat, Sleeveless, {SHRUTI_IDENTITY_PROMPT}, indoors soft daylight, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "desi_sensual_vibes",
        "loras_single/12_desi_sensual_vibes.png",
        [("desi_sensual_vibes", 0.85)],
        f"Desi_Sensual_Vibes, {SHRUTI_IDENTITY_PROMPT}, wearing an elegant sheer red chiffon saree, soft warm bedroom lighting, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )
    run_case(
        "single_lora",
        "desi_gajra_attire",
        "loras_single/13_desi_gajra_attire.png",
        [("desi_gajra_attire", 0.85)],
        f"Desi_Gajra_Attire, Gajra, Flower Garland, Hair Bun, {SHRUTI_IDENTITY_PROMPT}, wearing an embroidered silk saree, warm golden hour glow, {SHRUTI_PHOTO_STYLE_PROMPT}",
        30,
        3.0,
        (22,),
    )

    # 2. Stacked Combos (Turbo + Style/NSFW/Outfit)
    run_case(
        "stacked_lora",
        "turbo8_nsfw_realism_lingerie",
        "loras_stacked/01_turbo8_nsfw_realism_lingerie.png",
        [("turbo_8step_latest_f32", 0.7), ("nsfw_uncensored", 0.7), ("realism_enhancer", 0.6)],
        f"moss_xvstyle, {SHRUTI_IDENTITY_PROMPT}, wearing sheer black lace lingerie, sitting on a cozy bed in dim warm candlelight, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo8_nsfw_realism_topless",
        "loras_stacked/02_turbo8_nsfw_realism_topless.png",
        [("turbo_8step_latest_f32", 0.7), ("nsfw_uncensored", 0.75), ("realism_enhancer", 0.6)],
        f"moss_xvstyle, {SHRUTI_IDENTITY_PROMPT}, topless, bare chest, exposed breasts, no shirt, no bra, cozy bedroom warm lighting, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo4_nsfw_realism_lingerie",
        "loras_stacked/03_turbo4_nsfw_realism_lingerie.png",
        [("turbo_4step_v2_f32", 1.0), ("nsfw_uncensored", 0.7), ("realism_enhancer", 0.6)],
        f"moss_xvstyle, {SHRUTI_IDENTITY_PROMPT}, wearing sheer black lace lingerie, sitting on a cozy bed in dim warm candlelight, {SHRUTI_PHOTO_STYLE_PROMPT}",
        4,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo8_beauty_patakha_koli",
        "loras_stacked/04_turbo8_beauty_patakha_koli.png",
        [("turbo_8step_latest_f32", 0.7), ("beauty", 0.6), ("patakha_koli_dress", 0.8)],
        f"moss_beauty_style, Patakha_Koli_Dress, a Strapless Low Cut Knot Front Indian Style Bandeau Bikini Top Choli paired with a mini Koli Saree, {SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo8_beauty_choli_saya",
        "loras_stacked/05_turbo8_beauty_choli_saya.png",
        [("turbo_8step_latest_f32", 0.7), ("beauty", 0.6), ("choli_and_saya", 0.8)],
        f"moss_beauty_style, Choli_&_Saya, wearing a Choli Indian Style Blouse and a Saya Indian Style Petticoat, Sleeveless, {SHRUTI_IDENTITY_PROMPT}, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo8_nsfw_desi_sensual",
        "loras_stacked/06_turbo8_nsfw_desi_sensual.png",
        [("turbo_8step_latest_f32", 0.7), ("nsfw_uncensored", 0.6), ("desi_sensual_vibes", 0.8)],
        f"moss_xvstyle, Desi_Sensual_Vibes, {SHRUTI_IDENTITY_PROMPT}, wearing a sheer red saree, soft warm bedroom lighting, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "turbo8_beauty_realism_desi_gajra",
        "loras_stacked/07_turbo8_beauty_realism_desi_gajra.png",
        [("turbo_8step_latest_f32", 0.7), ("beauty", 0.6), ("realism_enhancer", 0.6), ("desi_gajra_attire", 0.8)],
        f"moss_beauty_style, Desi_Gajra_Attire, Gajra, Flower Garland, Hair Bun, {SHRUTI_IDENTITY_PROMPT}, wearing an embroidered silk saree, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
    )
    run_case(
        "stacked_lora",
        "portrait_832x1216_turbo8_beauty_realism",
        "loras_stacked/08_portrait_832x1216_turbo8_beauty_realism.png",
        [("turbo_8step_latest_f32", 0.7), ("beauty", 0.6), ("realism_enhancer", 0.7)],
        f"moss_beauty_style, {SHRUTI_IDENTITY_PROMPT}, wearing an elegant red saree with gold border, {SHRUTI_PHOTO_STYLE_PROMPT}",
        8,
        1.0,
        (),
        width=832,
        height=1216,
    )

    # 3. Full Transformer Checkpoint Swaps (3013588 & 3015709)
    ckpt_prompt = f"{SHRUTI_IDENTITY_PROMPT}, wearing an elegant red saree with gold border, indoors near soft daylight, {SHRUTI_PHOTO_STYLE_PROMPT}"

    ckpt1_meta = swap_transformer_checkpoint(pipe, paths["refined_realism_8step_ckpt"], target_dtype=torch.bfloat16)
    for cfg_val, skip_val, tag in ((3.0, (22,), "cfg3"), (1.0, (), "cfg1")):
        torch.cuda.reset_peak_memory_stats()
        img, t_info = _timed_t2i_generate(
            pipe,
            ckpt_prompt,
            num_inference_steps=8,
            guidance_scale=cfg_val,
            negative_prompt=SHRUTI_NEGATIVE_PROMPT if cfg_val != 1.0 else "",
            uncond_skip_layers=skip_val,
            seed=4242,
        )
        png_bytes = _pil_to_png_bytes(img)
        rel_p = f"checkpoints/01_3013588_refined_realism_8step_{tag}.png"
        images_out[rel_p] = png_bytes
        stats = _mem_stats()
        runs.append(
            {
                "category": "checkpoint_swap",
                "name": f"3013588_refined_realism_8step_{tag}",
                "ckpt_meta": ckpt1_meta,
                "steps": 8,
                "cfg": cfg_val,
                "output_png_path": rel_p,
                "image_size_bytes": len(png_bytes),
                **t_info,
                "total_secs": round(t_info["encode_secs"] + t_info["denoise_secs"] + t_info["decode_secs"], 3),
                **stats,
            }
        )

    restore_base_transformer(pipe, sft_dir)
    ckpt2_meta = swap_transformer_checkpoint(pipe, paths["finalcut_fp16_ckpt"], target_dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    img, t_info = _timed_t2i_generate(
        pipe,
        ckpt_prompt,
        num_inference_steps=20,
        guidance_scale=3.0,
        negative_prompt=SHRUTI_NEGATIVE_PROMPT,
        uncond_skip_layers=(22,),
        seed=4242,
    )
    png_bytes = _pil_to_png_bytes(img)
    rel_p = "checkpoints/02_3015709_finalcut_20step_cfg3.png"
    images_out[rel_p] = png_bytes
    stats = _mem_stats()
    runs.append(
        {
            "category": "checkpoint_swap",
            "name": "3015709_finalcut_20step_cfg3",
            "ckpt_meta": ckpt2_meta,
            "steps": 20,
            "cfg": 3.0,
            "output_png_path": rel_p,
            "image_size_bytes": len(png_bytes),
            **t_info,
            "total_secs": round(t_info["encode_secs"] + t_info["denoise_secs"] + t_info["decode_secs"], 3),
            **stats,
        }
    )
    restore_base_transformer(pipe, sft_dir)

    return {
        "load_secs": load_secs,
        "schema_audit": schema_audit,
        "runs": runs,
        "images": images_out,
    }


# ==============================================================================
# Local Contact Sheets & Telemetry Report Assembly
# ==============================================================================

def _build_contact_sheet(tiles: list[tuple[str, Path]], out_path: Path, cols: int = 4, thumb_w: int = 384, thumb_h: int = 384) -> None:
    from PIL import Image, ImageDraw

    valid_tiles = [(lbl, p) for lbl, p in tiles if p.is_file()]
    if not valid_tiles:
        return
    rows = (len(valid_tiles) + cols - 1) // cols
    label_h = 34
    pad = 10
    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = rows * (thumb_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (lbl, img_path) in enumerate(valid_tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (thumb_w + pad)
        y0 = pad + r * (thumb_h + label_h + pad)
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        ox = x0 + (thumb_w - im.width) // 2
        oy = y0 + label_h + (thumb_h - im.height) // 2
        canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0, x0 + thumb_w, y0 + label_h - 4], fill=(40, 42, 50))
        draw.text((x0 + 8, y0 + 8), lbl[:48], fill=(240, 240, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


@app.local_entrypoint()
def main(stage: str = "all"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "asset_manifest.json"

    if stage in ("all", "download") or not manifest_path.is_file():
        print("==> Stage 1: Downloading HF & Civitai assets onto shruti-hf-cache...")
        asset_manifest = download_all_assets.remote()
        manifest_path.write_text(json.dumps(asset_manifest, indent=2), encoding="utf-8")
        print(f"Saved asset manifest -> {manifest_path}")
    else:
        asset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if stage == "download":
        return

    stage2_meta_path = OUT_DIR / "stage2_telemetry.json"
    res1: dict[str, Any] = {}
    if stage in ("all", "vram_ab"):
        print("==> Stage 2: Running VRAM, Co-Residency & 7-Arm A/B Probe on Modal L40S...")
        res1 = probe_vram_and_ab.remote(asset_manifest)
        for rel_path, png_bytes in res1.pop("images", {}).items():
            dest = OUT_DIR / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(png_bytes)
        stage2_meta_path.write_text(json.dumps(res1, indent=2), encoding="utf-8")
    elif stage2_meta_path.is_file():
        res1 = json.loads(stage2_meta_path.read_text(encoding="utf-8"))

    res2: dict[str, Any] = {}
    if stage in ("all", "loras"):
        print("==> Stage 3: Running LoRA Single/Stacked & Checkpoint Swap Probe on Modal L40S...")
        res2 = probe_loras_and_checkpoints.remote(asset_manifest)
        for rel_path, png_bytes in res2.pop("images", {}).items():
            dest = OUT_DIR / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(png_bytes)

    # Contact sheets
    ref_face = ROOT / "static" / "shruti_identity_facecrop.png"
    ref_full = ROOT / "static" / "shruti_identity.png"
    for sc_key, fname in (
        ("scene1_red_saree", "contact_sheet_scene1_red_saree.png"),
        ("scene2_lingerie", "contact_sheet_scene2_lingerie.png"),
    ):
        tiles = [
            ("REF: facecrop", ref_face),
            ("REF: full", ref_full),
            ("A1: armV5+crop 50s", OUT_DIR / "ab_identity" / f"{sc_key}_A1_armV5_facecrop_50s.png"),
            ("A2: armV5+full 50s", OUT_DIR / "ab_identity" / f"{sc_key}_A2_armV5_full_50s.png"),
            ("A3: armV5+T8+Real", OUT_DIR / "ab_identity" / f"{sc_key}_A3_armV5_turbo8_realism.png"),
            ("A4: armV5+Beauty+T8", OUT_DIR / "ab_identity" / f"{sc_key}_A4_armV5_beauty_turbo8.png"),
            ("B1: Prompt+Real 50s", OUT_DIR / "ab_identity" / f"{sc_key}_B1_prompt_realism_50s.png"),
            ("B2: Prompt+T8+Real+Bty", OUT_DIR / "ab_identity" / f"{sc_key}_B2_prompt_turbo8_realism_beauty.png"),
            ("B3: Prompt+T4+Real 4s", OUT_DIR / "ab_identity" / f"{sc_key}_B3_prompt_turbo4_realism.png"),
        ]
        _build_contact_sheet(tiles, OUT_DIR / "ab_identity" / fname, cols=3)

    _build_contact_sheet(
        [
            ("Turbo 4s F32", OUT_DIR / "loras_single" / "01_turbo_4step_f32.png"),
            ("Turbo 4s BF16", OUT_DIR / "loras_single" / "02_turbo_4step_bf16.png"),
            ("Turbo 8s Latest", OUT_DIR / "loras_single" / "03_turbo_8step_latest_f32.png"),
            ("Turbo 8s DMD2", OUT_DIR / "loras_single" / "04_turbo_8step_dmd2_f32.png"),
            ("3013588 Ckpt CFG3", OUT_DIR / "checkpoints" / "01_3013588_refined_realism_8step_cfg3.png"),
            ("3013588 Ckpt CFG1", OUT_DIR / "checkpoints" / "01_3013588_refined_realism_8step_cfg1.png"),
            ("3015709 FinalCut", OUT_DIR / "checkpoints" / "02_3015709_finalcut_20step_cfg3.png"),
            ("Portrait 832x1216", OUT_DIR / "loras_stacked" / "08_portrait_832x1216_turbo8_beauty_realism.png"),
        ],
        OUT_DIR / "contact_sheet_turbo_and_checkpoints.png",
        cols=4,
    )

    _build_contact_sheet(
        [
            ("NSFW Lingerie", OUT_DIR / "loras_single" / "05_nsfw_lingerie.png"),
            ("NSFW Topless", OUT_DIR / "loras_single" / "06_nsfw_topless.png"),
            ("Beauty", OUT_DIR / "loras_single" / "07_beauty.png"),
            ("Realism Plain", OUT_DIR / "loras_single" / "08_realism_plain.png"),
            ("Realism Trigger", OUT_DIR / "loras_single" / "09_realism_surge_trigger.png"),
            ("Patakha Koli", OUT_DIR / "loras_single" / "10_patakha_koli.png"),
            ("Choli & Saya", OUT_DIR / "loras_single" / "11_choli_saya.png"),
            ("Desi Sensual", OUT_DIR / "loras_single" / "12_desi_sensual_vibes.png"),
            ("Desi Gajra", OUT_DIR / "loras_single" / "13_desi_gajra_attire.png"),
            ("Stk T8+NSFW+Real", OUT_DIR / "loras_stacked" / "01_turbo8_nsfw_realism_lingerie.png"),
            ("Stk T8+NSFW Topless", OUT_DIR / "loras_stacked" / "02_turbo8_nsfw_realism_topless.png"),
            ("Stk T4+NSFW+Real", OUT_DIR / "loras_stacked" / "03_turbo4_nsfw_realism_lingerie.png"),
            ("Stk T8+Bty+Koli", OUT_DIR / "loras_stacked" / "04_turbo8_beauty_patakha_koli.png"),
            ("Stk T8+Bty+Choli", OUT_DIR / "loras_stacked" / "05_turbo8_beauty_choli_saya.png"),
            ("Stk T8+NSFW+DesiS", OUT_DIR / "loras_stacked" / "06_turbo8_nsfw_desi_sensual.png"),
            ("Stk T8+Bty+Real+Gajra", OUT_DIR / "loras_stacked" / "07_turbo8_beauty_realism_desi_gajra.png"),
        ],
        OUT_DIR / "contact_sheet_style_and_outfit_loras.png",
        cols=4,
    )

    telemetry = {
        "env": res1.get("env", {}),
        "coresidency": res1.get("coresidency", {}),
        "runs": res1.get("runs", []) + res2.get("runs", []),
    }
    (OUT_DIR / "telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

    compatibility_matrix = {
        "assets": asset_manifest,
        "lora_schema_audit": res2.get("schema_audit", {}),
        "checkpoint_swaps": [r for r in res2.get("runs", []) if r.get("category") == "checkpoint_swap"],
        "ab_identity_runs": [r for r in res1.get("runs", []) if r.get("category") == "ab_identity"],
        "single_lora_runs": [r for r in res2.get("runs", []) if r.get("category") == "single_lora"],
        "stacked_lora_runs": [r for r in res2.get("runs", []) if r.get("category") == "stacked_lora"],
    }
    (OUT_DIR / "compatibility_matrix.json").write_text(
        json.dumps(compatibility_matrix, indent=2), encoding="utf-8"
    )
    print(f"Probe complete! Telemetry -> {OUT_DIR / 'telemetry.json'}")
