"""End-to-End Modal L40S GPU Verification for Shruti-Soft-Chat (MOSS-Image-SFT Migration).

Exercises the real production modules (image_backend, image_service, chat_core,
inference, visitors, server) inside a Modal L40S container reusing shruti-hf-cache,
verifying:
- Co-resident Umranz/Shruti-Soft-2.6b (LLM) + OpenMOSS-Team/MOSS-Image-SFT (DiT/VLM/VAE)
- FastAPI / Gradio server smoke routes (/health, /api/image/config, /api/image/intent)
- All 12 E2E generation cases (armV5 identity selfie, uncensored NSFW, Beauty SFW,
  all 4 Sarcastic TOFU LoRAs, Turbo-4 preset, 3013588 & 3015709 checkpoint swaps,
  and full chat-intent -> ImageService -> restore_base_transformer round-trip)
- Saves verified PNGs, 2 labeled contact sheets, and sanitized telemetry.json
  under outputs/moss_modal_review/.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "moss_modal_review"

app = modal.App("shruti-moss-m3-e2e")
hf_cache = modal.Volume.from_name("shruti-hf-cache", create_if_missing=True)

# Ephemeral secret read only from caller environment at runtime; never persisted/logged.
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
        "peft>=0.18.1,<0.22.0",
        "safetensors>=0.6.0",
        "huggingface-hub>=1.16.0,<3.0",
        "tokenizers>=0.21.0",
        "einops>=0.8.0",
        "httpx>=0.27.0,<1.0",
        "pillow>=10.0.0,<13.0",
        "fastapi>=0.115.2,<1.0",
        "pydantic>=2.0.0,<=3.0",
        "starlette>=1.0.1,<2.0",
        "uvicorn>=0.20.0",
        "anyio>=4.0.0,<5.0",
        "onnxruntime>=1.17.0",
        "gradio==6.31.0",
        "numpy>=1.26.0,<3.0.0",
        "hf-transfer",
        "psutil",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONPATH": "/app",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "IMAGE_PROVIDER": "moss",
            "MOSS_REQUIRE_CIVITAI": "true",
        }
    )
    .add_local_file(ROOT / "image_backend.py", "/app/image_backend.py")
    .add_local_file(ROOT / "image_service.py", "/app/image_service.py")
    .add_local_file(ROOT / "chat_core.py", "/app/chat_core.py")
    .add_local_file(ROOT / "inference.py", "/app/inference.py")
    .add_local_file(ROOT / "visitors.py", "/app/visitors.py")
    .add_local_file(ROOT / "server.py", "/app/server.py")
    .add_local_file(
        ROOT / "static" / "shruti_identity_facecrop.png",
        "/app/static/shruti_identity_facecrop.png",
    )
    .add_local_file(
        ROOT / "static" / "shruti_identity.png",
        "/app/static/shruti_identity.png",
    )
    .add_local_file(
        ROOT / "static" / "Shruti.jpeg",
        "/app/static/Shruti.jpeg",
    )
    .add_local_file(
        ROOT / "static" / "index.html",
        "/app/static/index.html",
    )
)


@app.function(
    image=image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[civitai_secret],
    gpu="L40S",
    timeout=3600,
)
def run_e2e_suite() -> dict[str, Any]:
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    import accelerate
    import diffusers
    import gradio
    import onnxruntime
    import peft
    import psutil
    import safetensors
    import torch
    import transformers
    from fastapi.testclient import TestClient
    from PIL import Image

    import chat_core
    import image_backend
    import image_service
    import inference
    import server

    assert torch.cuda.is_available(), "CUDA must be available on Modal L40S"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    proc = psutil.Process(os.getpid())

    def _mem_stats() -> dict[str, float]:
        torch.cuda.synchronize()
        return {
            "allocated_vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "reserved_vram_gb": round(torch.cuda.memory_reserved() / (1024**3), 3),
            "host_rss_gb": round(proc.memory_info().rss / (1024**3), 3),
        }

    # Sanity checks on mounted production layout
    assert hasattr(server, "create_app"), "server.create_app must exist"
    ref_path = image_backend.get_reference_image_path()
    assert ref_path is not None and ref_path.is_file(), f"Missing reference image: {ref_path}"

    env_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "peft": peft.__version__,
        "safetensors": safetensors.__version__,
        "gradio": gradio.__version__,
        "onnxruntime": onnxruntime.__version__,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": gpu_total_vram_gb,
        "reference_image_path": str(ref_path),
    }

    # 1. Initialize CPU ONNX intent classifier
    t_clf0 = time.monotonic()
    clf_ok = chat_core.get_intent_classifier().initialize()
    clf_secs = round(time.monotonic() - t_clf0, 3)

    # 2. Load Umranz/Shruti-Soft-2.6b (co-resident LLM) and run a non-image chat turn
    torch.cuda.reset_peak_memory_stats()
    t_llm0 = time.monotonic()
    llm_rt = inference.load_runtime()
    llm_load_secs = round(time.monotonic() - t_llm0, 3)
    llm_stats_after_load = _mem_stats()

    chat_msg = "Hey Shruti, how was your day?"
    chat_intent = chat_core.classify_image_intent(chat_msg)
    assert chat_intent.intent == "none", f"Expected non-image intent, got {chat_intent}"

    t_chat0 = time.monotonic()
    reply_text = ""
    for chunk in llm_rt.stream(chat_msg, "Alex", []):
        reply_text = chunk
    chat_gen_secs = round(time.monotonic() - t_chat0, 3)
    assert reply_text.strip(), "LLM chat reply must not be empty"
    llm_stats_after_chat = _mem_stats()

    # 3. Load MOSS-Image-SFT via production loader & resolve opt-in checkpoints
    torch.cuda.reset_peak_memory_stats()
    t_moss0 = time.monotonic()
    img_rt = image_backend.load_image_runtime(device="cuda", provider_name="moss")
    moss_load_secs = round(time.monotonic() - t_moss0, 3)
    assert not img_rt.is_mock, "ImageRuntime must not fall back to mock on L40S"
    assert isinstance(img_rt.active_provider, image_backend.MOSSImageProvider), (
        f"Expected MOSSImageProvider, got {type(img_rt.active_provider)}"
    )

    opt_in_assets = image_backend.resolve_moss_assets(asset_keys=["3013588", "3015709"])
    img_rt.active_provider.asset_paths.update(opt_in_assets)
    for req_ckpt in ("refined_realism_8step_ckpt", "finalcut_fp16_ckpt"):
        assert req_ckpt in img_rt.active_provider.asset_paths, f"Missing opt-in checkpoint: {req_ckpt}"
        assert Path(img_rt.active_provider.asset_paths[req_ckpt]).is_file(), (
            f"Checkpoint file missing on disk: {img_rt.active_provider.asset_paths[req_ckpt]}"
        )

    moss_stats_after_load = _mem_stats()
    svc = image_service.ImageService(config=image_service.ImageConfig.from_env(), runtime=img_rt)
    assert svc.status.get("reference_image_available") is True

    # 4. FastAPI / Gradio Server Smoke Test
    fastapi_app = server.create_app(engine=llm_rt, image_service=svc)
    with TestClient(fastapi_app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200, f"/health failed: {r_health.text}"
        health_json = r_health.json()
        assert health_json.get("model_loaded") is True
        assert health_json.get("image_model_loaded") is True

        r_cfg = client.get("/api/image/config")
        assert r_cfg.status_code == 200, f"/api/image/config failed: {r_cfg.text}"
        cfg_json = r_cfg.json()
        assert cfg_json.get("provider") == "moss"
        assert cfg_json.get("reference_image_available") is True

        r_intent = client.post(
            "/api/image/intent",
            json={"message": "Send me a selfie of you wearing a cute pink kurti in a sunny garden"},
        )
        assert r_intent.status_code == 200, f"/api/image/intent failed: {r_intent.text}"
        intent_json = r_intent.json()
        assert intent_json.get("is_explicit") is True

    server_smoke = {
        "health_status": r_health.status_code,
        "health": health_json,
        "config_status": r_cfg.status_code,
        "config_provider": cfg_json.get("provider"),
        "config_model_id": cfg_json.get("model_id"),
        "config_reference_image_available": cfg_json.get("reference_image_available"),
        "intent_status": r_intent.status_code,
        "intent": intent_json,
    }

    # 5. Execute all 12 E2E generation cases through ImageService -> ImageRuntime -> MOSSImageProvider
    chat_to_img_msg = "Send me a selfie of you wearing a cute pink kurti in a sunny garden"
    e2e_intent = chat_core.classify_image_intent(chat_to_img_msg)
    assert e2e_intent.is_explicit, f"Expected explicit image intent for '{chat_to_img_msg}', got {e2e_intent}"

    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (
            "01_selfie_armV5_red_saree",
            {
                "scene": "wearing an elegant red saree with gold border, indoors near soft daylight",
                "is_selfie": True,
                "identity_mode": "armV5",
                "seed": 5101,
            },
            {"identity_mode": "armV5", "required_loras": ["armV5", "turbo_8step_latest_f32", "realism_enhancer"], "checkpoint": None},
        ),
        (
            "02_nsfw_lingerie",
            {
                "scene": "wearing sheer black lace lingerie, sitting on a cozy bed in dim warm candlelight",
                "is_selfie": False,
                "seed": 5102,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "nsfw_uncensored"], "checkpoint": None},
        ),
        (
            "03_nsfw_topless",
            {
                "scene": "topless in cozy bedroom warm ambient light",
                "is_selfie": False,
                "seed": 5103,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "nsfw_uncensored"], "checkpoint": None},
        ),
        (
            "04_beauty_sfw_freepose",
            {
                "scene": "wearing a soft lavender cardigan in a cozy bedroom with warm fairy lights",
                "is_selfie": False,
                "seed": 5104,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "beauty"], "checkpoint": None},
        ),
        (
            "05_tofu_patakha_koli",
            {
                "scene": "wearing a Patakha Koli dress at a festive outdoor celebration, warm golden hour sunlight",
                "is_selfie": False,
                "seed": 5105,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "beauty", "patakha_koli_dress"], "checkpoint": None},
        ),
        (
            "06_tofu_choli_saya",
            {
                "scene": "wearing a sleeveless Choli and Saya indoors in natural soft daylight",
                "is_selfie": False,
                "seed": 5106,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "beauty", "choli_and_saya"], "checkpoint": None},
        ),
        (
            "07_tofu_desi_sensual",
            {
                "scene": "wearing a sheer red chiffon saree in a cozy bedroom under candle glow",
                "is_selfie": False,
                "seed": 5107,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "nsfw_uncensored", "desi_sensual_vibes"], "checkpoint": None},
        ),
        (
            "08_tofu_desi_gajra",
            {
                "scene": "wearing an embroidered silk saree with a jasmine gajra flower garland in her hair bun at sunset",
                "is_selfie": False,
                "seed": 5108,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "beauty", "desi_gajra_attire"], "checkpoint": None},
        ),
        (
            "09_turbo4_black_gown",
            {
                "scene": "wearing an elegant black satin evening gown indoors under warm moody lighting",
                "is_selfie": False,
                "lora_preset": "turbo4",
                "seed": 5109,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_4step_v2_f32", "realism_enhancer", "beauty"], "checkpoint": None, "steps": 4},
        ),
        (
            "10_ckpt_3013588_refined_realism",
            {
                "scene": "wearing an elegant red saree with gold border indoors near soft daylight",
                "is_selfie": False,
                "checkpoint": "3013588",
                "loras": [],
                "seed": 5110,
            },
            {"identity_mode": "prompt_only", "required_loras": [], "exact_loras": [], "checkpoint": "refined_realism_8step_ckpt", "steps": 8, "cfg": 3.0},
        ),
        (
            "11_ckpt_3015709_finalcut",
            {
                "scene": "wearing an elegant red saree with gold border indoors near soft daylight",
                "is_selfie": False,
                "checkpoint": "3015709",
                "loras": [],
                "seed": 5111,
            },
            {"identity_mode": "prompt_only", "required_loras": [], "exact_loras": [], "checkpoint": "finalcut_fp16_ckpt", "steps": 20, "cfg": 3.0},
        ),
        (
            "12_e2e_chat_to_image",
            {
                "scene": e2e_intent.scene,
                "is_selfie": e2e_intent.is_selfie,
                "seed": 5112,
            },
            {"identity_mode": "prompt_only", "required_loras": ["turbo_8step_latest_f32", "realism_enhancer", "beauty"], "checkpoint": None},
        ),
    ]

    case_results: list[dict[str, Any]] = []
    images_png: dict[str, bytes] = {}

    for idx, (case_id, gen_kwargs, expect) in enumerate(cases, start=1):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        res = svc.generate(
            user_name="Alex",
            request_id=f"m3_{case_id}",
            session_id="m3_e2e_session",
            **gen_kwargs,
        )
        gen_secs = round(time.monotonic() - t0, 3)
        stats = _mem_stats()

        assert res.get("status") == "COMPLETED", f"{case_id} status={res.get('status')}"
        assert res.get("provider") == "moss", f"{case_id} provider={res.get('provider')}"
        actual_lora_keys = [x["key"] for x in (res.get("active_loras") or [])]
        assert res.get("identity_mode") == expect["identity_mode"], (
            f"{case_id} identity_mode={res.get('identity_mode')} != {expect['identity_mode']}"
        )
        assert res.get("checkpoint") == expect["checkpoint"], (
            f"{case_id} checkpoint={res.get('checkpoint')} != {expect['checkpoint']}"
        )
        for req_lora in expect["required_loras"]:
            assert req_lora in actual_lora_keys, (
                f"{case_id} missing expected LoRA {req_lora!r} in {actual_lora_keys}"
            )
        if "exact_loras" in expect:
            assert actual_lora_keys == expect["exact_loras"], (
                f"{case_id} exact_loras={actual_lora_keys} != {expect['exact_loras']}"
            )
        if "steps" in expect:
            assert res.get("num_inference_steps") == expect["steps"], (
                f"{case_id} steps={res.get('num_inference_steps')} != {expect['steps']}"
            )
        if "cfg" in expect:
            assert res.get("guidance_scale") == expect["cfg"], (
                f"{case_id} cfg={res.get('guidance_scale')} != {expect['cfg']}"
            )

        image_id = res["image_id"]
        token = res["token"]
        webp_path, auth_status = svc.get_authorized_image(image_id, token)
        assert auth_status == "ok" and webp_path is not None and webp_path.is_file(), (
            f"{case_id} get_authorized_image failed: status={auth_status}, path={webp_path}"
        )
        assert image_backend.verify_image_output(webp_path, min_size=1024), (
            f"{case_id} verify_image_output failed for {webp_path}"
        )

        webp_size_bytes = webp_path.stat().st_size
        with Image.open(webp_path) as im:
            rgb_im = im.convert("RGB")
            buf = io.BytesIO()
            rgb_im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        png_size_bytes = len(png_bytes)
        png_sha256 = hashlib.sha256(png_bytes).hexdigest()

        rel_png = f"images/{case_id}.png"
        images_png[rel_png] = png_bytes

        rec: dict[str, Any] = {
            "index": idx,
            "case_id": case_id,
            "gen_secs": gen_secs,
            **stats,
            "identity_mode": res.get("identity_mode"),
            "placement_mode": res.get("placement_mode"),
            "active_loras": res.get("active_loras"),
            "checkpoint": res.get("checkpoint"),
            "triggers": res.get("triggers"),
            "steps": res.get("num_inference_steps"),
            "cfg": res.get("guidance_scale"),
            "uncond_skip_layers": res.get("uncond_skip_layers"),
            "width": res.get("width"),
            "height": res.get("height"),
            "is_selfie": res.get("is_selfie"),
            "negative_prompt": res.get("negative_prompt", ""),
            "prompt": res.get("prompt", ""),
            "webp_size_bytes": webp_size_bytes,
            "png_size_bytes": png_size_bytes,
            "png_sha256": png_sha256,
            "output_png": rel_png,
        }
        for sub_k in ("encode_secs", "denoise_secs", "decode_secs"):
            if sub_k in res:
                rec[sub_k] = res[sub_k]
        if case_id == "12_e2e_chat_to_image":
            rec["source_message"] = chat_to_img_msg
            rec["intent_result"] = {
                "intent": e2e_intent.intent,
                "is_explicit": e2e_intent.is_explicit,
                "is_selfie": e2e_intent.is_selfie,
                "scene": e2e_intent.scene,
            }
        case_results.append(rec)
        print(
            f"[{idx:02d}/12] {case_id}: {gen_secs}s | peak={stats['peak_vram_gb']}GB | "
            f"mode={rec['identity_mode']} | ckpt={rec['checkpoint']} | "
            f"loras={[x['key'] for x in (rec['active_loras'] or [])]}"
        )

    # Commit volume once in case ONNX classifier was newly cached
    hf_cache.commit()

    overall_peak_vram_gb = max((c["peak_vram_gb"] for c in case_results), default=0.0)
    overall_max_rss_gb = max((c["host_rss_gb"] for c in case_results), default=0.0)

    return {
        "env": env_info,
        "coresidency": {
            "onnx_classifier_initialized": clf_ok,
            "onnx_classifier_init_secs": clf_secs,
            "llm_model_id": chat_core.MODEL_ID,
            "llm_revision": chat_core.MODEL_REVISION,
            "llm_load_secs": llm_load_secs,
            "llm_after_load": llm_stats_after_load,
            "chat_turn_secs": chat_gen_secs,
            "chat_reply_preview": reply_text[:120],
            "llm_after_chat": llm_stats_after_chat,
            "moss_load_secs": moss_load_secs,
            "moss_placement_mode": img_rt.active_provider._placement_mode,
            "moss_resolved_assets": sorted(img_rt.active_provider.asset_paths.keys()),
            "moss_after_load": moss_stats_after_load,
        },
        "server_smoke": server_smoke,
        "summary": {
            "total_cases": len(case_results),
            "overall_peak_vram_gb": overall_peak_vram_gb,
            "overall_max_host_rss_gb": overall_max_rss_gb,
            "fits_zerogpu_large_48gb": overall_peak_vram_gb < 48.0,
            "fits_l40s_44_44gb": overall_peak_vram_gb < 44.44,
            "fits_zerogpu_host_104gb": overall_max_rss_gb < 104.0,
        },
        "cases": case_results,
        "images": images_png,
    }


def _build_contact_sheet(
    tiles: list[tuple[str, Path]],
    out_path: Path,
    cols: int = 3,
    thumb_w: int = 420,
    thumb_h: int = 480,
) -> None:
    from PIL import Image, ImageDraw

    valid_tiles = [(lbl, p) for lbl, p in tiles if p.is_file()]
    if not valid_tiles:
        return
    rows = (len(valid_tiles) + cols - 1) // cols
    label_h = 36
    pad = 12
    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = rows * (thumb_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (lbl, img_path) in enumerate(valid_tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (thumb_w + pad)
        y0 = pad + r * (thumb_h + label_h + pad)
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("RGB")
            im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        ox = x0 + (thumb_w - im.width) // 2
        oy = y0 + label_h + (thumb_h - im.height) // 2
        canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0, x0 + thumb_w, y0 + label_h - 4], fill=(40, 42, 50))
        draw.text((x0 + 8, y0 + 10), lbl[:52], fill=(240, 240, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


@app.local_entrypoint()
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images_dir = OUT_DIR / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("==> Running Milestone 3 E2E GPU suite on Modal L40S...")
    result = run_e2e_suite.remote()
    images_payload = result.pop("images", {})

    for rel_path, png_bytes in images_payload.items():
        dest = OUT_DIR / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(png_bytes)

    ref_face = ROOT / "static" / "shruti_identity_facecrop.png"
    _build_contact_sheet(
        [
            ("REF: facecrop", ref_face),
            ("01: Selfie armV5 Saree", images_dir / "01_selfie_armV5_red_saree.png"),
            ("02: NSFW Lingerie", images_dir / "02_nsfw_lingerie.png"),
            ("03: NSFW Topless", images_dir / "03_nsfw_topless.png"),
            ("04: Beauty SFW FreePose", images_dir / "04_beauty_sfw_freepose.png"),
            ("09: Turbo4 Black Gown", images_dir / "09_turbo4_black_gown.png"),
            ("10: Ckpt 3013588 Refined", images_dir / "10_ckpt_3013588_refined_realism.png"),
            ("11: Ckpt 3015709 FinalCut", images_dir / "11_ckpt_3015709_finalcut.png"),
            ("12: E2E Chat->Selfie Kurti", images_dir / "12_e2e_chat_to_image.png"),
        ],
        OUT_DIR / "contact_sheet_identity_and_modes.png",
        cols=3,
    )

    _build_contact_sheet(
        [
            ("05: TOFU Patakha Koli", images_dir / "05_tofu_patakha_koli.png"),
            ("06: TOFU Choli & Saya", images_dir / "06_tofu_choli_saya.png"),
            ("07: TOFU Desi Sensual", images_dir / "07_tofu_desi_sensual.png"),
            ("08: TOFU Desi Gajra", images_dir / "08_tofu_desi_gajra.png"),
        ],
        OUT_DIR / "contact_sheet_tofu_outfit_loras.png",
        cols=2,
    )

    telemetry_path = OUT_DIR / "telemetry.json"
    telemetry_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {len(images_payload)} PNGs, 2 contact sheets, and telemetry -> {telemetry_path}")
