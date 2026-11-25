"""Modal A10G GPU smoke test for kkkkk26/lustify_v9 via image_backend.load_image_runtime."""

import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_DIR = Path(
    r"C:\Users\shaik\.gemini\antigravity\brain\2688846b-ef8b-49ea-9168-56aa460363b5\scratch"
)

app = modal.App("shruti-lustify-test")
hf_cache = modal.Volume.from_name("shruti-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch",
        "diffusers>=0.28.0",
        "transformers>=4.40.0",
        "accelerate>=0.30.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.24.0",
        "pillow",
    )
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .add_local_file(ROOT / "image_backend.py", "/root/image_backend.py")
)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=600,
)
def run_lustify_generation_test():
    import sys

    sys.path.insert(0, "/root")
    import torch

    from image_backend import load_image_runtime

    t0 = time.monotonic()
    runtime = load_image_runtime(device="cuda", provider_name="lustify")
    hf_cache.commit()
    load_secs = round(time.monotonic() - t0, 2)

    test_cases = [
        {
            "name": "lustify_boudoir_selfie",
            "scene": "wearing sheer black lace lingerie on bed in dim warm candlelight",
            "is_selfie": True,
            "seed": 4201,
        },
        {
            "name": "lustify_red_saree",
            "scene": "wearing a red saree in a lush green garden at golden hour",
            "is_selfie": False,
            "seed": 4202,
        },
    ]

    results = []
    for case in test_cases:
        torch.cuda.reset_peak_memory_stats()
        t_gen0 = time.monotonic()
        res = runtime.generate(
            scene=case["scene"],
            user_name="Umran",
            request_id=f"modal-{case['name']}",
            session_id="modal-test",
            is_selfie=case["is_selfie"],
            seed=case["seed"],
        )
        gen_secs = round(time.monotonic() - t_gen0, 2)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        img_path, status = runtime.get_authorized_image(res["image_id"], res["token"])
        if status != "ok" or img_path is None:
            raise RuntimeError(f"Image missing for {case['name']}: status={status}")

        results.append(
            {
                "name": case["name"],
                "load_secs": load_secs,
                "gen_secs": gen_secs,
                "peak_vram_gb": peak_vram_gb,
                "provider": res.get("provider"),
                "model": res.get("model"),
                "width": res.get("width"),
                "height": res.get("height"),
                "prompt": res.get("prompt"),
                "negative_prompt": res.get("negative_prompt"),
                "image_bytes": img_path.read_bytes(),
            }
        )

    return results


@app.local_entrypoint()
def main():
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    results = run_lustify_generation_test.remote()
    for item in results:
        img_bytes = item.pop("image_bytes")
        out_file = SCRATCH_DIR / f"{item['name']}.webp"
        out_file.write_bytes(img_bytes)
        print(f"SAVED: {out_file} ({len(img_bytes)} bytes) -> {item}")
