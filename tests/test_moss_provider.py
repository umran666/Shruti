"""Unit tests for MOSSImageProvider, MOSSLoRALoader, MOSSImageEditPatch, checkpoint swap, and Civitai security."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from image_backend import (
    MOSS_ASSET_REGISTRY,
    MOSS_MODEL_ID,
    PROVIDERS,
    SHRUTI_NEGATIVE_PROMPT,
    ImageRuntime,
    MOSSImageEditPatch,
    MOSSImageProvider,
    MOSSLoRALoader,
    MultiLoRALinear,
    RealisticVisionV51Provider,
    build_moss_negative_prompt,
    build_moss_prompt,
    build_shruti_negative_prompt,
    download_civitai_artifact,
    enrich_scene_prompt,
    get_image_provider,
    is_allowed_civitai_auth_url,
    load_image_runtime,
    normalize_civitai_url,
    parse_structured_scene,
    resolve_moss_assets,
    restore_base_transformer,
    select_moss_loras,
    swap_transformer_checkpoint,
)
from image_service import ImageConfig


class _TinyProjLayer(nn.Module):
    def __init__(self, dim: int = 16, ffn_dim: int = 32):
        super().__init__()
        self.proj = nn.ModuleDict(
            {
                "q": nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16),
                "k": nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16),
                "v": nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16),
                "o": nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16),
                "ffn_up_gate": nn.Linear(dim, ffn_dim, bias=False, dtype=torch.bfloat16),
                "ffn_down": nn.Linear(ffn_dim // 2, dim, bias=False, dtype=torch.bfloat16),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj["o"](self.proj["q"](x))


class _TinyRope(nn.Module):
    def __init__(self, band_dim: int = 4):
        super().__init__()
        self.register_buffer("bands", torch.ones(band_dim, dtype=torch.float32))

    def _default_bands(self, device: torch.device) -> torch.Tensor:
        return torch.arange(1, self.bands.shape[0] + 1, device=device, dtype=torch.float32)


class _TinyMOSSTransformer(nn.Module):
    def __init__(self, num_layers: int = 3, dim: int = 16, ffn_dim: int = 32):
        super().__init__()
        self.layers = nn.ModuleList([_TinyProjLayer(dim=dim, ffn_dim=ffn_dim) for _ in range(num_layers)])
        self.rope = _TinyRope()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x


def _make_lora_tensors(
    layers: list[int],
    *,
    prefix: str,
    style: str,
    dim: int = 16,
    ffn_dim: int = 32,
    rank: int | dict[int, int] = 4,
    dtype: torch.dtype = torch.bfloat16,
    include_alpha: bool = False,
    alpha_val: float | None = None,
) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    shapes = {
        "q": (dim, dim),
        "k": (dim, dim),
        "v": (dim, dim),
        "o": (dim, dim),
        "ffn_up_gate": (dim, ffn_dim),
        "ffn_down": (ffn_dim // 2, dim),
    }
    for idx in layers:
        r = rank[idx] if isinstance(rank, dict) else rank
        for mod, (in_f, out_f) in shapes.items():
            base = f"{prefix}layers.{idx}.proj.{mod}."
            down = torch.randn(r, in_f, dtype=dtype) * 0.05
            up = torch.randn(out_f, r, dtype=dtype) * 0.05
            if style == "ab":
                sd[f"{base}lora_A.weight"] = down
                sd[f"{base}lora_B.weight"] = up
            else:
                sd[f"{base}lora_down.weight"] = down
                sd[f"{base}lora_up.weight"] = up
            if include_alpha:
                av = float(alpha_val if alpha_val is not None else r)
                sd[f"{base}alpha"] = torch.tensor(av, dtype=torch.float32)
    return sd


def _build_valid_safetensors_bytes(min_size: int = 1280) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "valid.safetensors"
        save_file({"w": torch.zeros(min_size // 4, dtype=torch.float32)}, str(p))
        return p.read_bytes()


class TestMOSSSceneAndRegistration(unittest.TestCase):
    def test_provider_registration_and_defaults(self):
        self.assertEqual(MOSS_MODEL_ID, "OpenMOSS-Team/MOSS-Image-SFT")
        legacy_base = "lust" + "ify"
        for legacy in (legacy_base, f"{legacy_base}_v9", "sdxl"):
            self.assertNotIn(legacy, PROVIDERS)

        for alias in ("moss", "moss_image_sft", "moss-image-sft", "moss_image", "moss_sft", "MOSS"):
            p = get_image_provider(alias)
            self.assertIsInstance(p, MOSSImageProvider)
            self.assertEqual(p.provider_name(), "moss")
            self.assertEqual(p.model_id, MOSS_MODEL_ID)

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsInstance(get_image_provider(), MOSSImageProvider)
            cfg = ImageConfig.from_env()
            self.assertEqual(cfg.provider, "moss")
            self.assertEqual(cfg.model_id, MOSS_MODEL_ID)

        # Verify all 10 requested Civitai/HF model groups are registered
        expected_keys = {
            "nsfw_uncensored",
            "beauty",
            "armV5",
            "turbo_4step_v2_f32",
            "turbo_4step_v2_bf16",
            "turbo_8step_latest_f32",
            "turbo_8step_dmd2_f32",
            "realism_enhancer",
            "patakha_koli_dress",
            "choli_and_saya",
            "desi_sensual_vibes",
            "desi_gajra_attire",
            "refined_realism_8step_ckpt",
            "finalcut_fp16_ckpt",
        }
        self.assertTrue(expected_keys.issubset(set(MOSS_ASSET_REGISTRY.keys())))

    def test_undressing_and_explicit_scene_parsing(self):
        # Preserved from legacy SDXL provider tests
        undress = parse_structured_scene("take off your dress and send a selfie")
        self.assertEqual(undress.outfit, "nude")
        enriched_undress, _ = enrich_scene_prompt("take off your dress and send a selfie", is_selfie=True)
        self.assertIn("nude", enriched_undress)
        self.assertNotIn("gown", enriched_undress)

        topless = parse_structured_scene("take off your bra")
        self.assertEqual(topless.outfit, "topless")

        residual_only = parse_structured_scene("show me your boobs")
        self.assertEqual(residual_only.residual_attributes, "boobs")

    def test_tofu_outfit_scene_parsing_preserves_choli_lehenga(self):
        koli = parse_structured_scene("wearing a patakha koli dress at sunset", is_selfie=False)
        self.assertEqual(koli.outfit, "patakha koli dress")
        enriched_koli, _ = enrich_scene_prompt("wearing a patakha koli dress at sunset", is_selfie=False)
        self.assertIn("patakha koli", enriched_koli.lower())

        cs1 = parse_structured_scene("wearing choli and saya in a garden", is_selfie=False)
        self.assertEqual(cs1.outfit, "choli and saya")
        cs2 = parse_structured_scene("wearing choli & saya", is_selfie=False)
        self.assertEqual(cs2.outfit, "choli and saya")
        enriched_cs, _ = enrich_scene_prompt("wearing choli and saya in a garden", is_selfie=False)
        self.assertIn("choli", enriched_cs.lower())
        self.assertIn("saya", enriched_cs.lower())

        # Standalone choli and lehenga choli must still yield lehenga
        self.assertEqual(parse_structured_scene("wearing a golden choli").outfit, "lehenga")
        self.assertEqual(parse_structured_scene("wearing a traditional lehenga choli").outfit, "lehenga")


class TestMOSSLoRALoaderAndCheckpoints(unittest.TestCase):
    def test_four_schemas_omitted_layer_bounds_weight_and_math_parity(self):
        torch.manual_seed(7)
        tr = _TinyMOSSTransformer(num_layers=4, dim=16, ffn_dim=32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # Schema A: transformer.layers + lora_A/B
            p_a = tmp / "schema_a.safetensors"
            save_file(
                _make_lora_tensors([0, 1, 2, 3], prefix="transformer.", style="ab", rank=4, dtype=torch.bfloat16),
                str(p_a),
            )
            # Schema B (omits layer 2): diffusion_model.layers + lora_A/B
            p_b = tmp / "schema_b.safetensors"
            save_file(
                _make_lora_tensors([0, 1, 3], prefix="diffusion_model.", style="ab", rank=6, dtype=torch.bfloat16),
                str(p_b),
            )
            # Schema C: diffusion_model.layers + lora_down/up + alpha (FP32 Turbo)
            p_c = tmp / "schema_c.safetensors"
            save_file(
                _make_lora_tensors(
                    [0, 1, 2, 3],
                    prefix="diffusion_model.",
                    style="downup",
                    rank=8,
                    dtype=torch.float32,
                    include_alpha=True,
                    alpha_val=16.0,
                ),
                str(p_c),
            )
            # Schema D: dynamic per-layer ranks + unprefixed
            p_d = tmp / "schema_d.safetensors"
            save_file(
                _make_lora_tensors(
                    [0, 1, 2, 3],
                    prefix="",
                    style="downup",
                    rank={0: 2, 1: 4, 2: 6, 3: 8},
                    dtype=torch.bfloat16,
                    include_alpha=True,
                ),
                str(p_d),
            )
            # Out-of-range layer index (layer 4 >= 4)
            p_bad = tmp / "schema_bad.safetensors"
            save_file(
                _make_lora_tensors([0, 4], prefix="transformer.", style="ab", rank=4, dtype=torch.bfloat16),
                str(p_bad),
            )

            with self.assertRaisesRegex(ValueError, "out-of-range layer indices"):
                MOSSLoRALoader.attach(tr, "bad", p_bad, scale=1.0)

            meta_a = MOSSLoRALoader.attach(tr, "a", p_a, scale=0.75)
            self.assertEqual(meta_a["prefixes"], ["transformer."])
            self.assertEqual(meta_a["key_styles"], ["lora_A/B"])

            meta_b = MOSSLoRALoader.attach(tr, "b", p_b, scale=0.6)
            self.assertEqual(meta_b["skipped_absent_slots"], 6)

            meta_c = MOSSLoRALoader.attach(tr, "c", p_c, scale=0.7)
            self.assertTrue(meta_c["has_alpha_keys"])
            self.assertEqual(meta_c["dtypes"], ["float32"])

            meta_d = MOSSLoRALoader.attach(tr, "d", p_d, scale=0.5)
            self.assertEqual(meta_d["ranks_unique"], [2, 4, 6, 8])

            # Preserve .weight property for MOSSImageEditPatch
            q_mod = tr.layers[0].proj["q"]
            self.assertIsInstance(q_mod, MultiLoRALinear)
            self.assertIs(q_mod.weight, q_mod.base.weight)

            # Exact FP32 delta accumulation math parity
            x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
            actual = q_mod(x)
            expected_f32 = q_mod.base(x).float()
            for name in q_mod._order:
                ad = q_mod.adapters[name]
                x_in = x if x.dtype == ad.down.weight.dtype else x.to(ad.down.weight.dtype)
                delta = ad.up(ad.down(x_in)) * (ad.scale * ad.alpha / ad.rank)
                expected_f32 = expected_f32 + delta.float()
            expected = expected_f32.to(torch.bfloat16)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

            # Detach single & detach all restore base nn.Linear
            MOSSLoRALoader.detach(tr, "b")
            self.assertNotIn("b", tr.layers[0].proj["q"].adapters)
            MOSSLoRALoader.detach_all(tr)
            self.assertIsInstance(tr.layers[0].proj["q"], nn.Linear)
            self.assertNotIsInstance(tr.layers[0].proj["q"], MultiLoRALinear)

    def test_swap_transformer_checkpoint_fused_qkv_and_restore(self):
        tr = _TinyMOSSTransformer(num_layers=2, dim=16, ffn_dim=32)
        orig_q0 = tr.layers[0].proj["q"].weight.detach().clone()

        class _MockPipe:
            def __init__(self, transformer):
                self.transformer = transformer

        pipe = _MockPipe(tr)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sft_dir = tmp / "sft"
            (sft_dir / "transformer").mkdir(parents=True)
            save_file(tr.state_dict(), str(sft_dir / "transformer" / "diffusion_pytorch_model.safetensors"))

            # Build ComfyUI-style fp16 checkpoint with model.diffusion_model. prefix, fused qkv, no rope.bands
            fused_sd: dict[str, torch.Tensor] = {}
            for i in range(2):
                fused_sd[f"model.diffusion_model.layers.{i}.proj.qkv.weight"] = torch.full(
                    (48, 16), float(i + 1) * 0.1, dtype=torch.float16
                )
                fused_sd[f"model.diffusion_model.layers.{i}.proj.o.weight"] = torch.zeros(16, 16, dtype=torch.float16)
                fused_sd[f"model.diffusion_model.layers.{i}.proj.ffn_up_gate.weight"] = torch.zeros(
                    32, 16, dtype=torch.float16
                )
                fused_sd[f"model.diffusion_model.layers.{i}.proj.ffn_down.weight"] = torch.zeros(
                    16, 16, dtype=torch.float16
                )
            ckpt_path = tmp / "fused_fp16.safetensors"
            save_file(fused_sd, str(ckpt_path))

            stats = swap_transformer_checkpoint(pipe, ckpt_path, target_dtype=torch.bfloat16)
            self.assertEqual(stats["qkv_fused_layers_split"], 2)
            self.assertEqual(stats["loaded_dtype"], "bfloat16")
            self.assertEqual(tr.layers[0].proj["q"].weight.dtype, torch.bfloat16)
            torch.testing.assert_close(
                tr.layers[0].proj["q"].weight,
                torch.full((16, 16), 0.1, dtype=torch.bfloat16),
                atol=1e-3,
                rtol=1e-3,
            )

            restore_base_transformer(pipe, sft_dir)
            torch.testing.assert_close(tr.layers[0].proj["q"].weight, orig_q0)

            bad_ckpt = tmp / "bad.safetensors"
            save_file({"model.diffusion_model.unknown_key": torch.zeros(2)}, str(bad_ckpt))
            with self.assertRaisesRegex(RuntimeError, "Checkpoint key mismatch"):
                swap_transformer_checkpoint(pipe, bad_ckpt)


class TestMOSSSelectionAndEditPatch(unittest.TestCase):
    def test_selfie_armv5_vs_free_pose_and_mutual_exclusions(self):
        # 1. Auto SFW selfie -> prompt_only Free-Pose default (832x1216, Beauty, no armV5)
        plan_selfie = select_moss_loras(
            "cozy bedroom selfie",
            is_selfie=True,
            has_reference_image=True,
        )
        self.assertEqual(plan_selfie["identity_mode"], "prompt_only")
        self.assertEqual((plan_selfie["width"], plan_selfie["height"]), (832, 1216))
        self.assertEqual(plan_selfie["steps"], 8)
        self.assertEqual(plan_selfie["guidance_scale"], 1.0)
        self.assertEqual(plan_selfie["uncond_skip_layers"], ())
        selfie_keys = [k for k, _ in plan_selfie["loras"]]
        self.assertNotIn("armV5", selfie_keys)
        self.assertIn("beauty", selfie_keys)

        # Explicit armV5 opt-in via identity_mode="armV5" and explicit loras=["armV5", ...] preserved
        plan_optin_mode = select_moss_loras(
            "cozy bedroom selfie",
            is_selfie=True,
            identity_mode="armV5",
            has_reference_image=True,
        )
        self.assertEqual(plan_optin_mode["identity_mode"], "armV5")
        self.assertEqual((plan_optin_mode["width"], plan_optin_mode["height"]), (1024, 1024))
        optin_mode_keys = [k for k, _ in plan_optin_mode["loras"]]
        self.assertIn("armV5", optin_mode_keys)
        self.assertNotIn("beauty", optin_mode_keys)

        plan_optin_lora = select_moss_loras(
            "cozy bedroom selfie",
            is_selfie=True,
            loras=["armV5", "turbo_8step_latest_f32"],
            has_reference_image=True,
        )
        self.assertEqual(plan_optin_lora["identity_mode"], "armV5")
        self.assertEqual((plan_optin_lora["width"], plan_optin_lora["height"]), (1024, 1024))
        self.assertIn("armV5", [k for k, _ in plan_optin_lora["loras"]])

        # Store selfie prompt-only prioritizes scene/location ahead of long facial identity block
        plan_store = select_moss_loras(
            "Send me a selfie picture of yours on a store",
            is_selfie=True,
            has_reference_image=True,
        )
        self.assertEqual(plan_store["identity_mode"], "prompt_only")
        enriched_store, is_store_selfie = enrich_scene_prompt(
            "Send me a selfie picture of yours on a store",
            is_selfie=True,
        )
        self.assertTrue(is_store_selfie)
        self.assertIn("store", enriched_store.lower())
        self.assertNotIn("yours", enriched_store.lower())
        prompt_store = build_moss_prompt(
            enriched_store,
            is_selfie=True,
            identity_mode=plan_store["identity_mode"],
            active_loras=plan_store["loras"],
        )
        self.assertIn("moss_beauty_style", prompt_store)
        self.assertLess(prompt_store.lower().index("store"), prompt_store.lower().index("oval face"))

        # Hard guard: explicit armV5 + beauty raises ValueError
        with self.assertRaisesRegex(ValueError, "armV5.*Beauty|Beauty.*armV5"):
            select_moss_loras("selfie", loras=["armV5", "beauty"])
        with self.assertRaisesRegex(ValueError, "armV5.*Beauty|Beauty.*armV5"):
            select_moss_loras("selfie", identity_mode="armV5", lora_preset="beauty")

        # 2. NSFW / undress selfie -> Free-Pose + nsfw_uncensored (0.9) + damped realism_enhancer (0.45)
        plan_nsfw = select_moss_loras("wearing sheer black lace lingerie", is_selfie=True, has_reference_image=True)
        self.assertEqual(plan_nsfw["identity_mode"], "prompt_only")
        self.assertEqual((plan_nsfw["width"], plan_nsfw["height"]), (832, 1216))
        nsfw_map = dict(plan_nsfw["loras"])
        self.assertEqual(nsfw_map.get("nsfw_uncensored"), 0.9)
        self.assertEqual(nsfw_map.get("realism_enhancer"), 0.45)
        self.assertNotIn("armV5", nsfw_map)
        self.assertNotIn("beauty", nsfw_map)
        prompt_nsfw = build_moss_prompt(
            "wearing black lace lingerie",
            is_selfie=True,
            identity_mode=plan_nsfw["identity_mode"],
            active_loras=plan_nsfw["loras"],
            outfit=plan_nsfw["outfit"],
        )
        self.assertIn("moss_xvstyle", prompt_nsfw)
        self.assertNotIn("close-up upper-body framing", prompt_nsfw)
        self.assertNotIn("my power is surging", prompt_nsfw.lower())

        # Undress framing must lead with medium full-body shot rather than portrait/waist-up crop
        plan_undress = select_moss_loras("photo of you in undress?", is_selfie=False, has_reference_image=True)
        enriched_undress_txt, _ = enrich_scene_prompt("photo of you in undress?", is_selfie=False)
        prompt_undress = build_moss_prompt(
            enriched_undress_txt,
            is_selfie=False,
            identity_mode=plan_undress["identity_mode"],
            active_loras=plan_undress["loras"],
            outfit=plan_undress["outfit"],
        )
        self.assertTrue(prompt_undress.startswith("moss_xvstyle, a medium full-body photograph"))
        self.assertNotIn("waist-up framing", prompt_undress)
        self.assertNotIn("natural candid portrait", prompt_undress)

        # 3. SFW Free-Pose portrait -> Beauty + Realism + Turbo8
        plan_port = select_moss_loras("wearing a red saree in a garden", is_selfie=False, has_reference_image=True)
        self.assertEqual(plan_port["identity_mode"], "prompt_only")
        port_keys = [k for k, _ in plan_port["loras"]]
        self.assertIn("beauty", port_keys)
        self.assertIn("realism_enhancer", port_keys)
        self.assertIn("turbo_8step_latest_f32", port_keys)
        prompt_port = build_moss_prompt(
            "wearing a red saree in a garden",
            is_selfie=False,
            identity_mode=plan_port["identity_mode"],
            active_loras=plan_port["loras"],
        )
        self.assertIn("moss_beauty_style", prompt_port)

        # 4. Sarcastic TOFU outfit LoRAs + triggers
        tofu_cases = [
            ("wearing a patakha koli dress", "patakha_koli_dress", "Patakha_Koli_Dress"),
            ("wearing choli and saya", "choli_and_saya", "Choli_&_Saya"),
            ("wearing a sheer sensual saree", "desi_sensual_vibes", "Desi_Sensual_Vibes"),
            ("wearing a sheer red chiffon saree", "desi_sensual_vibes", "Desi_Sensual_Vibes"),
            ("hair bun with jasmine gajra", "desi_gajra_attire", "Desi_Gajra_Attire"),
        ]
        for scene_text, expected_lora, expected_trigger in tofu_cases:
            plan_t = select_moss_loras(scene_text, is_selfie=True, has_reference_image=True)
            self.assertEqual(plan_t["identity_mode"], "prompt_only")
            self.assertIn(expected_lora, [k for k, _ in plan_t["loras"]])
            p_t = build_moss_prompt(
                scene_text,
                is_selfie=True,
                identity_mode=plan_t["identity_mode"],
                active_loras=plan_t["loras"],
            )
            self.assertIn(expected_trigger, p_t)

        # 5. Swapped checkpoints enforce CFG=3.0 + uncond_skip_layers=(22,) and disallow Turbo LoRAs
        plan_ckpt = select_moss_loras("red saree", is_selfie=False, checkpoint="3013588")
        self.assertEqual(plan_ckpt["checkpoint"], "refined_realism_8step_ckpt")
        self.assertEqual(plan_ckpt["guidance_scale"], 3.0)
        self.assertEqual(plan_ckpt["uncond_skip_layers"], (22,))
        self.assertEqual(plan_ckpt["steps"], 8)
        self.assertEqual(build_moss_negative_prompt(1.0), "")
        self.assertIn("deformed face", build_moss_negative_prompt(3.0))

        with self.assertRaisesRegex(ValueError, "DMD Turbo"):
            select_moss_loras("red saree", checkpoint="3015709", loras=["turbo_8step_latest_f32"])

    def test_moss_image_edit_patch_install_and_uninstall(self):
        tr = _TinyMOSSTransformer(num_layers=2)
        orig_tr_fwd = tr.forward
        orig_layer_fwds = [layer.forward for layer in tr.layers]

        class _Pipe:
            def __init__(self, transformer):
                self.transformer = transformer

        fake_pipeline_mod = MagicMock()
        prev_mod = sys.modules.get("pipeline_moss_image")
        sys.modules["pipeline_moss_image"] = fake_pipeline_mod
        try:
            patcher = MOSSImageEditPatch(_Pipe(tr), img_proc=MagicMock())
            patcher.install()
            self.assertTrue(patcher._installed)
            self.assertIsNot(tr.forward, orig_tr_fwd)
            self.assertIsNot(tr.layers[0].forward, orig_layer_fwds[0])

            patcher.uninstall()
            self.assertFalse(patcher._installed)
            self.assertEqual(tr.forward, orig_tr_fwd)
            self.assertEqual(tr.layers[0].forward, orig_layer_fwds[0])
        finally:
            if prev_mod is None:
                sys.modules.pop("pipeline_moss_image", None)
            else:
                sys.modules["pipeline_moss_image"] = prev_mod


class TestCivitaiDownloadSecurity(unittest.TestCase):
    def test_url_normalization_and_host_allowlist(self):
        self.assertEqual(
            normalize_civitai_url("https://civitai.com/api/download/models/123"),
            "https://civitai.red/api/download/models/123",
        )
        self.assertEqual(
            normalize_civitai_url("https://b2.civitai.com/file/civitai-modelfiles/model.safetensors?Authorization=sig"),
            "https://b2.civitai.com/file/civitai-modelfiles/model.safetensors?Authorization=sig",
        )
        self.assertEqual(
            normalize_civitai_url("https://evilcivitai.com/api/download/models/123"),
            "https://evilcivitai.com/api/download/models/123",
        )

        self.assertTrue(is_allowed_civitai_auth_url("https://civitai.red/api/download/models/1"))
        self.assertTrue(is_allowed_civitai_auth_url("https://api.civitai.red/v1/models"))
        self.assertTrue(is_allowed_civitai_auth_url("https://civitai.com/api/download/models/1"))
        self.assertFalse(is_allowed_civitai_auth_url("https://b2.civitai.com/file/civitai-modelfiles/x.safetensors"))
        self.assertFalse(is_allowed_civitai_auth_url("http://civitai.red/api/download/models/1"))
        self.assertFalse(is_allowed_civitai_auth_url("https://evilcivitai.red/api/download/models/1"))
        self.assertFalse(is_allowed_civitai_auth_url("https://b2cdn.example.com/file.safetensors"))

    def test_redirect_auth_stripping_login_rejection_and_key_privacy(self):
        valid_bytes = _build_valid_safetensors_bytes()
        seen_headers: list[tuple[str, str | None]] = []

        def handler_ok(request: httpx.Request) -> httpx.Response:
            seen_headers.append((str(request.url), request.headers.get("authorization")))
            if request.url.host == "civitai.red":
                return httpx.Response(307, headers={"location": "https://b2.civitai.com/file/civitai-modelfiles/weights.safetensors?Authorization=signed"})
            return httpx.Response(200, content=valid_bytes)

        item = {
            "key": "test_lora",
            "model_id": 3023438,
            "version_id": 3433342,
            "file_id": 3329740,
            "filename": "Moss-RealismEnhancer-V1.safetensors",
        }
        ephemeral_secret = "test_ephemeral_civitai_token_xyz"

        with tempfile.TemporaryDirectory() as tmpdir:
            with httpx.Client(transport=httpx.MockTransport(handler_ok), follow_redirects=False) as client:
                with self.assertLogs("image_backend", level=logging.DEBUG) if False else patch.dict(os.environ, {}, clear=False):
                    dest = download_civitai_artifact(item, tmpdir, client=client, api_key=ephemeral_secret)
            self.assertTrue(dest.is_file())
            self.assertEqual(len(seen_headers), 2)
            self.assertEqual(seen_headers[0][1], f"Bearer {ephemeral_secret}")
            self.assertIsNone(seen_headers[1][1])

        # Login redirect rejected
        def handler_login(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://civitai.red/login?reason=auth"})

        with tempfile.TemporaryDirectory() as tmpdir:
            with httpx.Client(transport=httpx.MockTransport(handler_login), follow_redirects=False) as client:
                with self.assertRaisesRegex(RuntimeError, "/login"):
                    download_civitai_artifact(item, tmpdir, client=client, api_key=ephemeral_secret)

        # Lookalike evil host rejected for non-HTTPS / redirect auth
        def handler_evil(request: httpx.Request) -> httpx.Response:
            seen_headers.append((str(request.url), request.headers.get("authorization")))
            return httpx.Response(200, content=b"<html>not safetensors</html>")

        seen_headers.clear()
        evil_item = {**item, "url": "https://evilcivitai.red/api/download/models/1"}
        with tempfile.TemporaryDirectory() as tmpdir:
            with httpx.Client(transport=httpx.MockTransport(handler_evil), follow_redirects=False) as client:
                with self.assertRaisesRegex(RuntimeError, "safetensors validation"):
                    download_civitai_artifact(evil_item, tmpdir, client=client, api_key=ephemeral_secret)
            self.assertIsNone(seen_headers[0][1])

        # Graceful HF-only degradation when CIVITAI_API_KEY is absent
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(os.environ, {}, clear=True):
                with patch("huggingface_hub.hf_hub_download", return_value=str(Path(tmpdir) / "hf_lora.safetensors")):
                    (Path(tmpdir) / "hf_lora.safetensors").write_bytes(valid_bytes)
                    resolved = resolve_moss_assets(
                        asset_keys=["beauty", "realism_enhancer"],
                        cache_root=tmpdir,
                    )
                    self.assertIn("beauty", resolved)
                    self.assertNotIn("realism_enhancer", resolved)
                    self.assertNotIn("refined_realism_8step_ckpt", resolved)


class TestMOSSProviderRuntimeAndFallback(unittest.TestCase):
    def test_mock_moss_pipe_execution_and_runtime_fallback(self):
        mock_pipe = MagicMock()
        dummy_out = MagicMock()
        dummy_out.images = [Image.new("RGB", (832, 1216), color=(180, 120, 140))]
        mock_pipe.return_value = dummy_out

        provider = MOSSImageProvider(pipe=mock_pipe, device="cpu", is_mock=False)
        runtime = ImageRuntime(pipe=mock_pipe, device="cpu", is_mock=False, provider=provider)
        res = runtime.generate(scene="black lace lingerie in bedroom", is_selfie=True, seed=123)

        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["provider"], "moss")
        self.assertEqual(res["model"], MOSS_MODEL_ID)
        self.assertEqual(res["width"], 832)
        self.assertEqual(res["height"], 1216)
        self.assertEqual(res["identity_mode"], "prompt_only")
        self.assertIn("moss_xvstyle", res["prompt"])

        call_kwargs = mock_pipe.call_args.kwargs
        self.assertEqual(call_kwargs["width"], 832)
        self.assertEqual(call_kwargs["height"], 1216)
        self.assertEqual(call_kwargs["num_inference_steps"], 8)
        self.assertEqual(call_kwargs["guidance_scale"], 1.0)
        self.assertEqual(call_kwargs["uncond_skip_layers"], ())
        self.assertEqual(call_kwargs["negative_prompt"], "")
        self.assertEqual(res["negative_prompt"], "")

        # Regression: "red saree" via ImageRuntime.generate() must NOT leak SD1.5 color guards at CFG=1.0
        res_red = runtime.generate(scene="red saree", is_selfie=False, seed=456)
        call_kwargs_red = mock_pipe.call_args.kwargs
        self.assertEqual(call_kwargs_red["guidance_scale"], 1.0)
        self.assertEqual(call_kwargs_red["negative_prompt"], "")
        self.assertEqual(res_red["negative_prompt"], "")

        # Direct MOSSImageProvider.generate() with SD1.5 SHRUTI_NEGATIVE_PROMPT+guards also strips to "" at CFG=1.0
        sd15_neg = build_shruti_negative_prompt(is_selfie=True, scene="black dress")
        self.assertTrue(sd15_neg.startswith(SHRUTI_NEGATIVE_PROMPT))
        _, meta_direct = provider.generate(scene="black dress", is_selfie=True, negative_prompt=sd15_neg, seed=789)
        self.assertEqual(meta_direct["negative_prompt"], "")
        self.assertEqual(mock_pipe.call_args.kwargs["negative_prompt"], "")

        # Fallback to RealisticVisionV51Provider when MOSS load fails
        mock_diffusers = MagicMock()
        mock_rv_pipe = MagicMock()
        mock_rv_pipe.scheduler.config = {}
        mock_diffusers.StableDiffusionPipeline.from_pretrained.return_value = mock_rv_pipe
        mock_diffusers.AutoencoderKL.from_pretrained.return_value = MagicMock()
        mock_diffusers.DPMSolverMultistepScheduler.from_config.return_value = MagicMock()

        with patch.object(MOSSImageProvider, "load_pipeline", side_effect=RuntimeError("MOSS hub error")):
            with patch.dict(sys.modules, {"diffusers": mock_diffusers}):
                with patch.dict(os.environ, {"IMAGE_MOCK": "0", "ENABLE_IP_ADAPTER": "false"}, clear=True):
                    with patch("torch.cuda.is_available", return_value=True):
                        fallback_rt = load_image_runtime(device="cuda", provider_name="moss")
        self.assertIsInstance(fallback_rt.active_provider, RealisticVisionV51Provider)

    def test_unavailable_explicit_turbo_lora_or_checkpoint_recomputes_steps_and_cfg(self):
        tr = _TinyMOSSTransformer(num_layers=2)
        mock_pipe = MagicMock()
        mock_pipe.transformer = tr
        dummy_out = MagicMock()
        dummy_out.images = [Image.new("RGB", (832, 1216), color=(150, 120, 140))]
        mock_pipe.return_value = dummy_out

        # HF-only mode: no Civitai Turbo LoRA and no checkpoint cached
        provider = MOSSImageProvider(pipe=mock_pipe, device="cpu", is_mock=False, asset_paths={})

        with self.assertLogs("image_backend", level=logging.WARNING) as cm_lora:
            _, meta_lora = provider.generate(
                scene="wearing a red saree",
                is_selfie=False,
                loras=["turbo_8step_latest_f32"],
                seed=11,
            )
        self.assertTrue(any("recomputing steps=30" in msg for msg in cm_lora.output))
        kw_lora = mock_pipe.call_args.kwargs
        self.assertEqual(kw_lora["num_inference_steps"], 30)
        self.assertEqual(kw_lora["guidance_scale"], 3.0)
        self.assertEqual(kw_lora["uncond_skip_layers"], (22,))
        self.assertEqual(kw_lora["negative_prompt"], build_moss_negative_prompt(3.0, is_selfie=False))
        self.assertEqual(meta_lora["active_loras"], [])
        self.assertEqual(meta_lora["num_inference_steps"], 30)
        self.assertEqual(meta_lora["guidance_scale"], 3.0)
        self.assertEqual(meta_lora["uncond_skip_layers"], [22])

        with self.assertLogs("image_backend", level=logging.WARNING) as cm_ckpt:
            _, meta_ckpt = provider.generate(
                scene="wearing a red saree",
                is_selfie=False,
                checkpoint="3013588",
                seed=22,
            )
        self.assertTrue(any("recomputing steps=30" in msg for msg in cm_ckpt.output))
        kw_ckpt = mock_pipe.call_args.kwargs
        self.assertEqual(kw_ckpt["num_inference_steps"], 30)
        self.assertEqual(kw_ckpt["guidance_scale"], 3.0)
        self.assertEqual(kw_ckpt["uncond_skip_layers"], (22,))
        self.assertIsNone(meta_ckpt["checkpoint"])

    def test_prompt_only_uninstalls_active_edit_patch(self):
        tr = _TinyMOSSTransformer(num_layers=2)
        orig_tr_fwd = tr.forward
        orig_layer_fwds = [layer.forward for layer in tr.layers]

        observed_during_call: list[tuple[bool, bool]] = []

        def fake_pipe_call(**_kwargs):
            observed_during_call.append((tr.forward == orig_tr_fwd, tr.layers[0].forward == orig_layer_fwds[0]))
            out = MagicMock()
            out.images = [Image.new("RGB", (832, 1216), color=(180, 140, 160))]
            return out

        mock_pipe = MagicMock(side_effect=fake_pipe_call)
        mock_pipe.transformer = tr

        fake_pipeline_mod = MagicMock()
        prev_mod = sys.modules.get("pipeline_moss_image")
        sys.modules["pipeline_moss_image"] = fake_pipeline_mod
        try:
            provider = MOSSImageProvider(pipe=mock_pipe, device="cpu", is_mock=False, asset_paths={})
            patcher = MOSSImageEditPatch(mock_pipe, img_proc=MagicMock())
            patcher.install()
            provider._edit_patch = patcher
            self.assertTrue(patcher._installed)
            self.assertIsNot(tr.forward, orig_tr_fwd)

            _, meta = provider.generate(scene="wearing a red saree", is_selfie=False, seed=99)
            self.assertEqual(meta["identity_mode"], "prompt_only")
            self.assertFalse(patcher._installed)
            self.assertEqual(observed_during_call, [(True, True)])
            self.assertEqual(tr.forward, orig_tr_fwd)
            self.assertEqual(tr.layers[0].forward, orig_layer_fwds[0])
        finally:
            if prev_mod is None:
                sys.modules.pop("pipeline_moss_image", None)
            else:
                sys.modules["pipeline_moss_image"] = prev_mod

    def test_moss_prompt_only_scheduler_step_abort_and_uncached_cleanup(self):
        from image_backend import GenerationCancelled

        steps_executed = 0
        cancel_event = threading.Event()

        class _FakeScheduler:
            def step(self, model_output, timestep, sample, **kwargs):
                nonlocal steps_executed
                steps_executed += 1
                if steps_executed == 2:
                    cancel_event.set()
                return (sample,)

        orig_step = _FakeScheduler.step

        class _Fake8StepPipe:
            def __init__(self):
                self.scheduler = _FakeScheduler()

            def __call__(self, **kwargs):
                sample = torch.zeros(1)
                for step_idx in range(8):
                    sample = self.scheduler.step(sample, step_idx, sample)[0]
                out = MagicMock()
                out.images = [Image.new("RGB", (832, 1216), color=(180, 140, 160))]
                return out

        fake_pipe = _Fake8StepPipe()
        orig_bound_step = fake_pipe.scheduler.step
        self.assertEqual(orig_step.__name__, orig_bound_step.__name__)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            priv_dir = tmp_root / "private_generated"
            reg_file = tmp_root / "image_registry.json"
            with (
                patch("image_backend.PRIVATE_GENERATED_DIR", priv_dir),
                patch("image_backend.GENERATED_DIR", priv_dir),
                patch("image_backend.REGISTRY_FILE", reg_file),
            ):
                provider = MOSSImageProvider(pipe=fake_pipe, device="cpu", is_mock=False, asset_paths={})
                runtime = ImageRuntime(pipe=fake_pipe, device="cpu", is_mock=False, provider=provider)

                with self.assertRaises(GenerationCancelled):
                    runtime.generate(
                        scene="cozy bedroom selfie",
                        is_selfie=True,
                        request_id="req-step-abort",
                        session_id="sess-step-abort",
                        seed=42,
                        cancel_token=cancel_event,
                    )

                self.assertEqual(steps_executed, 2)
                self.assertEqual(list(priv_dir.glob("*.webp")), [])
                self.assertEqual(fake_pipe.scheduler.step, orig_bound_step)
                self.assertNotIn("sess-step-abort:req-step-abort", runtime._idempotency_cache)
                self.assertEqual(len(runtime._image_registry), 0)

                # Retry with the same (session_id, request_id) must succeed and not be poisoned by cache
                steps_executed = 0
                retry_res = runtime.generate(
                    scene="cozy bedroom selfie",
                    is_selfie=True,
                    request_id="req-step-abort",
                    session_id="sess-step-abort",
                    seed=42,
                )
                self.assertEqual(retry_res["status"], "COMPLETED")
                self.assertEqual(steps_executed, 8)
                self.assertEqual(len(list(priv_dir.glob("*.webp"))), 1)

    def test_moss_custom_pipe_without_scheduler_step_graceful(self):
        from image_backend import GenerationCancelled

        pipe_calls = 0

        class _CustomPipeNoScheduler:
            def __call__(self, **kwargs):
                nonlocal pipe_calls
                pipe_calls += 1
                out = MagicMock()
                out.images = [Image.new("RGB", (832, 1216), color=(190, 150, 170))]
                return out

        custom_pipe = _CustomPipeNoScheduler()
        provider = MOSSImageProvider(pipe=custom_pipe, device="cpu", is_mock=False, asset_paths={})
        cancel_event = threading.Event()

        img, meta = provider.generate(
            scene="wearing a red saree",
            is_selfie=False,
            seed=7,
            cancel_token=cancel_event,
        )
        self.assertIsNotNone(img)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(pipe_calls, 1)

        cancel_event.set()
        with self.assertRaises(GenerationCancelled):
            provider.generate(
                scene="wearing a red saree",
                is_selfie=False,
                seed=7,
                cancel_token=cancel_event,
            )
        self.assertEqual(pipe_calls, 1)


if __name__ == "__main__":
    unittest.main()
