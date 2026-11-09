"""Empirical Challenger Test Suite for Milestone 3 (Requirement R5 Metric Sensitivity & Adherence).

Tests:
1. Baseline Non-Match Floor Verification:
   - Checks ArcFace cosine similarity of static/Shruti.jpeg against static/shruti_identity.png.
   - Asserts bbox crop similarity does not deviate from empirical 0.2622 floor.
2. Adversarial Non-Face Noise Rejection:
   - Solid colors (white, black, red, green, blue, gray).
   - Uniform and Gaussian noise.
   - Asserts face detection is False and cosine similarity < 0.10.
3. Prompt Adherence Sensitivity & Floor Dynamics:
   - Perfectly matching prompts achieve 1.0 (100% adherence).
   - Disjoint keyword sets are tested under both is_selfie=True and is_selfie=False.
   - Explores framing score heuristics (0.125 for selfie, 0.25 for non-selfie).
4. Prompt Shadowing Fix in ImageRuntime:
   - Calling ImageRuntime(provider=QwenImage21Provider(is_mock=True)).generate()
   - Asserts result["prompt"] contains multimodal compiled <image1> prompt string.
   - Asserts fallback template does NOT overwrite provider prompt.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from image_backend import (  # noqa: E402
    ImageRuntime,
    MockImageProvider,
    QwenImage21Provider,
)
from scripts.evaluate_identity import (  # noqa: E402
    CANONICAL_REF_PATH,
    LEGACY_SHRUTI_PATH,
    ArcFaceEvaluator,
    compute_prompt_adherence,
    perform_baseline_floor_check,
)


class TestMilestone3EmpiricalChallenger(unittest.TestCase):
    """Adversarial challenger test suite for Milestone 3 / Requirement R5."""

    @classmethod
    def setUpClass(cls):
        cls.evaluator = ArcFaceEvaluator(device="cpu")
        cls.canonical_img = Image.open(CANONICAL_REF_PATH).convert("RGB")
        cls.canonical_emb, cls.can_det, cls.can_conf, cls.can_box = (
            cls.evaluator.extract_aligned_embedding(cls.canonical_img)
        )
        assert cls.can_det, "Canonical reference face must be detected"

    # =========================================================================
    # 1. Baseline Non-Match Floor Verification
    # =========================================================================

    def test_baseline_non_match_floor_exactness(self):
        """Verify baseline non-match check against legacy Shruti.jpeg strictly matches ~0.2622."""
        floor_check = perform_baseline_floor_check(self.evaluator)
        self.assertTrue(floor_check["non_match_floor_verified"])
        bbox_sim = floor_check["bbox_crop_cosine_similarity"]
        # Must not deviate from the empirical 0.2622 floor
        self.assertAlmostEqual(bbox_sim, 0.2622, places=3)
        self.assertGreater(bbox_sim, 0.25)
        self.assertLess(bbox_sim, 0.28)

        # Aligned similarity verification
        legacy_img = Image.open(LEGACY_SHRUTI_PATH).convert("RGB")
        emb_leg, det_leg, conf_leg, _ = self.evaluator.extract_aligned_embedding(legacy_img)
        self.assertTrue(det_leg)
        aligned_sim = self.evaluator.compute_similarity(self.canonical_emb, emb_leg)
        self.assertAlmostEqual(aligned_sim, 0.5912, places=2)

    # =========================================================================
    # 2. Adversarial Non-Face Noise Rejection
    # =========================================================================

    def test_adversarial_solid_colors_rejection(self):
        """Verify all solid color images result in detection failure and similarity < 0.10."""
        colors = {
            "pure_white": (255, 255, 255),
            "pure_black": (0, 0, 0),
            "pure_red": (255, 0, 0),
            "pure_green": (0, 255, 0),
            "pure_blue": (0, 0, 255),
            "mid_gray": (128, 128, 128),
        }
        for name, col in colors.items():
            with self.subTest(color=name):
                img = Image.new("RGB", (512, 512), color=col)
                emb, detected, conf, _ = self.evaluator.extract_aligned_embedding(img)
                sim = self.evaluator.compute_similarity(self.canonical_emb, emb)

                self.assertFalse(detected, f"Solid color {name} detected a face!")
                self.assertLess(
                    sim,
                    0.10,
                    f"Solid color {name} cosine similarity ({sim:.4f}) must be < 0.10",
                )

    def test_adversarial_noise_rejection(self):
        """Verify uniform and Gaussian noise images result in detection failure and similarity < 0.10."""
        rng = np.random.RandomState(1337)

        # Uniform noise
        u_arr = rng.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        u_img = Image.fromarray(u_arr, mode="RGB")
        emb_u, det_u, conf_u, _ = self.evaluator.extract_aligned_embedding(u_img)
        sim_u = self.evaluator.compute_similarity(self.canonical_emb, emb_u)

        self.assertFalse(det_u, "Uniform random noise detected a face!")
        self.assertLess(sim_u, 0.10, f"Uniform noise cosine similarity ({sim_u:.4f}) >= 0.10")

        # Gaussian noise
        g_arr = np.clip(rng.normal(128, 45, (512, 512, 3)), 0, 255).astype(np.uint8)
        g_img = Image.fromarray(g_arr, mode="RGB")
        emb_g, det_g, conf_g, _ = self.evaluator.extract_aligned_embedding(g_img)
        sim_g = self.evaluator.compute_similarity(self.canonical_emb, emb_g)

        self.assertFalse(det_g, "Gaussian noise detected a face!")
        self.assertLess(sim_g, 0.10, f"Gaussian noise cosine similarity ({sim_g:.4f}) >= 0.10")

    # =========================================================================
    # 3. Prompt Adherence Verification (Matching vs Disjoint)
    # =========================================================================

    def test_prompt_adherence_perfect_match(self):
        """Verify perfectly matching prompt achieves 100% adherence (1.0)."""
        expected = {
            "is_selfie": True,
            "outfit": "lavender cardigan",
            "environment": "cozy bedroom",
            "lighting": "fairy lights",
        }
        output_prompt = "photorealistic selfie of Shruti wearing a lavender cardigan in a cozy bedroom with fairy lights"
        adherence = compute_prompt_adherence(expected, output_prompt)
        self.assertEqual(adherence, 1.0, f"Expected 1.0 (100%), got {adherence}")

    def test_prompt_adherence_disjoint_keyword_sets(self):
        """Adversarial stress of compute_prompt_adherence on completely disjoint keyword sets.

        Empirically probes framing heuristic behavior:
        - When is_selfie=True, disjoint prompt yields 0.125 (0.5 framing score * 0.25 weight).
        - When is_selfie=False, disjoint prompt yields 0.250 (1.0 framing score * 0.25 weight
          because 'selfie' not in text_corpus).
        """
        expected_selfie = {
            "is_selfie": True,
            "outfit": "red saree",
            "environment": "botanical garden",
            "lighting": "golden hour",
        }
        disjoint_prompt = "astronaut walking on alien lunar surface with neon laser beams"

        adh_selfie = compute_prompt_adherence(expected_selfie, disjoint_prompt)
        # Attribute slots (outfit, env, lighting) score 0.0. Framing defaults to 0.5 -> 0.125
        self.assertEqual(adh_selfie, 0.125)

        expected_portrait = {
            "is_selfie": False,
            "outfit": "red saree",
            "environment": "botanical garden",
            "lighting": "golden hour",
        }
        adh_portrait = compute_prompt_adherence(expected_portrait, disjoint_prompt)
        # Because 'selfie' is not in disjoint_prompt, framing evaluates to 1.0 -> 0.250
        self.assertEqual(adh_portrait, 0.250)

    # =========================================================================
    # 4. Prompt Shadowing Fix in ImageRuntime
    # =========================================================================

    def test_qwen_provider_prompt_shadowing_fix(self):
        """Verify calling ImageRuntime(provider=QwenImage21Provider(is_mock=True)).generate()

        returns result['prompt'] containing the multimodal compiled <image1> prompt string.
        """
        qwen_provider = QwenImage21Provider(device="cpu", is_mock=True)
        runtime = ImageRuntime(provider=qwen_provider, device="cpu", is_mock=True)

        res = runtime.generate(
            scene="wearing an elegant red saree in a lush botanical garden at golden hour",
            is_selfie=False,
            request_id="challenger-shadow-test-01",
            session_id="challenger-sess",
        )

        returned_prompt = res.get("prompt", "")
        self.assertTrue(returned_prompt, "result['prompt'] must not be empty")

        # 1. Primary requirement assertion: <image1> multimodal token is present
        self.assertIn(
            "<image1>",
            returned_prompt,
            f"Prompt shadowing bug detected! '<image1>' missing from result['prompt']: {returned_prompt}",
        )

        # 2. Verify semantic role conditioning directive is retained (not shadowed by default template)
        self.assertIn("strictly conditioned on <image1>", returned_prompt)

        # 3. Verify scene attributes present
        self.assertIn("saree", returned_prompt)
        self.assertIn("botanical garden", returned_prompt)

    def test_qwen_provider_prompt_shadowing_selfie(self):
        """Verify prompt shadowing fix works for selfie mode and compiles <image1>."""
        qwen_provider = QwenImage21Provider(device="cpu", is_mock=True)
        runtime = ImageRuntime(provider=qwen_provider, device="cpu", is_mock=True)

        res = runtime.generate(
            scene="bedroom selfie wearing lavender cardigan",
            is_selfie=True,
            request_id="challenger-shadow-test-02",
            session_id="challenger-sess",
        )

        returned_prompt = res.get("prompt", "")
        self.assertIn("<image1>", returned_prompt)
        self.assertIn("strictly conditioned on <image1>", returned_prompt)
        # Verify selfie framing camera tokens
        self.assertIn("smartphone camera", returned_prompt)

    def test_mock_provider_fallback_prompt_compatibility(self):
        """Verify MockImageProvider still provides a valid non-empty prompt when used with ImageRuntime."""
        mock_provider = MockImageProvider(device="cpu")
        runtime = ImageRuntime(provider=mock_provider, device="cpu", is_mock=True)

        res = runtime.generate(
            scene="drinking coffee in a cafe",
            is_selfie=False,
            request_id="challenger-shadow-test-03",
            session_id="challenger-sess",
        )

        returned_prompt = res.get("prompt", "")
        self.assertTrue(returned_prompt)
        self.assertIn("South Asian woman", returned_prompt)


if __name__ == "__main__":
    unittest.main()
