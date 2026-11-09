"""Empirical adversarial test suite for Milestone 3 (Requirement R5).

Tests:
1. CLI Edge Cases:
   - Invalid --provider argument rejection.
   - Missing input / reference / results files.
   - Corrupted JSON inputs (syntax errors, null fields, empty schemas).
2. Fallback Cascade:
   - Qwen provider unavailable -> cascades to SD 1.5.
   - Qwen provider init failure -> cascades to SD 1.5.
   - Both Qwen and SD 1.5 failure -> cascades to Mock.
   - End-to-end generation execution on fallback provider.
3. Multi-Face Primary Subject Selection:
   - Real SCRFD detection on synthetic image with small center face and large off-center face.
   - Bounding-box area priority over confidence within confidence tier.
4. Detection Confidence Cascade:
   - Borderline proposals [0.35, 0.50) salvaged by Tier 2.
   - Area prioritization within Tier 2 candidates.
   - Rejection of sub-0.35 noise proposals.
5. Upper-Center Square Crop Fallback on 0-Face Images:
   - Pure Gaussian noise (portrait 512x768).
   - Landscape image (landscape 800x400).
   - Extreme aspect ratios (tall 200x800, wide 1000x250).
   - Verification of 1:1 aspect ratio, upper-center alignment, and non-crashing 512-D embedding extraction.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from image_backend import ImageRuntime, RealisticVisionV51Provider  # noqa: E402
from scripts.evaluate_identity import (  # noqa: E402
    CANONICAL_FACECROP_PATH,
    ArcFaceEvaluator,
    perform_baseline_floor_check,
    resolve_evaluation_runtime,
)
from scripts.evaluate_identity import (  # noqa: E402
    main as evaluate_identity_main,
)


class TestMilestone3EmpiricalChallenger(unittest.TestCase):
    """Adversarial challenger test harness for Requirement R5."""

    @classmethod
    def setUpClass(cls):
        cls.evaluator = ArcFaceEvaluator(device="cpu")
        cls.facecrop_img = Image.open(CANONICAL_FACECROP_PATH).convert("RGB")

    # =========================================================================
    # 1. CLI Edge Cases
    # =========================================================================

    def test_cli_invalid_provider_argument_rejected(self):
        """Verify argparse rejects invalid --provider arguments with exit code 2."""
        cmd = [
            sys.executable,
            str(ROOT_DIR / "scripts" / "evaluate_identity.py"),
            "--provider",
            "invalid_provider_xyz",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT_DIR))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid choice: 'invalid_provider_xyz'", res.stderr)

    def test_runtime_resolution_unrecognized_provider_falls_back_to_mock(self):
        """Verify resolve_evaluation_runtime safely defaults to mock on unrecognized provider."""
        runtime, prov = resolve_evaluation_runtime(provider_name="unknown_flux_model", device="cpu", use_mock=True)
        self.assertEqual(prov.provider_name(), "mock")
        self.assertTrue(runtime.is_mock)

        # In live mode (use_mock=False), unrecognized provider should also fall through to mock
        runtime_live, prov_live = resolve_evaluation_runtime(provider_name="unknown_flux_model", device="cpu", use_mock=False)
        self.assertEqual(prov_live.provider_name(), "mock")

    def test_cli_missing_output_json_in_contact_sheet_mode_returns_1(self):
        """Verify --contact-sheet-only returns 1 gracefully when output-json does not exist."""
        test_args = [
            "evaluate_identity.py",
            "--contact-sheet-only",
            "--output-json",
            str(ROOT_DIR / ".cache" / "non_existent_results_file_999.json"),
        ]
        with patch.object(sys, "argv", test_args):
            exit_code = evaluate_identity_main()
            self.assertEqual(exit_code, 1)

    def test_cli_missing_canonical_ref_returns_1(self):
        """Verify main() returns 1 when canonical reference image is missing."""
        test_args = [
            "evaluate_identity.py",
            "--phase1-only",
            "--use-mock",
        ]
        with patch("scripts.evaluate_identity.CANONICAL_REF_PATH", Path("/tmp/non_existent_ref.png")):
            with patch.object(sys, "argv", test_args):
                exit_code = evaluate_identity_main()
                self.assertEqual(exit_code, 1)

    def test_missing_legacy_image_in_baseline_floor_check_raises_filenotfound(self):
        """Verify perform_baseline_floor_check raises FileNotFoundError if legacy image is absent."""
        with patch("scripts.evaluate_identity.LEGACY_SHRUTI_PATH", Path("/tmp/non_existent_legacy.jpeg")):
            with self.assertRaises(FileNotFoundError):
                perform_baseline_floor_check(self.evaluator)

    def test_corrupted_json_syntax_in_contact_sheet_mode(self):
        """Verify malformed JSON syntax raises JSONDecodeError during contact-sheet-only loading."""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write("{ bad_json: unquoted, broken_syntax ")
            tmp_path = Path(f.name)

        try:
            test_args = [
                "evaluate_identity.py",
                "--contact-sheet-only",
                "--output-json",
                str(tmp_path),
            ]
            with patch.object(sys, "argv", test_args):
                with self.assertRaises(json.JSONDecodeError):
                    evaluate_identity_main()
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_corrupted_schema_empty_or_null_results(self):
        """Verify contact sheet generation handles empty results array without crashing."""
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            # Valid JSON with empty results list
            json.dump({"phase1_results": [], "phase2_results": []}, f)
            tmp_path = Path(f.name)

        tmp_out = ROOT_DIR / ".cache" / "test_empty_contact_sheet.png"
        try:
            test_args = [
                "evaluate_identity.py",
                "--contact-sheet-only",
                "--output-json",
                str(tmp_path),
                "--output-contact-sheet",
                str(tmp_out),
            ]
            with patch.object(sys, "argv", test_args):
                exit_code = evaluate_identity_main()
                self.assertEqual(exit_code, 0)
                self.assertTrue(tmp_out.is_file())
        finally:
            tmp_path.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)

    # =========================================================================
    # 2. Fallback Cascade Hierarchy
    # =========================================================================

    def test_fallback_cascade_qwen_unavailable_falls_back_to_sd15(self):
        """Simulate Qwen provider is_available()==False, verify seamless fallback to SD 1.5."""
        mock_sd_prov = RealisticVisionV51Provider(device="cpu", is_mock=True)
        mock_sd_runtime = ImageRuntime(provider=mock_sd_prov, device="cpu", is_mock=False)

        with patch("scripts.evaluate_identity.QwenImage21Provider.is_available", return_value=False):
            with patch("image_backend.load_image_runtime", return_value=mock_sd_runtime):
                runtime, prov = resolve_evaluation_runtime("qwen", device="cpu", use_mock=False)
                self.assertEqual(prov.provider_name(), "realistic_vision")
                self.assertEqual(runtime, mock_sd_runtime)

    def test_fallback_cascade_qwen_init_exception_falls_back_to_sd15(self):
        """Simulate Qwen provider throwing an exception on init, verify fallback to SD 1.5."""
        mock_sd_prov = RealisticVisionV51Provider(device="cpu", is_mock=True)
        mock_sd_runtime = ImageRuntime(provider=mock_sd_prov, device="cpu", is_mock=False)

        with patch("scripts.evaluate_identity.QwenImage21Provider", side_effect=RuntimeError("GGUF DiT corrupted")):
            with patch("image_backend.load_image_runtime", return_value=mock_sd_runtime):
                runtime, prov = resolve_evaluation_runtime("qwen", device="cpu", use_mock=False)
                self.assertEqual(prov.provider_name(), "realistic_vision")

    def test_fallback_cascade_both_qwen_and_sd15_fail_falls_back_to_mock(self):
        """Simulate failure in both Qwen and SD 1.5, verify fallback to MockImageProvider."""
        with patch("scripts.evaluate_identity.QwenImage21Provider", side_effect=RuntimeError("GGUF failure")):
            with patch("image_backend.load_image_runtime", side_effect=RuntimeError("SD 1.5 checkpoint missing")):
                runtime, prov = resolve_evaluation_runtime("qwen", device="cpu", use_mock=False)
                self.assertEqual(prov.provider_name(), "mock")
                self.assertTrue(runtime.is_mock)

    def test_fallback_cascade_generation_executes_successfully(self):
        """Verify generation succeeds when resolved via fallback cascade."""
        with patch("scripts.evaluate_identity.QwenImage21Provider.is_available", return_value=False):
            with patch("image_backend.load_image_runtime", side_effect=RuntimeError("SD15 failure")):
                runtime, prov = resolve_evaluation_runtime("auto", device="cpu", use_mock=False)
                self.assertEqual(prov.provider_name(), "mock")

                res = runtime.generate(
                    scene="selfie in a cozy room",
                    user_name="Challenger",
                    request_id="challenger-fallback-test",
                    session_id="challenger-sess",
                    is_selfie=True,
                )
                self.assertEqual(res["status"], "COMPLETED")
                self.assertTrue(Path(ROOT_DIR / ".cache" / "private_generated" / f"{res['image_id']}.webp").is_file())

    # =========================================================================
    # 3. Multi-Face Primary Subject Selection
    # =========================================================================

    def test_multi_face_selection_with_real_scrfd_on_synthetic_composite(self):
        """Empirically verify SCRFD selects larger off-center face over small center face."""
        canvas = Image.new("RGB", (1024, 1024), color=(140, 140, 140))

        # 1. Small face placed in the center (110x110 at (457, 457))
        small_face = self.facecrop_img.resize((110, 110), Image.LANCZOS)
        canvas.paste(small_face, (457, 457))

        # 2. Large face placed off-center (420x420 at (60, 60))
        large_face = self.facecrop_img.resize((420, 420), Image.LANCZOS)
        canvas.paste(large_face, (60, 60))

        det, conf, box, kps = self.evaluator.detect_face(canvas)
        self.assertTrue(det, "Face should be detected in synthetic two-face canvas")
        self.assertGreater(conf, 0.50, "Confidence should meet Tier 1 threshold")

        # Verify selected bbox corresponds to the large off-center face (x1 in [60, 200], y1 in [60, 200])
        self.assertLess(box[0], 250, "Selected box x1 must belong to off-center large face")
        self.assertLess(box[1], 250, "Selected box y1 must belong to off-center large face")

        area = (box[2] - box[0]) * (box[3] - box[1])
        # Large face area is ~420*420 = 176,400 (face box ~ 50,000+); small face area is ~110*110 = 12,100
        self.assertGreater(area, 40000, "Selected primary face must be the large subject")

    def test_multi_face_selection_larger_area_priority_within_confidence_tier(self):
        """Verify larger area is selected even when smaller face has higher detection confidence in Tier 1."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Proposal A: Anchor 0, high confidence (0.95), small bbox area (16x16 = 256)
        s8_scores[0] = 0.95
        s8_bboxes[0] = [1.0, 1.0, 1.0, 1.0]

        # Proposal B: Anchor 50, lower confidence (0.60), large bbox area (140x140 = 19,600)
        s8_scores[50] = 0.60
        s8_bboxes[50] = [8.0, 8.0, 8.0, 8.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (640, 640)))
            self.assertTrue(det)
            self.assertAlmostEqual(conf, 0.60, places=2)
            selected_area = (box[2] - box[0]) * (box[3] - box[1])
            self.assertGreater(selected_area, 10000)

    # =========================================================================
    # 4. Detection Confidence Cascade
    # =========================================================================

    def test_confidence_cascade_salvages_borderline_detection_between_035_and_050(self):
        """Verify proposals with confidence in [0.35, 0.50) are salvaged by Tier 2 fallback."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Single proposal with confidence 0.45 (Tier 2 candidate)
        s8_scores[20] = 0.45
        s8_bboxes[20] = [6.0, 6.0, 6.0, 6.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (640, 640)))
            self.assertTrue(det, "Tier 2 should salvage proposals with conf in [0.35, 0.50)")
            self.assertAlmostEqual(conf, 0.45, places=2)

    def test_confidence_cascade_tier2_selects_largest_area(self):
        """Verify multiple proposals in Tier 2 are prioritized by largest bounding-box area."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Candidate 1: conf 0.48, small bbox area (32x32 = 1,024)
        s8_scores[10] = 0.48
        s8_bboxes[10] = [2.0, 2.0, 2.0, 2.0]

        # Candidate 2: conf 0.38, large bbox area (128x128 = 16,384)
        s8_scores[30] = 0.38
        s8_bboxes[30] = [8.0, 8.0, 8.0, 8.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (640, 640)))
            self.assertTrue(det)
            self.assertAlmostEqual(conf, 0.38, places=2)
            area = (box[2] - box[0]) * (box[3] - box[1])
            self.assertGreater(area, 10000)

    def test_confidence_cascade_rejects_sub_035_noise(self):
        """Verify proposals with confidence < 0.35 are rejected and fall back to square crop."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Single sub-0.35 proposal (conf 0.28)
        s8_scores[5] = 0.28
        s8_bboxes[5] = [5.0, 5.0, 5.0, 5.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (512, 768)))
            self.assertFalse(det)
            self.assertEqual(conf, 0.0)
            self.assertEqual(box, [0.0, 0.0, 512.0, 512.0])

    # =========================================================================
    # 5. Upper-Center Square Crop Fallback on 0-Face Images
    # =========================================================================

    def test_fallback_on_pure_gaussian_noise_portrait(self):
        """Verify fallback on pure noise portrait image (512x768) preserves 1:1 aspect ratio."""
        noise_arr = np.random.randint(0, 256, (768, 512, 3), dtype=np.uint8)
        noise_img = Image.fromarray(noise_arr)

        det, conf, box, kps = self.evaluator.detect_face(noise_img)
        self.assertFalse(det)
        self.assertEqual(conf, 0.0)
        self.assertIsNone(kps)

        # Upper-center square crop on 512x768 portrait: [0, 0, 512, 512]
        self.assertEqual(box, [0.0, 0.0, 512.0, 512.0])
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        self.assertEqual(box_w, box_h, "Fallback crop must have 1:1 square aspect ratio")

        # Aligned embedding extraction should succeed without error
        emb, det_ext, conf_ext, bbox_ext = self.evaluator.extract_aligned_embedding(noise_img)
        self.assertFalse(det_ext)
        self.assertEqual(emb.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=4)

    def test_fallback_on_landscape_orientation(self):
        """Verify fallback on landscape image (800x400) centers horizontally and preserves 1:1 ratio."""
        land_arr = np.zeros((400, 800, 3), dtype=np.uint8)
        land_arr[:200, :] = [135, 206, 235]  # Sky
        land_arr[200:, :] = [34, 139, 34]   # Grass
        land_img = Image.fromarray(land_arr)

        det, conf, box, kps = self.evaluator.detect_face(land_img)
        self.assertFalse(det)
        self.assertEqual(conf, 0.0)

        # Crop size = min(800, 400) = 400
        # cx1 = (800 - 400) // 2 = 200, cy1 = 0, cx2 = 600, cy2 = 400
        self.assertEqual(box, [200.0, 0.0, 600.0, 400.0])
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        self.assertEqual(box_w, box_h, "Fallback crop must be 1:1 square")
        self.assertEqual(box_w, 400.0)

        emb, det_ext, conf_ext, bbox_ext = self.evaluator.extract_aligned_embedding(land_img)
        self.assertFalse(det_ext)
        self.assertEqual(emb.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=4)

    def test_fallback_on_extreme_aspect_ratios(self):
        """Verify fallback on extreme tall and wide aspect ratios does not crash or distort."""
        # 1. Extremely tall: 200x800
        tall_img = Image.new("RGB", (200, 800), color=(50, 50, 50))
        det_t, conf_t, box_t, _ = self.evaluator.detect_face(tall_img)
        self.assertFalse(det_t)
        self.assertEqual(box_t, [0.0, 0.0, 200.0, 200.0])
        emb_t, _, _, _ = self.evaluator.extract_aligned_embedding(tall_img)
        self.assertEqual(emb_t.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(emb_t)), 1.0, places=4)

        # 2. Extremely wide: 1000x250
        wide_img = Image.new("RGB", (1000, 250), color=(50, 50, 50))
        det_w, conf_w, box_w, _ = self.evaluator.detect_face(wide_img)
        self.assertFalse(det_w)
        # crop size 250, cx1 = (1000 - 250) // 2 = 375
        self.assertEqual(box_w, [375.0, 0.0, 625.0, 250.0])
        emb_w, _, _, _ = self.evaluator.extract_aligned_embedding(wide_img)
        self.assertEqual(emb_w.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(emb_w)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
