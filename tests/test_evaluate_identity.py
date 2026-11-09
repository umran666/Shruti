"""Unit tests for the ArcFace quantitative identity evaluation harness (R5)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from image_backend import ImageRuntime, RealisticVisionV51Provider  # noqa: E402
from scripts.evaluate_identity import (  # noqa: E402
    ARCFACE_DST_LANDMARKS,
    CANONICAL_REF_PATH,
    LEGACY_SHRUTI_PATH,
    PHASE1_PROMPTS,
    PHASE2_PROMPTS,
    ArcFaceEvaluator,
    build_visual_contact_sheet,
    compute_aggregate_statistics,
    compute_prompt_adherence,
    non_maximum_suppression,
    perform_baseline_floor_check,
    resolve_evaluation_runtime,
    umeyama_affine,
)


class TestEvaluateIdentityHarness(unittest.TestCase):
    """Test suite for Requirement R5 quantitative ArcFace evaluation harness."""

    def setUp(self):
        self.evaluator = ArcFaceEvaluator(device="cpu")

    def test_prompt_matrices_dimension_and_structure(self):
        """Test Phase 1 has 5 samples and Phase 2 has 25 diverse samples with required keys."""
        self.assertEqual(len(PHASE1_PROMPTS), 5)
        self.assertEqual(len(PHASE2_PROMPTS), 25)

        for p in PHASE1_PROMPTS + PHASE2_PROMPTS:
            self.assertIn("sample_id", p)
            self.assertIn("scene", p)
            self.assertIn("is_selfie", p)
            self.assertIn("seed", p)
            self.assertIn("outfit", p)
            self.assertIn("environment", p)
            self.assertIn("lighting", p)

    def test_canonical_reference_and_legacy_presence(self):
        """Verify existence of authoritative reference assets."""
        self.assertTrue(CANONICAL_REF_PATH.is_file(), f"Missing {CANONICAL_REF_PATH}")
        self.assertTrue(LEGACY_SHRUTI_PATH.is_file(), f"Missing {LEGACY_SHRUTI_PATH}")

    def test_umeyama_affine_transform(self):
        """Test Umeyama similarity transform produces valid 2x3 affine matrix."""
        src_landmarks = np.array(
            [
                [30.0, 50.0],
                [70.0, 50.0],
                [50.0, 70.0],
                [40.0, 90.0],
                [60.0, 90.0],
            ],
            dtype=np.float32,
        )
        matrix = umeyama_affine(src_landmarks, ARCFACE_DST_LANDMARKS)
        self.assertEqual(matrix.shape, (2, 3))
        self.assertFalse(np.isnan(matrix).any())

    def test_non_maximum_suppression(self):
        """Test NMS suppresses overlapping lower-scoring bounding boxes."""
        boxes = np.array(
            [
                [10.0, 10.0, 50.0, 50.0],
                [12.0, 12.0, 48.0, 48.0],  # Heavy overlap
                [100.0, 100.0, 150.0, 150.0],  # Distinct
            ],
            dtype=np.float32,
        )
        scores = np.array([0.9, 0.7, 0.85], dtype=np.float32)
        keep = non_maximum_suppression(boxes, scores, iou_thresh=0.4)
        self.assertIn(0, keep)
        self.assertNotIn(1, keep)  # Overlapping box suppressed
        self.assertIn(2, keep)

    def test_canonical_reference_embedding_extraction(self):
        """Test ArcFace extracts a 512-D L2-normalized embedding from canonical reference."""
        img = Image.open(CANONICAL_REF_PATH).convert("RGB")
        emb, detected, conf, bbox = self.evaluator.extract_aligned_embedding(img)
        self.assertTrue(detected)
        self.assertGreater(conf, 0.7)
        self.assertEqual(emb.shape, (512,))
        norm = float(np.linalg.norm(emb))
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_baseline_non_match_floor_calibration(self):
        """Verify baseline non-match check against legacy Shruti.jpeg produces ~0.262 floor."""
        check = perform_baseline_floor_check(self.evaluator)
        self.assertTrue(check["non_match_floor_verified"])
        self.assertAlmostEqual(check["bbox_crop_cosine_similarity"], 0.262, delta=0.03)

    def test_compute_aggregate_statistics(self):
        """Test computation of mean, min, max, std dev, and failure rate."""
        mock_results = [
            {"cosine_similarity": 0.95, "latency_ms": 100.0, "face_detected": True},
            {"cosine_similarity": 0.90, "latency_ms": 120.0, "face_detected": True},
            {"cosine_similarity": 0.85, "latency_ms": 110.0, "face_detected": False},
        ]
        stats = compute_aggregate_statistics(mock_results)
        self.assertEqual(stats["total_samples"], 3)
        self.assertAlmostEqual(stats["mean_cosine_similarity"], 0.90, places=2)
        self.assertAlmostEqual(stats["min_cosine_similarity"], 0.85, places=2)
        self.assertAlmostEqual(stats["max_cosine_similarity"], 0.95, places=2)
        self.assertEqual(stats["detection_failure_count"], 1)
        self.assertAlmostEqual(stats["detection_failure_rate"], 1 / 3, places=2)

    def test_build_visual_contact_sheet_generation(self):
        """Test contact sheet generates a valid non-empty PNG image."""
        tmp_output = ROOT_DIR / ".cache" / "test_contact_sheet.png"
        sample_results = [
            {
                "sample_id": "TEST-01",
                "scene": "test scene description",
                "is_selfie": False,
                "seed": 9999,
                "outfit": "test outfit",
                "environment": "test env",
                "lighting": "daylight",
                "latency_ms": 150.0,
                "face_detected": True,
                "cosine_similarity": 0.965,
                "file_path": str(CANONICAL_REF_PATH.relative_to(ROOT_DIR)),
            }
        ]
        out_path = build_visual_contact_sheet(
            canonical_ref_path=CANONICAL_REF_PATH,
            results=sample_results,
            output_path=tmp_output,
            summary_stats={"total_samples": 1, "mean_cosine_similarity": 0.965},
        )
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 1000)
        tmp_output.unlink(missing_ok=True)

    def test_cli_provider_argument_and_runtime_resolution(self):
        """Test resolving runtime and providers for qwen, sd15, mock, and auto."""
        # 1. Qwen provider
        runtime_qwen, prov_qwen = resolve_evaluation_runtime("qwen", device="cpu", use_mock=True)
        self.assertEqual(prov_qwen.provider_name(), "qwen_image_2.1")
        self.assertIsInstance(runtime_qwen, ImageRuntime)

        # 2. SD 1.5 provider
        runtime_sd15, prov_sd15 = resolve_evaluation_runtime("sd15", device="cpu", use_mock=True)
        self.assertEqual(prov_sd15.provider_name(), "realistic_vision")
        self.assertIsInstance(runtime_sd15, ImageRuntime)

        # 3. Mock provider
        runtime_mock, prov_mock = resolve_evaluation_runtime("mock", device="cpu", use_mock=True)
        self.assertEqual(prov_mock.provider_name(), "mock")
        self.assertIsInstance(runtime_mock, ImageRuntime)

        # 4. Auto provider (resolves to primary or fallback)
        runtime_auto, prov_auto = resolve_evaluation_runtime("auto", device="cpu", use_mock=True)
        self.assertIn(prov_auto.provider_name(), ("qwen_image_2.1", "realistic_vision", "mock"))

    def test_fallback_hierarchy(self):
        """Test fallback cascade when providers are unavailable (qwen -> sd15 -> mock)."""
        mock_sd_prov = RealisticVisionV51Provider(device="cpu", is_mock=True)
        mock_sd_runtime = ImageRuntime(provider=mock_sd_prov, device="cpu", is_mock=False)
        with patch("scripts.evaluate_identity.QwenImage21Provider.is_available", return_value=False):
            with patch("image_backend.load_image_runtime", return_value=mock_sd_runtime):
                # When Qwen is unavailable, fallback selects SD 1.5
                runtime, prov = resolve_evaluation_runtime("auto", device="cuda", use_mock=False)
                self.assertEqual(prov.provider_name(), "realistic_vision")

        with patch("scripts.evaluate_identity.QwenImage21Provider.is_available", return_value=False):
            with patch("image_backend.load_image_runtime", side_effect=RuntimeError("SD15 missing")):
                # When both Qwen and SD15 are unavailable, fallback selects Mock
                runtime, prov = resolve_evaluation_runtime("auto", device="cuda", use_mock=False)
                self.assertEqual(prov.provider_name(), "mock")

    def test_telemetry_measurement_and_adherence(self):
        """Test compute_prompt_adherence scoring across matching vs non-matching prompts."""
        expected = {
            "is_selfie": True,
            "outfit": "lavender cardigan",
            "environment": "cozy bedroom",
            "lighting": "fairy lights",
        }
        matching_prompt = "photorealistic selfie of Shruti wearing a lavender cardigan in cozy bedroom with fairy lights"
        adherence_high = compute_prompt_adherence(expected, matching_prompt)
        self.assertGreaterEqual(adherence_high, 0.85)

        mismatched_prompt = "portrait of someone in a suit standing on a mountain under bright daylight"
        adherence_low = compute_prompt_adherence(expected, mismatched_prompt)
        self.assertLessEqual(adherence_low, 0.60)
        self.assertGreater(adherence_high, adherence_low)

        # Test aggregate statistics with prompt adherence and VRAM
        sample_results = [
            {"cosine_similarity": 0.96, "latency_ms": 120.0, "peak_vram_mb": 11200.0, "prompt_adherence": 0.95, "face_detected": True},
            {"cosine_similarity": 0.94, "latency_ms": 140.0, "peak_vram_mb": 11150.0, "prompt_adherence": 0.88, "face_detected": True},
        ]
        stats = compute_aggregate_statistics(sample_results)
        self.assertIn("mean_prompt_adherence", stats)
        self.assertAlmostEqual(stats["mean_prompt_adherence"], 0.915, places=3)
        self.assertIn("peak_vram_mb", stats)
        self.assertEqual(stats["peak_vram_mb"], 11200.0)

    def test_full_8_category_prompt_matrix_coverage(self):
        """Verify prompt matrix covers all 8 categories mandated by Requirement R5."""
        all_prompts = PHASE1_PROMPTS + PHASE2_PROMPTS
        self.assertEqual(len(all_prompts), 30)

        # 1. Bedroom selfie
        bedroom_selfies = [p for p in all_prompts if p["is_selfie"] and "bedroom" in p.get("environment", "").lower()]
        self.assertGreaterEqual(len(bedroom_selfies), 1, "Missing bedroom selfie category")

        # 2. Red saree
        red_sarees = [p for p in all_prompts if "saree" in p.get("outfit", "").lower() and "red" in p.get("outfit", "").lower()]
        self.assertGreaterEqual(len(red_sarees), 1, "Missing red saree category")

        # 3. Garden portrait
        garden_portraits = [p for p in all_prompts if not p["is_selfie"] and "garden" in p.get("environment", "").lower()]
        self.assertGreaterEqual(len(garden_portraits), 1, "Missing garden portrait category")

        # 4. Black dress / evening gown
        black_dresses = [p for p in all_prompts if any(k in p.get("outfit", "").lower() for k in ("black", "evening gown", "dress"))]
        self.assertGreaterEqual(len(black_dresses), 1, "Missing black dress / evening gown category")

        # 5. Casual home / cozy cabin
        casual_cabin = [p for p in all_prompts if any(k in p.get("environment", "").lower() for k in ("bedroom", "cabin", "cafe", "indoors"))]
        self.assertGreaterEqual(len(casual_cabin), 1, "Missing casual home / cabin category")

        # 6. Outdoor (gardens, beaches, mountains, city streets, rooftops)
        outdoor_cues = ("garden", "beach", "mountain", "street", "rooftop")
        outdoor_prompts = [p for p in all_prompts if any(c in p.get("environment", "").lower() for c in outdoor_cues)]
        self.assertGreaterEqual(len(outdoor_prompts), 10, "Missing outdoor category coverage")

        # 7. Varied lighting (golden hour, daylight, candle, neon, night, moody)
        lighting_types = {"golden hour", "daylight", "candle", "neon", "night", "moody"}
        found_lighting = set()
        for p in all_prompts:
            lighting_str = p.get("lighting", "").lower()
            for lt in lighting_types:
                if lt in lighting_str:
                    found_lighting.add(lt)
        self.assertTrue({"golden hour", "candle", "neon", "night"}.issubset(found_lighting), f"Missing lighting types: {lighting_types - found_lighting}")

        # 8. Camera angles (selfie vs portrait)
        selfies = [p for p in all_prompts if p["is_selfie"]]
        portraits = [p for p in all_prompts if not p["is_selfie"]]
        self.assertGreaterEqual(len(selfies), 5, "Need varied selfie camera angles")
        self.assertGreaterEqual(len(portraits), 10, "Need varied portrait camera angles")

    def test_multi_face_bounding_box_area_selection(self):
        """Test primary subject selection chooses largest bounding-box area when multiple faces exist."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Proposal 1: Anchor 0, high conf (0.92), small bbox (area = 16*16 = 256)
        s8_scores[0] = 0.92
        s8_bboxes[0] = [1.0, 1.0, 1.0, 1.0]

        # Proposal 2: Anchor 100, slightly lower conf (0.75), large bbox (area = 160*160 = 25,600)
        s8_scores[100] = 0.75
        s8_bboxes[100] = [10.0, 10.0, 10.0, 10.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (640, 640)))
            self.assertTrue(det)
            self.assertAlmostEqual(conf, 0.75, places=2)
            area = (box[2] - box[0]) * (box[3] - box[1])
            self.assertGreater(area, 10000)

    def test_two_tier_confidence_cascade(self):
        """Test Tier 2 fallback cascade detects faces with confidence in [0.35, 0.50)."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        s8_scores = np.zeros(s8_count, dtype=np.float32)
        s8_bboxes = np.zeros((s8_count, 4), dtype=np.float32)
        s8_kpss = np.zeros((s8_count, 5, 2), dtype=np.float32)

        # Single proposal with conf 0.42 (below 0.50, above 0.35)
        s8_scores[50] = 0.42
        s8_bboxes[50] = [5.0, 5.0, 5.0, 5.0]

        mock_outs = [
            s8_scores, np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            s8_bboxes, np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            s8_kpss, np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(Image.new("RGB", (640, 640)))
            self.assertTrue(det)
            self.assertAlmostEqual(conf, 0.42, places=2)

    def test_aspect_ratio_preserving_center_crop_fallback(self):
        """Test detection failure falls back to upper-center square crop preserving 1:1 aspect ratio."""
        s8_count = (640 // 8) * (640 // 8) * 2
        s16_count = (640 // 16) * (640 // 16) * 2
        s32_count = (640 // 32) * (640 // 32) * 2

        mock_outs = [
            np.zeros(s8_count, np.float32), np.zeros(s16_count, np.float32), np.zeros(s32_count, np.float32),
            np.zeros((s8_count, 4), np.float32), np.zeros((s16_count, 4), np.float32), np.zeros((s32_count, 4), np.float32),
            np.zeros((s8_count, 5, 2), np.float32), np.zeros((s16_count, 5, 2), np.float32), np.zeros((s32_count, 5, 2), np.float32),
        ]
        test_img = Image.new("RGB", (512, 768), color=(200, 200, 200))
        with patch.object(self.evaluator.det_session, "run", return_value=mock_outs):
            det, conf, box, kps = self.evaluator.detect_face(test_img)
            self.assertFalse(det)
            self.assertEqual(conf, 0.0)
            self.assertIsNone(kps)
            # Box should be upper-center square: x1=0, y1=0, x2=512, y2=512
            self.assertEqual(box, [0.0, 0.0, 512.0, 512.0])

            # Extracting embedding should succeed without crashing and return 512-D normalized vector
            emb, det_ext, conf_ext, bbox_ext = self.evaluator.extract_aligned_embedding(test_img)
            self.assertFalse(det_ext)
            self.assertEqual(emb.shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
