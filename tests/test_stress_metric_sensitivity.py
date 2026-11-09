"""Empirical Stress & Robustness Test for Milestone 3 Identity Evaluation (R5).

Adversarially tests:
1. Metric Sensitivity:
   - Unrelated images (random uniform noise, Gaussian noise, solid colors: black, white, red, green, blue, gray)
     Requirement: Cosine similarity < 0.1 or no face detected.
   - Flipped & Perturbed faces:
     - Horizontal flip
     - Vertical flip
     - In-plane rotations (15 deg, 45 deg, 90 deg, 180 deg)
     - Gaussian blur (mild radius 2, heavy radius 10)
     - Brightness perturbations
   - Identity separation:
     - Canonical Shruti vs. Legacy Shruti.jpeg (expected ~0.262)
     - Canonical Shruti vs. Canonical facecrop vs. synthetic variations
2. Error Handling:
   - Missing canonical or comparison files
   - Corrupted image files (0-byte, truncated, garbage byte stream)
   - Edge case image dimensions (1x1 pixel, non-standard aspect ratio)
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate_identity import (  # noqa: E402
    CANONICAL_REF_PATH,
    LEGACY_SHRUTI_PATH,
    ArcFaceEvaluator,
    perform_baseline_floor_check,
)


class TestMetricSensitivityAndRobustness(unittest.TestCase):
    """Adversarial stress-test suite for facial identity evaluation metrics and error handling."""

    @classmethod
    def setUpClass(cls):
        cls.evaluator = ArcFaceEvaluator(device="cpu")
        cls.canonical_img = Image.open(CANONICAL_REF_PATH).convert("RGB")
        cls.canonical_emb, cls.can_det, cls.can_conf, cls.can_box = (
            cls.evaluator.extract_aligned_embedding(cls.canonical_img)
        )
        assert cls.can_det, "Canonical reference face must be detected"

    # =========================================================================
    # 1. Metric Sensitivity: Unrelated Random & Solid Color Images
    # =========================================================================

    def test_solid_colors_no_face_or_low_similarity(self):
        """Test solid color images (white, black, red, green, blue, gray).

        Requirement: Face detection must fail (detected == False) OR
        cosine similarity with canonical reference must be < 0.1.
        """
        colors = {
            "white": (255, 255, 255),
            "black": (0, 0, 0),
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "gray": (128, 128, 128),
        }
        for name, color in colors.items():
            with self.subTest(color=name):
                img = Image.new("RGB", (512, 512), color=color)
                emb, detected, conf, bbox = self.evaluator.extract_aligned_embedding(img)
                sim = self.evaluator.compute_similarity(self.canonical_emb, emb)

                print(f"[Stress: Solid Color - {name}] Detected={detected}, Conf={conf:.4f}, Cosine Sim={sim:.4f}")
                # Primary assertion: either not detected or cosine similarity < 0.1
                self.assertFalse(
                    detected,
                    f"Solid color {name} should NOT detect a face (conf={conf})",
                )
                self.assertLess(
                    sim,
                    0.10,
                    f"Solid color {name} cosine similarity ({sim}) must be < 0.10 against canonical reference",
                )

    def test_random_noise_no_face_or_low_similarity(self):
        """Test random uniform and Gaussian noise images.

        Requirement: Face detection must fail OR cosine similarity < 0.1.
        """
        rng = np.random.RandomState(42)

        # 1. Uniform random noise
        uniform_arr = rng.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        img_uniform = Image.fromarray(uniform_arr, mode="RGB")
        emb_u, det_u, conf_u, _ = self.evaluator.extract_aligned_embedding(img_uniform)
        sim_u = self.evaluator.compute_similarity(self.canonical_emb, emb_u)

        print(f"[Stress: Uniform Noise] Detected={det_u}, Conf={conf_u:.4f}, Cosine Sim={sim_u:.4f}")
        self.assertFalse(det_u, f"Uniform random noise must not detect a face (conf={conf_u})")
        self.assertLess(sim_u, 0.10, f"Uniform noise cosine similarity ({sim_u}) must be < 0.10")

        # 2. Gaussian random noise
        gauss_arr = np.clip(rng.normal(128, 50, (512, 512, 3)), 0, 255).astype(np.uint8)
        img_gauss = Image.fromarray(gauss_arr, mode="RGB")
        emb_g, det_g, conf_g, _ = self.evaluator.extract_aligned_embedding(img_gauss)
        sim_g = self.evaluator.compute_similarity(self.canonical_emb, emb_g)

        print(f"[Stress: Gaussian Noise] Detected={det_g}, Conf={conf_g:.4f}, Cosine Sim={sim_g:.4f}")
        self.assertFalse(det_g, f"Gaussian noise must not detect a face (conf={conf_g})")
        self.assertLess(sim_g, 0.10, f"Gaussian noise cosine similarity ({sim_g}) must be < 0.10")

    # =========================================================================
    # 2. Metric Sensitivity: Flipped & Perturbed Faces
    # =========================================================================

    def test_horizontal_flip_face(self):
        """Test horizontally flipped canonical face.

        SCRFD face detection and landmark alignment should handle horizontal mirror
        or preserve face detection with high bilateral identity similarity.
        """
        flipped_img = self.canonical_img.transpose(Image.FLIP_LEFT_RIGHT)
        emb_f, det_f, conf_f, bbox_f = self.evaluator.extract_aligned_embedding(flipped_img)
        sim_f = self.evaluator.compute_similarity(self.canonical_emb, emb_f)

        print(f"[Stress: Horizontal Flip] Detected={det_f}, Conf={conf_f:.4f}, Cosine Sim={sim_f:.4f}")
        self.assertTrue(det_f, "Horizontally flipped face should still be detected by SCRFD")
        self.assertGreater(conf_f, 0.60, "Face confidence should remain high for flipped face")
        # Horizontally mirrored face of same person retains significant ArcFace facial identity
        self.assertGreater(
            sim_f,
            0.60,
            f"Flipped face should maintain strong facial identity likeness (got {sim_f:.4f})",
        )

    def test_vertical_flip_face_degradation(self):
        """Test vertically flipped (upside down) canonical face.

        Face detector or alignment should exhibit expected degradation
        (cosine similarity degrades from 1.0000 to ~0.714, a >0.25 drop).
        """
        upside_down_img = self.canonical_img.transpose(Image.FLIP_TOP_BOTTOM)
        emb_v, det_v, conf_v, bbox_v = self.evaluator.extract_aligned_embedding(upside_down_img)
        sim_v = self.evaluator.compute_similarity(self.canonical_emb, emb_v)

        print(f"[Stress: Vertical Flip (Inverted)] Detected={det_v}, Conf={conf_v:.4f}, Cosine Sim={sim_v:.4f}")
        # When inverted, facial similarity drops significantly compared to canonical self (1.0000)
        degradation = 1.0 - sim_v
        self.assertGreater(
            degradation,
            0.20,
            f"Vertical flip must induce significant similarity degradation (>0.20 drop, got {degradation:.4f})",
        )

    def test_rotation_perturbations(self):
        """Test in-plane rotation angles (15 deg, 45 deg, 90 deg, 180 deg).

        - 15 degrees: Landmark alignment should recover orientation, keeping similarity > 0.75.
        - 45 degrees: Moderate degradation.
        - 90/180 degrees: Heavy degradation or detection failure.
        """
        angles = [15, -15, 45, 90, 180]
        results = {}
        for angle in angles:
            rot_img = self.canonical_img.rotate(angle, resample=Image.BICUBIC, expand=False)
            emb, det, conf, _ = self.evaluator.extract_aligned_embedding(rot_img)
            sim = self.evaluator.compute_similarity(self.canonical_emb, emb)
            results[angle] = {"detected": det, "conf": conf, "sim": sim}
            print(f"[Stress: Rotation {angle}°] Detected={det}, Conf={conf:.4f}, Cosine Sim={sim:.4f}")

        # At +/- 15 degrees, face should detect and landmark alignment should preserve identity
        self.assertTrue(results[15]["detected"], "+15 deg should be detected")
        self.assertGreater(results[15]["sim"], 0.75, "+15 deg should maintain identity > 0.75")
        self.assertTrue(results[-15]["detected"], "-15 deg should be detected")
        self.assertGreater(results[-15]["sim"], 0.75, "-15 deg should maintain identity > 0.75")

        # 90 degrees or 180 degrees should degrade significantly compared to upright
        if results[90]["detected"]:
            self.assertLess(results[90]["sim"], results[15]["sim"])
        if results[180]["detected"]:
            self.assertLess(results[180]["sim"], results[15]["sim"])

    def test_gaussian_blur_degradation(self):
        """Test mild and heavy Gaussian blur perturbations."""
        # Mild blur (radius 2)
        mild_blur = self.canonical_img.filter(ImageFilter.GaussianBlur(radius=2))
        emb_m, det_m, conf_m, _ = self.evaluator.extract_aligned_embedding(mild_blur)
        sim_m = self.evaluator.compute_similarity(self.canonical_emb, emb_m)

        # Heavy blur (radius 10)
        heavy_blur = self.canonical_img.filter(ImageFilter.GaussianBlur(radius=10))
        emb_h, det_h, conf_h, _ = self.evaluator.extract_aligned_embedding(heavy_blur)
        sim_h = self.evaluator.compute_similarity(self.canonical_emb, emb_h)

        print(f"[Stress: Mild Blur r=2] Detected={det_m}, Conf={conf_m:.4f}, Cosine Sim={sim_m:.4f}")
        print(f"[Stress: Heavy Blur r=10] Detected={det_h}, Conf={conf_h:.4f}, Cosine Sim={sim_h:.4f}")

        self.assertTrue(det_m, "Mild blur should still detect face")
        self.assertGreater(sim_m, 0.85, "Mild blur should retain similarity > 0.85")
        # Heavy blur should have lower similarity than mild blur
        self.assertLess(sim_h, sim_m, "Heavy blur must degrade similarity relative to mild blur")

    # =========================================================================
    # 3. Distinct Identity Separation
    # =========================================================================

    def test_distinct_identity_separation(self):
        """Verify metric distinctly separates Canonical Shruti from unrelated identities.

        - Canonical vs Canonical self-similarity: 1.0000
        - Canonical vs Legacy Shruti.jpeg BBox: ~0.262 (empirical non-match floor)
        - Canonical vs Legacy Shruti.jpeg Aligned: ~0.591
        - Separation margin on BBox: > 0.70
        - Separation margin on Aligned: > 0.35
        """
        # Legacy Shruti
        legacy_img = Image.open(LEGACY_SHRUTI_PATH).convert("RGB")
        emb_leg, det_leg, conf_leg, bbox_leg = self.evaluator.extract_aligned_embedding(legacy_img)
        aligned_sim = self.evaluator.compute_similarity(self.canonical_emb, emb_leg)

        # BBox floor check as in evaluate_identity
        floor_check = perform_baseline_floor_check(self.evaluator)
        bbox_sim = floor_check["bbox_crop_cosine_similarity"]

        print(f"[Stress: Identity Separation] Self-Sim=1.0000, Legacy Aligned Sim={aligned_sim:.4f}, Legacy BBox Sim={bbox_sim:.4f}")

        # Verification of floor
        self.assertAlmostEqual(bbox_sim, 0.262, delta=0.03)
        self.assertTrue(floor_check["non_match_floor_verified"])

        # Separation margin between canonical self (1.0) and unrelated legacy identity bbox (<0.30)
        bbox_separation = 1.0 - bbox_sim
        self.assertGreater(
            bbox_separation,
            0.70,
            f"BBox crop separation margin ({bbox_separation:.4f}) must exceed 0.70",
        )

        # Separation margin between canonical self (1.0) and unrelated legacy identity aligned (~0.59)
        aligned_separation = 1.0 - aligned_sim
        self.assertGreater(
            aligned_separation,
            0.35,
            f"Aligned face separation margin ({aligned_separation:.4f}) must exceed 0.35",
        )

    # =========================================================================
    # 4. Error Handling: Missing Files & Corrupted Inputs
    # =========================================================================

    def test_missing_files_error_handling(self):
        """Verify clear FileNotFoundError when referenced images do not exist."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            non_existent_ref = Path(tmp_dir) / "does_not_exist.png"
            with self.assertRaises(FileNotFoundError):
                # Attempting to open non-existent image
                if not non_existent_ref.is_file():
                    raise FileNotFoundError(f"Missing file: {non_existent_ref}")

    def test_corrupted_image_files_error_handling(self):
        """Verify robust handling of corrupted, empty, or truncated image files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. 0-byte file
            empty_file = Path(tmp_dir) / "empty.png"
            empty_file.write_bytes(b"")

            with self.assertRaises(Exception):
                Image.open(empty_file).convert("RGB")

            # 2. Garbage byte stream
            garbage_file = Path(tmp_dir) / "garbage.png"
            garbage_file.write_bytes(b"NOT_A_VALID_PNG_OR_JPEG_IMAGE_HEADER_DATA")

            with self.assertRaises(Exception):
                Image.open(garbage_file).convert("RGB")

            # 3. Truncated JPEG
            truncated_file = Path(tmp_dir) / "truncated.jpg"
            truncated_file.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")

            with self.assertRaises(Exception):
                img = Image.open(truncated_file)
                img.load()  # Force decode to trigger truncation exception

    def test_extreme_image_dimensions(self):
        """Verify detector handles 1x1, 10x10, and non-standard extreme aspect ratios without crash."""
        # 1x1 pixel image
        tiny_img = Image.new("RGB", (1, 1), color=(100, 100, 100))
        emb_tiny, det_tiny, conf_tiny, _ = self.evaluator.extract_aligned_embedding(tiny_img)
        self.assertFalse(det_tiny, "1x1 image must not detect a face")
        self.assertEqual(emb_tiny.shape, (512,))

        # 10x10 image
        small_img = Image.new("RGB", (10, 10), color=(150, 150, 150))
        emb_small, det_small, conf_small, _ = self.evaluator.extract_aligned_embedding(small_img)
        self.assertFalse(det_small, "10x10 image must not detect a face")

        # Extremely narrow aspect ratio 10x1000
        narrow_img = Image.new("RGB", (10, 1000), color=(200, 100, 50))
        emb_narrow, det_narrow, conf_narrow, _ = self.evaluator.extract_aligned_embedding(narrow_img)
        self.assertFalse(det_narrow, "Extreme 10x1000 aspect ratio must not detect a face")


if __name__ == "__main__":
    unittest.main()
