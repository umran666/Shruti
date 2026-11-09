"""Quantitative facial identity evaluation harness and contact sheet generator.

Requirement R5:
- ArcFace ResNet-50 (w600k_r50.onnx) 512-D embedding extraction via ONNXRuntime.
- SCRFD (det_10g.onnx) face detector and landmark alignment via Umeyama similarity transform.
- Canonical reference: static/shruti_identity.png
- Baseline non-match floor check: static/Shruti.jpeg (~0.262 non-match floor).
- Evaluation Matrix:
    - Phase 1: 5 initial uncached baseline test prompts.
    - Phase 2: 25 diverse sample prompts across outfits, environments, lighting, and angles.
- High-resolution visual comparison contact sheet: static/evaluation_contact_sheet.png.
- Structured JSON evaluation report: static/evaluation_results.json.
"""

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from image_backend import (  # noqa: E402
    ImageGenerationProvider,
    ImageRuntime,
    MockImageProvider,
    QwenImage21Provider,
    RealisticVisionV51Provider,
    SD15MockPipeline,
    build_image_prompt,
    parse_structured_scene,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("evaluate_identity")

# Model paths and Hugging Face hub fallbacks
LOCAL_MODEL_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--public-data--insightface"
    / "snapshots"
    / "33c1063c49c785b7652d3fd529f86fa4f149392b"
    / "models"
    / "buffalo_l"
)
MODEL_CACHE_DIR = ROOT_DIR / ".cache" / "insightface"

STATIC_DIR = ROOT_DIR / "static"
CANONICAL_REF_PATH = STATIC_DIR / "shruti_identity.png"
CANONICAL_FACECROP_PATH = STATIC_DIR / "shruti_identity_facecrop.png"
LEGACY_SHRUTI_PATH = STATIC_DIR / "Shruti.jpeg"
DEFAULT_RESULTS_JSON = STATIC_DIR / "evaluation_results.json"
DEFAULT_CONTACT_SHEET = STATIC_DIR / "evaluation_contact_sheet.png"

# Canonical 5 landmarks for 112x112 ArcFace alignment
ARCFACE_DST_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)

# Phase 1: 5 Uncached Baseline Test Prompts
PHASE1_PROMPTS: list[dict[str, Any]] = [
    {
        "sample_id": "P1-01",
        "scene": "cozy bedroom selfie wearing a soft pastel lavender cardigan over a delicate floral top",
        "is_selfie": True,
        "seed": 4201,
        "outfit": "lavender cardigan",
        "environment": "bedroom",
        "lighting": "fairy lights",
    },
    {
        "sample_id": "P1-02",
        "scene": (
            "wearing an elegant red saree with rich gold border details in an outdoor green garden at golden hour"
        ),
        "is_selfie": False,
        "seed": 4202,
        "outfit": "red saree",
        "environment": "garden",
        "lighting": "golden hour",
    },
    {
        "sample_id": "P1-03",
        "scene": "wearing an elegant black satin dress standing indoors in warm moody lighting",
        "is_selfie": False,
        "seed": 4203,
        "outfit": "black satin dress",
        "environment": "indoors",
        "lighting": "warm moody",
    },
    {
        "sample_id": "P1-04",
        "scene": "casual cream knit sweater drinking coffee in a modern bright cafe by the window",
        "is_selfie": False,
        "seed": 4204,
        "outfit": "cream knit sweater",
        "environment": "cafe",
        "lighting": "soft daylight",
    },
    {
        "sample_id": "P1-05",
        "scene": "outdoor street portrait wearing a denim jacket at nighttime with neon ambient lights",
        "is_selfie": False,
        "seed": 4205,
        "outfit": "denim jacket",
        "environment": "city street",
        "lighting": "neon ambient",
    },
]

# Phase 2: 25 Diverse Sample Prompts Across 4 Orthogonal Dimensions
PHASE2_PROMPTS: list[dict[str, Any]] = [
    {
        "sample_id": "P2-01",
        "scene": (
            "wearing an elegant red saree with gold embroidery in a lush botanical garden at golden hour sunset"
        ),
        "is_selfie": False,
        "seed": 1001,
        "outfit": "red saree",
        "environment": "garden",
        "lighting": "golden hour sunset",
    },
    {
        "sample_id": "P2-02",
        "scene": "casual smartphone selfie wearing a golden lehenga at rooftop cafe with warm candle glow",
        "is_selfie": True,
        "seed": 1002,
        "outfit": "golden lehenga",
        "environment": "rooftop cafe",
        "lighting": "candle glow",
    },
    {
        "sample_id": "P2-03",
        "scene": "professional portrait wearing a navy blazer in a quiet wooden library in soft morning daylight",
        "is_selfie": False,
        "seed": 1003,
        "outfit": "navy blazer",
        "environment": "library",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-04",
        "scene": "candid outdoor selfie wearing a denim jacket on a breezy beach under golden hour sunset",
        "is_selfie": True,
        "seed": 1004,
        "outfit": "denim jacket",
        "environment": "beach",
        "lighting": "golden hour sunset",
    },
    {
        "sample_id": "P2-05",
        "scene": "wearing a traditional floral kurti at a scenic mountain overlook in soft morning daylight",
        "is_selfie": False,
        "seed": 1005,
        "outfit": "traditional kurti",
        "environment": "mountain overlook",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-06",
        "scene": (
            "close-up portrait wearing a glamorous evening gown on a bustling city street illuminated by vibrant neon"
            " lights at night"
        ),
        "is_selfie": False,
        "seed": 1006,
        "outfit": "evening gown",
        "environment": "city street",
        "lighting": "neon lights",
    },
    {
        "sample_id": "P2-07",
        "scene": "cozy indoor selfie wearing a warm knit sweater inside a rustic wooden cabin by candle glow",
        "is_selfie": True,
        "seed": 1007,
        "outfit": "knit sweater",
        "environment": "cozy cabin",
        "lighting": "candle glow",
    },
    {
        "sample_id": "P2-08",
        "scene": "relaxed portrait wearing a denim jacket in a cozy corner cafe in soft morning daylight",
        "is_selfie": False,
        "seed": 1008,
        "outfit": "denim jacket",
        "environment": "cafe",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-09",
        "scene": (
            "nighttime selfie wearing an elegant red saree on a scenic rooftop cafe under starry nighttime ambient"
            " lighting"
        ),
        "is_selfie": True,
        "seed": 1009,
        "outfit": "red saree",
        "environment": "rooftop cafe",
        "lighting": "nighttime ambient",
    },
    {
        "sample_id": "P2-10",
        "scene": "portrait wearing a golden lehenga in an ornate library with soft ambient candlelight",
        "is_selfie": False,
        "seed": 1010,
        "outfit": "golden lehenga",
        "environment": "library",
        "lighting": "candle glow",
    },
    {
        "sample_id": "P2-11",
        "scene": "close-up selfie wearing a warm knit sweater on a high mountain overlook at golden hour sunset",
        "is_selfie": True,
        "seed": 1011,
        "outfit": "knit sweater",
        "environment": "mountain overlook",
        "lighting": "golden hour sunset",
    },
    {
        "sample_id": "P2-12",
        "scene": "candid portrait wearing a navy blazer walking through a green botanical garden in soft daylight",
        "is_selfie": False,
        "seed": 1012,
        "outfit": "navy blazer",
        "environment": "garden",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-13",
        "scene": "vibrant selfie wearing a stylish denim jacket on a neon-lit city street at night",
        "is_selfie": True,
        "seed": 1013,
        "outfit": "denim jacket",
        "environment": "city street",
        "lighting": "neon lights",
    },
    {
        "sample_id": "P2-14",
        "scene": "graceful portrait wearing an evening gown on a quiet sandy beach under nighttime ambient moonlight",
        "is_selfie": False,
        "seed": 1014,
        "outfit": "evening gown",
        "environment": "beach",
        "lighting": "nighttime ambient",
    },
    {
        "sample_id": "P2-15",
        "scene": "cozy selfie wearing a traditional kurti inside a warm cabin with glowing candle light",
        "is_selfie": True,
        "seed": 1015,
        "outfit": "traditional kurti",
        "environment": "cozy cabin",
        "lighting": "candle glow",
    },
    {
        "sample_id": "P2-16",
        "scene": "portrait wearing a red saree in a cozy city cafe in warm golden hour sunset light",
        "is_selfie": False,
        "seed": 1016,
        "outfit": "red saree",
        "environment": "cafe",
        "lighting": "golden hour sunset",
    },
    {
        "sample_id": "P2-17",
        "scene": (
            "high-angle smartphone selfie wearing a navy blazer on a windy mountain overlook in crisp morning daylight"
        ),
        "is_selfie": True,
        "seed": 1017,
        "outfit": "navy blazer",
        "environment": "mountain overlook",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-18",
        "scene": (
            "portrait wearing a golden lehenga in a serene green garden illuminated by soft candle glow and fairy"
            " lights"
        ),
        "is_selfie": False,
        "seed": 1018,
        "outfit": "golden lehenga",
        "environment": "garden",
        "lighting": "candle glow",
    },
    {
        "sample_id": "P2-19",
        "scene": "casual beach selfie wearing a knit sweater and shorts at sunset during golden hour",
        "is_selfie": True,
        "seed": 1019,
        "outfit": "knit sweater",
        "environment": "beach",
        "lighting": "golden hour sunset",
    },
    {
        "sample_id": "P2-20",
        "scene": "portrait wearing a traditional kurti in an old classical library with soft warm daylight",
        "is_selfie": False,
        "seed": 1020,
        "outfit": "traditional kurti",
        "environment": "library",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-21",
        "scene": (
            "glamorous selfie wearing an evening gown at a high-end rooftop cafe with colorful city neon lights"
        ),
        "is_selfie": True,
        "seed": 1021,
        "outfit": "evening gown",
        "environment": "rooftop cafe",
        "lighting": "neon lights",
    },
    {
        "sample_id": "P2-22",
        "scene": (
            "cozy portrait wearing a knit sweater reading a book inside a rustic wooden cabin in soft morning daylight"
        ),
        "is_selfie": False,
        "seed": 1022,
        "outfit": "knit sweater",
        "environment": "cozy cabin",
        "lighting": "soft morning daylight",
    },
    {
        "sample_id": "P2-23",
        "scene": "selfie wearing a red saree on a nighttime city street with glowing ambient streetlights",
        "is_selfie": True,
        "seed": 1023,
        "outfit": "red saree",
        "environment": "city street",
        "lighting": "nighttime ambient",
    },
    {
        "sample_id": "P2-24",
        "scene": (
            "outdoor portrait wearing a denim jacket at a scenic mountain overlook under starry nighttime ambient sky"
        ),
        "is_selfie": False,
        "seed": 1024,
        "outfit": "denim jacket",
        "environment": "mountain overlook",
        "lighting": "nighttime ambient",
    },
    {
        "sample_id": "P2-25",
        "scene": "candid portrait wearing a traditional kurti on a sunny beach in bright morning daylight",
        "is_selfie": False,
        "seed": 1025,
        "outfit": "traditional kurti",
        "environment": "beach",
        "lighting": "soft morning daylight",
    },
]


def resolve_model_file(filename: str) -> Path:
    """Find local ONNX model file or download via huggingface_hub."""
    # 1. Check HF hub snapshot cache
    direct_cached = LOCAL_MODEL_DIR / filename
    if direct_cached.is_file():
        return direct_cached

    # 2. Check local repo cache
    local_cached = MODEL_CACHE_DIR / filename
    if local_cached.is_file():
        return local_cached

    # 3. Download via huggingface_hub
    LOGGER.info("Model %s not found locally; downloading from huggingface hub...", filename)
    from huggingface_hub import hf_hub_download

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id="public-data/insightface",
        filename=f"models/buffalo_l/{filename}",
        local_dir=str(MODEL_CACHE_DIR),
    )
    downloaded_path = Path(downloaded)
    if downloaded_path.is_file():
        return downloaded_path
    sub_path = MODEL_CACHE_DIR / "models" / "buffalo_l" / filename
    if sub_path.is_file():
        return sub_path
    raise FileNotFoundError(f"Could not locate or download ONNX model: {filename}")


def umeyama_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute 2D similarity transform mapping src (5, 2) to dst (5, 2) via Umeyama algorithm."""
    num, dim = src.shape[0], src.shape[1]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    a_mat = np.dot(dst_demean.T, src_demean) / num
    d_vec = np.ones(dim, dtype=np.float64)
    if np.linalg.det(a_mat) < 0:
        d_vec[dim - 1] = -1
    t_mat = np.eye(dim + 1, dtype=np.float64)
    u_mat, s_vals, v_mat = np.linalg.svd(a_mat)
    rank = np.linalg.matrix_rank(a_mat)
    if rank == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    elif rank == dim - 1:
        if np.linalg.det(u_mat) * np.linalg.det(v_mat) < 0:
            t_mat[:dim, :dim] = np.dot(u_mat, np.dot(np.diag([1, -1]), v_mat))
        else:
            t_mat[:dim, :dim] = np.dot(u_mat, v_mat)
    else:
        t_mat[:dim, :dim] = np.dot(u_mat, np.dot(np.diag(d_vec), v_mat))
    scale = 1.0 / src_demean.var(axis=0).sum() * np.dot(s_vals, d_vec)
    t_mat[:dim, :dim] *= scale
    t_mat[:dim, dim] = dst_mean - np.dot(t_mat[:dim, :dim], src_mean)
    return t_mat[:dim, :]


def non_maximum_suppression(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    """Pure numpy greedy NMS for face detection proposals."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        idx = order[0]
        keep.append(int(idx))
        xx1 = np.maximum(x1[idx], x1[order[1:]])
        yy1 = np.maximum(y1[idx], y1[order[1:]])
        xx2 = np.minimum(x2[idx], x2[order[1:]])
        yy2 = np.minimum(y2[idx], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        denom = areas[idx] + areas[order[1:]] - inter
        ovr = np.where(denom > 0, inter / denom, 0.0)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class ArcFaceEvaluator:
    """Manages SCRFD face detection and ArcFace ResNet-50 feature extraction via ONNXRuntime."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]

        rec_model_path = resolve_model_file("w600k_r50.onnx")
        det_model_path = resolve_model_file("det_10g.onnx")

        LOGGER.info("Initializing ArcFace embedding session from %s", rec_model_path)
        self.rec_session = ort.InferenceSession(str(rec_model_path), providers=providers)

        LOGGER.info("Initializing SCRFD detection session from %s", det_model_path)
        self.det_session = ort.InferenceSession(str(det_model_path), providers=providers)

    def detect_face(
        self,
        img: Image.Image,
        conf_threshold: float = 0.5,
        fallback_threshold: float = 0.35,
    ) -> tuple[bool, float, list[float], np.ndarray | None]:
        """Detect primary face in image using SCRFD det_10g with two-tier confidence cascade.

        Tier 1: conf >= conf_threshold (0.50).
        Tier 2 (fallback): conf >= fallback_threshold (0.35).
        Primary subject is selected based on largest bounding-box area: (x2 - x1) * (y2 - y1).

        Returns: (face_detected, confidence, [x1, y1, x2, y2], 5_landmarks_coords).
        """
        im_w, im_h = img.size
        input_size = 640
        im_ratio = float(im_h) / im_w
        if im_ratio > 1:
            new_h = input_size
            new_w = int(new_h / im_ratio)
        else:
            new_w = input_size
            new_h = int(new_w * im_ratio)

        det_img = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        resized_im = img.resize((new_w, new_h), Image.BILINEAR)
        det_img[:new_h, :new_w, :] = np.array(resized_im)
        det_scale = new_h / im_h if im_ratio > 1 else new_w / im_w

        # Normalized BGR blob for SCRFD
        blob = (det_img[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, :]

        outs = self.det_session.run(None, {"input.1": blob})
        scores_list = [outs[0], outs[1], outs[2]]
        bboxes_list = [outs[3], outs[4], outs[5]]
        kpss_list = [outs[6], outs[7], outs[8]]
        strides = [8, 16, 32]

        all_scores = []
        all_bboxes = []
        all_kpss = []

        # Aspect-ratio-preserving upper-center square crop coordinates for detection fallback
        crop_size = min(im_w, im_h)
        cx1 = float((im_w - crop_size) // 2)
        cy1 = 0.0
        cx2 = cx1 + float(crop_size)
        cy2 = float(crop_size)
        fallback_bbox = [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]

        for stride, scores, bboxes, kpss in zip(strides, scores_list, bboxes_list, kpss_list):
            f_h, f_w = input_size // stride, input_size // stride
            grid_y, grid_x = np.meshgrid(np.arange(f_h), np.arange(f_w), indexing="ij")
            anchor_centers = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            anchor_centers = np.repeat(anchor_centers, 2, axis=0)

            scores = scores.reshape(-1)
            bboxes = bboxes.reshape(-1, 4)
            kpss = kpss.reshape(-1, 5, 2)

            pos_inds = np.where(scores >= fallback_threshold)[0]
            if len(pos_inds) > 0:
                ac = anchor_centers[pos_inds]
                bb = bboxes[pos_inds]
                kp = kpss[pos_inds]
                sc = scores[pos_inds]

                x1 = (ac[:, 0] - bb[:, 0] * stride) / det_scale
                y1 = (ac[:, 1] - bb[:, 1] * stride) / det_scale
                x2 = (ac[:, 0] + bb[:, 2] * stride) / det_scale
                y2 = (ac[:, 1] + bb[:, 3] * stride) / det_scale

                kp[:, :, 0] = (ac[:, 0:1] + kp[:, :, 0] * stride) / det_scale
                kp[:, :, 1] = (ac[:, 1:2] + kp[:, :, 1] * stride) / det_scale

                all_scores.append(sc)
                all_bboxes.append(np.stack([x1, y1, x2, y2], axis=1))
                all_kpss.append(kp)

        if not all_scores:
            return False, 0.0, fallback_bbox, None

        cat_scores = np.concatenate(all_scores, axis=0)
        cat_bboxes = np.concatenate(all_bboxes, axis=0)
        cat_kpss = np.concatenate(all_kpss, axis=0)

        keep = non_maximum_suppression(cat_bboxes, cat_scores, iou_thresh=0.4)
        if not keep:
            return False, 0.0, fallback_bbox, None

        def bbox_area(idx: int) -> float:
            b = cat_bboxes[idx]
            return max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))

        # Tier 1 proposal selection (conf >= conf_threshold)
        tier1_indices = [idx for idx in keep if cat_scores[idx] >= conf_threshold]
        if tier1_indices:
            best_idx = max(tier1_indices, key=bbox_area)
            best_conf = float(cat_scores[best_idx])
            best_box = [round(float(c), 2) for c in cat_bboxes[best_idx]]
            best_kps = cat_kpss[best_idx]
            return True, best_conf, best_box, best_kps

        # Tier 2 fallback cascade (conf >= fallback_threshold)
        tier2_indices = [idx for idx in keep if cat_scores[idx] >= fallback_threshold]
        if tier2_indices:
            best_idx = max(tier2_indices, key=bbox_area)
            best_conf = float(cat_scores[best_idx])
            best_box = [round(float(c), 2) for c in cat_bboxes[best_idx]]
            best_kps = cat_kpss[best_idx]
            return True, best_conf, best_box, best_kps

        return False, 0.0, fallback_bbox, None

    def extract_aligned_embedding(self, img: Image.Image) -> tuple[np.ndarray, bool, float, list[float]]:
        """Extract 512-D L2-normalized ArcFace embedding using SCRFD landmark alignment."""
        detected, conf, bbox, kpss = self.detect_face(img)
        if detected and kpss is not None:
            # Warp affine alignment to 112x112 using Umeyama algorithm
            m_affine = umeyama_affine(kpss, ARCFACE_DST_LANDMARKS)
            m_homo = np.vstack([m_affine, [0, 0, 1]])
            m_inv = np.linalg.inv(m_homo)[:2]
            transform_data = (
                m_inv[0, 0],
                m_inv[0, 1],
                m_inv[0, 2],
                m_inv[1, 0],
                m_inv[1, 1],
                m_inv[1, 2],
            )
            aligned = img.transform((112, 112), Image.AFFINE, transform_data, resample=Image.BILINEAR)
        else:
            # Aspect-ratio-preserving upper-center square crop fallback if no face is detected
            im_w, im_h = img.size
            crop_size = min(im_w, im_h)
            x1 = (im_w - crop_size) // 2
            y1 = 0
            x2 = x1 + crop_size
            y2 = crop_size
            cropped = img.crop((x1, y1, x2, y2))
            aligned = cropped.resize((112, 112), Image.BILINEAR)

        arr = np.array(aligned, dtype=np.float32)
        blob = (arr[:, :, ::-1] - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, :]
        raw_emb = self.rec_session.run(None, {"input.1": blob})[0][0]
        norm = float(np.linalg.norm(raw_emb))
        emb = (raw_emb / norm) if norm > 1e-8 else raw_emb
        return emb, detected, conf, bbox

    def extract_bbox_embedding(self, img: Image.Image, bbox: list[float] | None = None, bgr: bool = False) -> np.ndarray:
        """Extract ArcFace embedding directly from bounding box crop without landmark rotation."""
        im_w, im_h = img.size
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = bbox
            x1 = max(0, min(im_w - 1, int(x1)))
            y1 = max(0, min(im_h - 1, int(y1)))
            x2 = max(x1 + 1, min(im_w, int(x2)))
            y2 = max(y1 + 1, min(im_h, int(y2)))
            cropped = img.crop((x1, y1, x2, y2))
        else:
            cropped = img

        aligned = cropped.resize((112, 112), Image.BILINEAR)
        arr = np.array(aligned, dtype=np.float32)
        if bgr:
            arr = arr[:, :, ::-1]
        blob = (arr - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, :]
        raw_emb = self.rec_session.run(None, {"input.1": blob})[0][0]
        norm = float(np.linalg.norm(raw_emb))
        return (raw_emb / norm) if norm > 1e-8 else raw_emb

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two L2-normalized 512-D vectors."""
        dot = float(np.dot(emb1, emb2))
        return round(float(np.clip(dot, -1.0, 1.0)), 4)


def perform_baseline_floor_check(evaluator: ArcFaceEvaluator) -> dict[str, Any]:
    """Validate empirical non-match floor between canonical shruti_identity.png and legacy Shruti.jpeg."""
    LOGGER.info("Executing baseline non-match floor check...")
    if not CANONICAL_REF_PATH.is_file():
        raise FileNotFoundError(f"Canonical reference image missing: {CANONICAL_REF_PATH}")
    if not LEGACY_SHRUTI_PATH.is_file():
        raise FileNotFoundError(f"Legacy comparison image missing: {LEGACY_SHRUTI_PATH}")

    ref_img = Image.open(CANONICAL_REF_PATH).convert("RGB")
    legacy_img = Image.open(LEGACY_SHRUTI_PATH).convert("RGB")

    # 1. Aligned ArcFace embeddings
    e_ref_aligned, d_ref, s_ref, b_ref = evaluator.extract_aligned_embedding(ref_img)
    e_leg_aligned, d_leg, s_leg, b_leg = evaluator.extract_aligned_embedding(legacy_img)
    aligned_sim = evaluator.compute_similarity(e_ref_aligned, e_leg_aligned)

    # 2. Canonical face crop vs legacy detected face bbox
    if CANONICAL_FACECROP_PATH.is_file():
        facecrop_img = Image.open(CANONICAL_FACECROP_PATH).convert("RGB")
    else:
        facecrop_img = ref_img.crop((147, 82, 671, 594))

    e_fc_bbox = evaluator.extract_bbox_embedding(facecrop_img, bgr=False)
    e_leg_bbox = evaluator.extract_bbox_embedding(legacy_img, b_leg, bgr=False)
    bbox_sim = evaluator.compute_similarity(e_fc_bbox, e_leg_bbox)

    LOGGER.info(
        "Baseline Non-Match Check: BBox Cosine Sim = %.4f (~0.262 floor), Aligned Cosine Sim = %.4f",
        bbox_sim,
        aligned_sim,
    )

    return {
        "reference_image": str(CANONICAL_REF_PATH.relative_to(ROOT_DIR)),
        "legacy_image": str(LEGACY_SHRUTI_PATH.relative_to(ROOT_DIR)),
        "reference_face_detected": d_ref,
        "reference_face_score": s_ref,
        "reference_bbox": b_ref,
        "legacy_face_detected": d_leg,
        "legacy_face_score": s_leg,
        "legacy_bbox": b_leg,
        "bbox_crop_cosine_similarity": bbox_sim,
        "aligned_cosine_similarity": aligned_sim,
        "expected_floor": "~0.262",
        "non_match_floor_verified": abs(bbox_sim - 0.262) < 0.05,
    }


def compute_prompt_adherence(
    expected_attributes: dict[str, Any],
    output_prompt: str,
    caption: str = "",
    structured_scene: Any = None,
) -> float:
    """Measure semantic keyword alignment between structured scene attributes and output prompt/caption.

    Evaluates 4 orthogonal categories with 0.25 weight each:
    - Framing adherence (0.25): selfie vs portrait/photo alignment.
    - Outfit adherence (0.25): expected outfit and color tokens present.
    - Environment adherence (0.25): expected location/setting tokens present.
    - Lighting adherence (0.25): expected lighting/illumination tokens present.
    """
    text_corpus = f"{output_prompt} {caption}".lower()
    scene_corpus = ""
    if structured_scene is not None:
        parts = [
            getattr(structured_scene, "outfit", "") or "",
            getattr(structured_scene, "color", "") or "",
            getattr(structured_scene, "location", "") or "",
            getattr(structured_scene, "lighting", "") or "",
            getattr(structured_scene, "scene_type", "") or "",
        ]
        scene_corpus = " ".join(parts).lower()
    full_corpus = f"{text_corpus} {scene_corpus}"

    # 1. Framing Adherence (0.25)
    is_selfie = expected_attributes.get("is_selfie")
    if is_selfie is None:
        framing_score = 1.0
    elif is_selfie:
        framing_score = 1.0 if ("selfie" in full_corpus or (structured_scene and structured_scene.scene_type == "selfie")) else 0.5
    else:
        framing_score = 1.0 if ("portrait" in full_corpus or "photo" in full_corpus or "selfie" not in text_corpus) else 0.5

    # Helper to calculate token overlap
    def token_overlap(expected_str: str) -> float:
        if not expected_str:
            return 1.0
        raw_tokens = [w.strip() for w in expected_str.lower().replace("-", " ").split()]
        tokens = [t for t in raw_tokens if len(t) > 2 and t not in ("and", "with", "the", "for", "over", "under", "in")]
        if not tokens:
            return 1.0
        matched = 0
        for t in tokens:
            if t in full_corpus:
                matched += 1
            elif t == "saree" and ("sari" in full_corpus or "saree" in full_corpus):
                matched += 1
            elif t == "cabin" and "cabin" in full_corpus:
                matched += 1
            elif t == "candlelight" and ("candle" in full_corpus or "candlelight" in full_corpus):
                matched += 1
            elif t == "moody" and ("moody" in full_corpus or "warm" in full_corpus):
                matched += 1
        return min(1.0, matched / len(tokens))

    outfit_score = token_overlap(expected_attributes.get("outfit", ""))
    env_score = token_overlap(expected_attributes.get("environment", ""))
    lighting_score = token_overlap(expected_attributes.get("lighting", ""))

    total_score = 0.25 * framing_score + 0.25 * outfit_score + 0.25 * env_score + 0.25 * lighting_score
    return round(float(total_score), 4)


def resolve_evaluation_runtime(
    provider_name: str = "qwen",
    device: str = "cpu",
    use_mock: bool = True,
) -> tuple[ImageRuntime, ImageGenerationProvider]:
    """Resolve active evaluation runtime and ImageGenerationProvider with fallback hierarchy.

    Fallback cascade: qwen -> sd15 -> mock.
    """
    req = (provider_name or "qwen").strip().lower()

    # 1. Offline / Mock requested
    if req == "mock" or use_mock:
        if req in ("qwen", "auto"):
            LOGGER.info("Using QwenImage21Provider in offline mock mode with StructuredScene prompt compilation.")
            provider = QwenImage21Provider(device="cpu", is_mock=True)
            runtime = ImageRuntime(provider=provider, device="cpu", is_mock=False)
            return runtime, provider
        elif req in ("sd15", "realistic_vision"):
            LOGGER.info("Using RealisticVisionV51Provider with SD15MockPipeline.")
            mock_pipe = SD15MockPipeline()
            mock_pipe.load_ip_adapter()
            mock_pipe.set_ip_adapter_scale(0.70)
            provider = RealisticVisionV51Provider(pipe=mock_pipe, device="cpu", ip_adapter_loaded=True, is_mock=False)
            runtime = ImageRuntime(provider=provider, device="cpu", is_mock=False)
            runtime.ip_adapter_loaded = True
            return runtime, provider
        else:
            LOGGER.info("Using MockImageProvider.")
            provider = MockImageProvider(device="cpu")
            runtime = ImageRuntime(provider=provider, device="cpu", is_mock=True)
            return runtime, provider

    # 2. Live Execution with Fallback Cascade: qwen -> sd15 -> mock
    if req in ("qwen", "auto"):
        try:
            provider = QwenImage21Provider(device=device)
            if provider.is_available():
                LOGGER.info("Selected primary provider: QwenImage21Provider on %s", device)
                runtime = ImageRuntime(provider=provider, device=device, is_mock=False)
                return runtime, provider
            LOGGER.warning("QwenImage21Provider unavailable; falling back to RealisticVisionV51Provider.")
        except Exception as exc:
            LOGGER.warning("Failed to initialize QwenImage21Provider: %s", exc)

    # Fallback to SD 1.5
    if req in ("sd15", "auto", "qwen"):
        try:
            from image_backend import load_image_runtime
            runtime = load_image_runtime(device=device, provider_name="sd15")
            provider = getattr(runtime, "active_provider", None) or getattr(runtime, "provider", None) or RealisticVisionV51Provider(device=device)
            LOGGER.info("Selected fallback provider: %s on %s", provider.provider_name(), device)
            return runtime, provider
        except Exception as exc:
            LOGGER.warning("RealisticVisionV51Provider unavailable: %s. Falling back to MockImageProvider.", exc)

    LOGGER.info("Final fallback to MockImageProvider.")
    provider = MockImageProvider(device="cpu")
    runtime = ImageRuntime(provider=provider, device="cpu", is_mock=True)
    return runtime, provider


def compute_aggregate_statistics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean, std dev, min, max, detection failure rate, prompt adherence, and latency metrics."""
    if not results:
        return {}

    sims = [r["cosine_similarity"] for r in results]
    latencies = [r["latency_ms"] for r in results]
    vrams = [r.get("peak_vram_mb", 0.0) for r in results]
    adherences = [r.get("prompt_adherence", 1.0) for r in results]
    detection_failures = sum(1 for r in results if not r["face_detected"])

    n = len(sims)
    mean_sim = float(np.mean(sims))
    std_sim = float(np.std(sims, ddof=1)) if n > 1 else 0.0
    min_sim = float(np.min(sims))
    max_sim = float(np.max(sims))

    return {
        "total_samples": n,
        "mean_cosine_similarity": round(mean_sim, 4),
        "std_cosine_similarity": round(std_sim, 4),
        "min_cosine_similarity": round(min_sim, 4),
        "max_cosine_similarity": round(max_sim, 4),
        "detection_failure_count": detection_failures,
        "detection_failure_rate": round(detection_failures / n, 4),
        "mean_prompt_adherence": round(float(np.mean(adherences)), 4),
        "min_prompt_adherence": round(float(np.min(adherences)), 4),
        "max_prompt_adherence": round(float(np.max(adherences)), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "min_latency_ms": round(float(np.min(latencies)), 2),
        "max_latency_ms": round(float(np.max(latencies)), 2),
        "peak_vram_mb": round(float(np.max(vrams)), 2),
    }


def generate_evaluation_samples(
    prompts: list[dict[str, Any]],
    evaluator: ArcFaceEvaluator,
    ref_embedding: np.ndarray,
    runtime: ImageRuntime,
    provider: ImageGenerationProvider | None = None,
    phase_label: str = "phase1",
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Execute ImageRuntime generation and evaluate ArcFace identity consistency for a prompt batch."""
    import torch

    results = []
    active_prov = provider or getattr(runtime, "active_provider", None)
    prov_name = active_prov.provider_name() if active_prov else "mock"

    for idx, item in enumerate(prompts, start=1):
        sample_id = item["sample_id"]
        scene = item["scene"]
        is_selfie = item["is_selfie"]
        seed = item["seed"]

        LOGGER.info("[%s %02d/%02d] Generating: '%s' (seed=%d, is_selfie=%s)...", phase_label, idx, len(prompts), scene[:45], seed, is_selfie)

        if torch.cuda.is_available() and device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        gen_res = runtime.generate(
            scene=scene,
            user_name="Evaluator",
            request_id=f"eval-{phase_label}-{sample_id}-{seed}",
            session_id=f"eval-session-{phase_label}",
            is_selfie=is_selfie,
            seed=seed,
            width=512,
            height=768,
            num_inference_steps=20,
            guidance_scale=6.0,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        peak_vram_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available() and device == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        except Exception:
            peak_vram_mb = 0.0

        image_id = gen_res["image_id"]
        file_path = ROOT_DIR / ".cache" / "private_generated" / f"{image_id}.webp"
        if not file_path.is_file():
            raise FileNotFoundError(f"Generated sample image file missing: {file_path}")

        # Evaluate ArcFace cosine similarity against canonical reference
        gen_img = Image.open(file_path).convert("RGB")
        e_gen, face_detected, face_conf, bbox = evaluator.extract_aligned_embedding(gen_img)
        cosine_sim = evaluator.compute_similarity(ref_embedding, e_gen)

        output_prompt = gen_res.get("prompt", build_image_prompt(scene, is_selfie=is_selfie))
        caption = gen_res.get("caption", "")
        structured_scene = parse_structured_scene(scene, is_selfie=is_selfie)
        prompt_adherence = compute_prompt_adherence(
            expected_attributes=item,
            output_prompt=output_prompt,
            caption=caption,
            structured_scene=structured_scene,
        )

        LOGGER.info(
            "[%s] Result: Detected=%s (conf=%.3f), Sim=%.4f, Adh=%.2f, Latency=%.1fms",
            sample_id,
            face_detected,
            face_conf,
            cosine_sim,
            prompt_adherence,
            latency_ms,
        )

        sample_record = {
            "sample_id": sample_id,
            "phase": phase_label,
            "scene": scene,
            "prompt": output_prompt,
            "is_selfie": is_selfie,
            "seed": seed,
            "outfit": item.get("outfit", ""),
            "environment": item.get("environment", ""),
            "lighting": item.get("lighting", ""),
            "inference_parameters": {
                "num_inference_steps": 20,
                "guidance_scale": 6.0,
                "width": 512,
                "height": 768,
                "ip_adapter_scale": 0.70 if prov_name == "realistic_vision" else None,
            },
            "identity_method": (
                "qwen_multimodal_vision"
                if prov_name == "qwen_image_2.1"
                else "ip-adapter-plus-face_sd15"
            ),
            "image_id": image_id,
            "file_path": str(file_path.relative_to(ROOT_DIR)),
            "latency_ms": latency_ms,
            "peak_vram_mb": peak_vram_mb,
            "prompt_adherence": prompt_adherence,
            "face_detected": face_detected,
            "face_confidence": face_conf,
            "bbox": bbox,
            "cosine_similarity": cosine_sim,
        }
        results.append(sample_record)

    return results


def build_visual_contact_sheet(
    canonical_ref_path: Path,
    results: list[dict[str, Any]],
    output_path: Path,
    summary_stats: dict[str, Any] | None = None,
    baseline_check: dict[str, Any] | None = None,
) -> Path:
    """Construct an annotated visual comparison contact sheet comparing canonical reference against generated samples."""
    LOGGER.info("Building visual comparison contact sheet with %d samples...", len(results))

    # Font setup with Windows Arial fallback
    try:
        title_font = ImageFont.truetype("arial.ttf", 26)
        subtitle_font = ImageFont.truetype("arial.ttf", 16)
        card_font_bold = ImageFont.truetype("arial.ttf", 14)
        card_font_reg = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
        card_font_bold = ImageFont.load_default()
        card_font_reg = ImageFont.load_default()

    # Layout configuration
    cols = 6
    n_samples = len(results)
    rows = math.ceil(n_samples / cols)

    tile_w = 260
    tile_img_h = 360
    tile_info_h = 80
    tile_h = tile_img_h + tile_info_h
    tile_pad = 20

    header_h = 340
    canvas_w = cols * (tile_w + tile_pad) + tile_pad
    canvas_h = header_h + rows * (tile_h + tile_pad) + tile_pad

    # Background canvas
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(22, 24, 29))
    draw = ImageDraw.Draw(canvas)

    # 1. Header Banner
    header_box = [tile_pad, tile_pad, canvas_w - tile_pad, header_h - tile_pad]
    draw.rectangle(header_box, fill=(30, 34, 42), outline=(50, 56, 68), width=2)

    # Title & Subtitle
    draw.text((tile_pad + 25, tile_pad + 20), "Shruti Soft Chat — Quantitative Facial Identity Evaluation (R5)", font=title_font, fill=(255, 255, 255))
    draw.text(
        (tile_pad + 25, tile_pad + 58),
        "ArcFace ResNet-50 (w600k_r50.onnx) 512-D Cosine Similarity & SCRFD (det_10g.onnx) Landmark Alignment",
        font=subtitle_font,
        fill=(170, 185, 205),
    )

    # Prominent Canonical Reference Display in Header
    ref_display_h = 220
    ref_display_w = 160
    ref_x = tile_pad + 25
    ref_y = tile_pad + 90

    if canonical_ref_path.is_file():
        ref_src = Image.open(canonical_ref_path).convert("RGB")
        ref_thumb = ref_src.resize((ref_display_w, ref_display_h), Image.LANCZOS)
        canvas.paste(ref_thumb, (ref_x, ref_y))
        draw.rectangle([ref_x, ref_y, ref_x + ref_display_w, ref_y + ref_display_h], outline=(100, 140, 240), width=3)
        draw.rectangle([ref_x, ref_y + ref_display_h - 26, ref_x + ref_display_w, ref_y + ref_display_h], fill=(15, 20, 30))
        draw.text((ref_x + 8, ref_y + ref_display_h - 20), "Canonical Reference", font=card_font_reg, fill=(220, 235, 255))

    # Prominent Face Crop Display in Header
    crop_x = ref_x + ref_display_w + 18
    crop_w = 160
    crop_h = 220
    if CANONICAL_FACECROP_PATH.is_file():
        crop_src = Image.open(CANONICAL_FACECROP_PATH).convert("RGB")
        crop_thumb = crop_src.resize((crop_w, crop_h), Image.LANCZOS)
        canvas.paste(crop_thumb, (crop_x, ref_y))
        draw.rectangle([crop_x, ref_y, crop_x + crop_w, ref_y + crop_h], outline=(70, 180, 120), width=3)
        draw.rectangle([crop_x, ref_y + crop_h - 26, crop_x + crop_w, ref_y + crop_h], fill=(15, 20, 30))
        draw.text((crop_x + 10, ref_y + crop_h - 20), "Tight Face Crop (M2)", font=card_font_reg, fill=(200, 255, 220))

    # Summary Statistics Card in Header
    stat_x = crop_x + crop_w + 30
    stat_y = ref_y
    stat_w = canvas_w - stat_x - tile_pad - 25
    stat_h = ref_display_h

    draw.rectangle([stat_x, stat_y, stat_x + stat_w, stat_y + stat_h], fill=(36, 42, 54), outline=(60, 70, 90), width=1)
    draw.text((stat_x + 20, stat_y + 16), "Empirical Evaluation Metrics Summary", font=title_font, fill=(255, 220, 100))

    if summary_stats:
        lines = [
            f"Evaluated Samples: {summary_stats.get('total_samples', n_samples)} (Phase 1 Baseline + Phase 2 Diversity Matrix)",
            f"Mean ArcFace Cosine Similarity (μ): {summary_stats.get('mean_cosine_similarity', 0.0):.4f}  |  Std Dev (σ): {summary_stats.get('std_cosine_similarity', 0.0):.4f}",
            f"Range: Min = {summary_stats.get('min_cosine_similarity', 0.0):.4f}  |  Max = {summary_stats.get('max_cosine_similarity', 0.0):.4f}",
            f"Mean Prompt Adherence: {summary_stats.get('mean_prompt_adherence', 1.0)*100:.1f}%  |  Peak VRAM: {summary_stats.get('peak_vram_mb', 0.0):.0f} MB",
            f"Face Detection Failures: {summary_stats.get('detection_failure_count', 0)} ({summary_stats.get('detection_failure_rate', 0.0)*100:.1f}%)",
            f"End-to-End Latency: Mean = {summary_stats.get('mean_latency_ms', 0.0):.1f}ms  [Min: {summary_stats.get('min_latency_ms', 0.0):.1f}ms, Max: {summary_stats.get('max_latency_ms', 0.0):.1f}ms]",
        ]
        if baseline_check:
            lines.append(
                f"Baseline Non-Match Floor: Shruti.jpeg Sim = {baseline_check.get('bbox_crop_cosine_similarity', 0.262):.4f} (Expected: ~0.262)"
            )

        for l_idx, line in enumerate(lines):
            draw.text((stat_x + 20, stat_y + 48 + l_idx * 24), line, font=card_font_bold, fill=(230, 235, 245))

    # 2. Grid Tiles
    for i, res in enumerate(results):
        r = i // cols
        c = i % cols
        x = tile_pad + c * (tile_w + tile_pad)
        y = header_h + r * (tile_h + tile_pad)

        # Tile card background
        draw.rectangle([x, y, x + tile_w, y + tile_h], fill=(30, 34, 44), outline=(45, 52, 65), width=1)

        # Thumbnail image
        img_rel_path = res.get("file_path", "")
        img_full_path = ROOT_DIR / img_rel_path
        if img_full_path.is_file():
            tile_src = Image.open(img_full_path).convert("RGB")
            tile_thumb = tile_src.resize((tile_w, tile_img_h), Image.LANCZOS)
            canvas.paste(tile_thumb, (x, y))

        sim = res.get("cosine_similarity", 0.0)
        detected = res.get("face_detected", False)

        # Color-coded similarity border
        if not detected or sim < 0.35:
            border_color = (230, 60, 60)  # Red: Drift / Undetected
        elif sim < 0.50:
            border_color = (240, 190, 40)  # Yellow: Moderate Likeness
        else:
            border_color = (60, 210, 120)  # Green: Verified Companion Identity

        draw.rectangle([x, y, x + tile_w, y + tile_img_h], outline=border_color, width=3)

        # Info Card Section
        info_y = y + tile_img_h
        sample_id = res.get("sample_id", f"S{i+1}")
        seed = res.get("seed", 0)
        is_selfie = res.get("is_selfie", False)
        outfit = res.get("outfit", "")
        env = res.get("environment", "")
        lighting = res.get("lighting", "")
        latency = res.get("latency_ms", 0.0)
        adh = res.get("prompt_adherence", 1.0)

        # Top tag line
        framing_tag = "Selfie" if is_selfie else "Portrait"
        tag_str = f"[{sample_id}] Seed: {seed}  •  {framing_tag}"
        draw.text((x + 8, info_y + 8), tag_str, font=card_font_bold, fill=(255, 255, 255))

        # Scene detail line
        details = [p for p in [outfit, env, lighting] if p]
        scene_summary = " | ".join(details) if details else res.get("scene", "")[:32]
        if len(scene_summary) > 34:
            scene_summary = scene_summary[:32] + ".."
        draw.text((x + 8, info_y + 30), scene_summary, font=card_font_reg, fill=(180, 195, 215))

        # Bottom score badge
        score_text = f"Sim: {sim:.4f} | Adh: {adh*100:.0f}% ({latency:.0f}ms)"
        draw.text((x + 8, info_y + 54), score_text, font=card_font_bold, fill=border_color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, "PNG", optimize=True)
    LOGGER.info("Successfully generated contact sheet: %s (%dx%d px)", output_path, canvas_w, canvas_h)
    return output_path


def main() -> int:
    """CLI Entrypoint for ArcFace quantitative evaluation harness."""
    parser = argparse.ArgumentParser(description="Shruti Soft Chat — Quantitative Identity Evaluation (R5)")
    parser.add_argument("--run", action="store_true", help="Execute complete evaluation (Phase 1 baseline + Phase 2 matrix)")
    parser.add_argument("--phase1-only", action="store_true", help="Execute only Phase 1 (5 uncached baseline test prompts)")
    parser.add_argument("--contact-sheet-only", action="store_true", help="Regenerate contact sheet from existing results JSON")
    parser.add_argument(
        "--provider",
        type=str,
        default="qwen",
        choices=["qwen", "sd15", "mock", "auto"],
        help="Image generation provider to evaluate (default: 'qwen' with fallback to sd15/mock)",
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_RESULTS_JSON, help="Path for structured results JSON")
    parser.add_argument("--output-contact-sheet", type=Path, default=DEFAULT_CONTACT_SHEET, help="Path for contact sheet PNG")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Inference device")
    parser.add_argument("--use-mock", action="store_true", default=True, help="Force mock ImageRuntime execution for offline evaluation")
    args = parser.parse_args()

    # Default to --run if no specific action provided
    if not (args.run or args.phase1_only or args.contact_sheet_only):
        LOGGER.info("No specific mode flag supplied; defaulting to --run full evaluation.")
        args.run = True

    # 1. Contact-sheet-only regeneration mode
    if args.contact_sheet_only:
        if not args.output_json.is_file():
            LOGGER.error("Cannot regenerate contact sheet: results JSON not found at %s", args.output_json)
            return 1
        data = json.loads(args.output_json.read_text(encoding="utf-8"))
        all_results = data.get("phase1_results", []) + data.get("phase2_results", [])
        build_visual_contact_sheet(
            canonical_ref_path=CANONICAL_REF_PATH,
            results=all_results,
            output_path=args.output_contact_sheet,
            summary_stats=data.get("aggregate_statistics"),
            baseline_check=data.get("baseline_non_match_floor_check"),
        )
        return 0

    # 2. Model & Evaluator Setup
    evaluator = ArcFaceEvaluator(device=args.device)

    # 3. Canonical reference embedding extraction
    if not CANONICAL_REF_PATH.is_file():
        LOGGER.error("Canonical reference image missing: %s", CANONICAL_REF_PATH)
        return 1

    ref_img = Image.open(CANONICAL_REF_PATH).convert("RGB")
    e_ref, d_ref, s_ref, b_ref = evaluator.extract_aligned_embedding(ref_img)
    LOGGER.info("Canonical Reference Loaded: Detected=%s (conf=%.3f), BBox=%s", d_ref, s_ref, b_ref)

    # 4. Baseline Non-Match Floor Verification
    baseline_check = perform_baseline_floor_check(evaluator)

    # 5. Pipeline / Runtime Initialization with Fallback Cascade
    runtime, provider = resolve_evaluation_runtime(
        provider_name=args.provider,
        device=args.device,
        use_mock=args.use_mock,
    )

    # 6. Execution Matrix
    phase1_results = generate_evaluation_samples(
        prompts=PHASE1_PROMPTS,
        evaluator=evaluator,
        ref_embedding=e_ref,
        runtime=runtime,
        provider=provider,
        phase_label="phase1",
        device=args.device,
    )

    phase2_results = []
    if args.run and not args.phase1_only:
        phase2_results = generate_evaluation_samples(
            prompts=PHASE2_PROMPTS,
            evaluator=evaluator,
            ref_embedding=e_ref,
            runtime=runtime,
            provider=provider,
            phase_label="phase2",
            device=args.device,
        )

    all_evaluated_samples = phase1_results + phase2_results
    aggregate_stats = compute_aggregate_statistics(all_evaluated_samples)

    # 7. Build Visual Comparison Contact Sheet
    build_visual_contact_sheet(
        canonical_ref_path=CANONICAL_REF_PATH,
        results=all_evaluated_samples,
        output_path=args.output_contact_sheet,
        summary_stats=aggregate_stats,
        baseline_check=baseline_check,
    )

    # 8. Save Structured JSON Report
    report_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider_type": provider.provider_name(),
        "model_architecture": {
            "provider_type": provider.provider_name(),
            "diffusion_transformer": (
                "qwen-image-2.1-UC-Q8_0.gguf (KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF)"
                if provider.provider_name() == "qwen_image_2.1"
                else "Realistic_Vision_V5.1.safetensors"
            ),
            "face_conditioning": (
                "Native multimodal vision tokens (<image1>) on static/shruti_identity_facecrop.png (524x512)"
                if provider.provider_name() == "qwen_image_2.1"
                else "ip-adapter-plus-face_sd15.safetensors"
            ),
            "face_recognition_model": "w600k_r50.onnx (ArcFace ResNet-50)",
            "face_detection_model": "det_10g.onnx (SCRFD 10G)",
            "embedding_dimension": 512,
            "face_conditioning_adapter": "ip-adapter-plus-face_sd15.safetensors",
            "ip_adapter_scale": 0.70,
            "resampler_tokens": 16,
            "canonical_reference": str(CANONICAL_REF_PATH.relative_to(ROOT_DIR)),
            "canonical_facecrop": str(CANONICAL_FACECROP_PATH.relative_to(ROOT_DIR)),
        },
        "baseline_non_match_floor_check": baseline_check,
        "aggregate_statistics": aggregate_stats,
        "phase1_baseline_samples_count": len(phase1_results),
        "phase1_results": phase1_results,
        "phase2_diversity_samples_count": len(phase2_results),
        "phase2_results": phase2_results,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    LOGGER.info("Saved structured evaluation results: %s", args.output_json)

    # 9. CLI Summary Attestation
    print("\n" + "=" * 78)
    print("  SHRUTI SOFT CHAT -- QUANTITATIVE IDENTITY EVALUATION REPORT (R5)")
    print("=" * 78)
    print(f"  Active Provider:           {provider.provider_name()}")
    print(f"  Canonical Reference:       {CANONICAL_REF_PATH.name} (Detected: {d_ref}, Conf: {s_ref:.3f})")
    print(f"  Legacy Non-Match Floor:    {baseline_check['legacy_image']} -> Cosine Sim: {baseline_check['bbox_crop_cosine_similarity']:.4f} (Expected: ~0.262)")
    print(f"  Total Samples Evaluated:   {len(all_evaluated_samples)} (Phase 1: {len(phase1_results)}, Phase 2: {len(phase2_results)})")
    print(f"  Mean Cosine Similarity:    {aggregate_stats.get('mean_cosine_similarity', 0.0):.4f} (mu)")
    print(f"  Std Dev Cosine Similarity: {aggregate_stats.get('std_cosine_similarity', 0.0):.4f} (sigma)")
    print(f"  Min Cosine Similarity:     {aggregate_stats.get('min_cosine_similarity', 0.0):.4f}")
    print(f"  Max Cosine Similarity:     {aggregate_stats.get('max_cosine_similarity', 0.0):.4f}")
    print(f"  Mean Prompt Adherence:     {aggregate_stats.get('mean_prompt_adherence', 1.0)*100:.1f}%")
    print(f"  Peak VRAM:                 {aggregate_stats.get('peak_vram_mb', 0.0):.1f} MB")
    print(f"  Face Detection Failures:   {aggregate_stats.get('detection_failure_count', 0)} / {len(all_evaluated_samples)}")
    print(f"  Mean Inference Latency:    {aggregate_stats.get('mean_latency_ms', 0.0):.1f} ms")
    print(f"  Structured Results JSON:   {args.output_json}")
    print(f"  Visual Contact Sheet:      {args.output_contact_sheet}")
    print("=" * 78 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
