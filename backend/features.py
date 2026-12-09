"""MediaPipe Tasks FaceLandmarker wrapper and gaze feature extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from backend.config import DEFAULT_BLINK_THRESHOLD, FACE_LANDMARKER_PATH
from backend.model_loader import ensure_face_landmarker_model

# MediaPipe 478-landmark indices for left & right eyes and 5-point iris clusters.
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263
LEFT_EYE_UPPER = 386
LEFT_EYE_LOWER = 374
LEFT_IRIS_CENTER = 473
LEFT_IRIS_INDICES: tuple[int, ...] = (473, 474, 475, 476, 477)

RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33
RIGHT_EYE_UPPER = 159
RIGHT_EYE_LOWER = 145
RIGHT_IRIS_CENTER = 468
RIGHT_IRIS_INDICES: tuple[int, ...] = (468, 469, 470, 471, 472)

EYE_LOOK_BLENDSHAPE_NAMES: tuple[str, ...] = (
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
)

# Compact high-SNR 11D feature vector:
#   [0:5]  Eye-in-head gaze features (binocular averaged)
#   [5:11] 6-DoF head pose & position (yaw, pitch, roll, face_cx, face_cy, face_iod)
GAZE_FEATURE_COUNT = 5
HEAD_FEATURE_COUNT = 6

FEATURE_NAMES: tuple[str, ...] = (
    "avg_iris_x",
    "avg_iris_y_eyelid",
    "avg_iris_y_corner",
    "avg_look_h",
    "avg_look_v",
    "head_yaw",
    "head_pitch",
    "head_roll",
    "face_cx",
    "face_cy",
    "face_iod",
)

# Physically-grounded minimum feature scales so StandardScaler never amplifies
# near-constant micro-jitter on axes that didn't vary during calibration.
FEATURE_MIN_SCALES = np.array(
    [
        0.03,   # avg_iris_x (eye widths)
        0.04,   # avg_iris_y_eyelid
        0.025,  # avg_iris_y_corner (eye widths)
        0.08,   # avg_look_h (blendshape diff)
        0.08,   # avg_look_v (blendshape diff)
        0.12,   # head_yaw (~7 deg in rad)
        0.12,   # head_pitch (~7 deg in rad)
        0.12,   # head_roll (~7 deg in rad)
        0.08,   # face_cx (normalized image width)
        0.08,   # face_cy (normalized image height)
        0.04,   # face_iod (inter-ocular distance / depth proxy)
    ],
    dtype=np.float64,
)

FEATURE_DIM = len(FEATURE_NAMES)  # 11 features


@dataclass
class FrameFeatures:
    """Extracted gaze, head-pose, and blink features for a single frame."""

    face_detected: bool
    feature_vector: Optional[np.ndarray] = None
    blink_left: float = 0.0
    blink_right: float = 0.0
    is_blinking: bool = False
    head_pose: Optional[tuple[float, float, float]] = None  # (yaw, pitch, roll) rad
    iris_centers: Optional[tuple[tuple[float, float], tuple[float, float]]] = None


def extract_head_pose(transform_matrix: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw, pitch, roll) in radians from a 4x4 facial transform matrix.

    Uses the Y-X-Z intrinsic rotation decomposition ``R = R_y(yaw) R_x(pitch) R_z(roll)``,
    which is smooth and free of gimbal lock around frontal faces (pitch ~ 0).
    """
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transformation matrix, got {mat.shape}")

    rot = mat[:3, :3]
    # Orthonormalize slightly noisy rotation matrices via SVD for stability
    u, _, vt = np.linalg.svd(rot)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt

    pitch = math.atan2(-rot[1, 2], math.hypot(rot[1, 0], rot[1, 1]))
    yaw = math.atan2(rot[0, 2], rot[2, 2])
    roll = math.atan2(rot[1, 0], rot[1, 1])
    return (yaw, pitch, roll)


def _landmark_xy(landmark: Any, aspect_ratio: float = 1.0) -> np.ndarray:
    """Return isotropic 2D coordinates by scaling normalized x by width/height."""
    return np.array(
        [float(landmark.x) * aspect_ratio, float(landmark.y)],
        dtype=np.float64,
    )


def _iris_centroid_xy(
    landmarks: Sequence[Any],
    iris_indices: Sequence[int],
    aspect_ratio: float = 1.0,
) -> np.ndarray:
    """Average the iris center and 4 contour landmarks for lower-jitter localization."""
    pts = [_landmark_xy(landmarks[idx], aspect_ratio) for idx in iris_indices]
    return np.mean(pts, axis=0)


def extract_eye_iris_features(
    landmarks: Sequence[Any],
    inner_idx: int,
    outer_idx: int,
    upper_idx: int,
    lower_idx: int,
    iris_idx: int | Sequence[int],
    aspect_ratio: float = 1.0,
) -> tuple[float, float, float]:
    """Compute aspect-ratio-corrected, roll-invariant normalized iris position.

    The horizontal axis ``u_axis`` is always oriented left-to-right in image space
    (positive image-x), so left and right eyes share the exact same horizontal
    and vertical sign conventions and can be cleanly averaged binocularly.

    Returns:
        - ``iris_x``: horizontal offset from the eye corner midpoint along the
          left->right eye axis, normalized by eye width.
        - ``iris_y_eyelid``: vertical offset from the eyelid midpoint along the
          eye-perpendicular axis, normalized by eyelid opening height.
        - ``iris_y_corner``: vertical offset from the rigid corner midpoint along
          the eye-perpendicular axis, normalized by eye width (robust to eyelid droop).
    """
    inner = _landmark_xy(landmarks[inner_idx], aspect_ratio)
    outer = _landmark_xy(landmarks[outer_idx], aspect_ratio)
    upper = _landmark_xy(landmarks[upper_idx], aspect_ratio)
    lower = _landmark_xy(landmarks[lower_idx], aspect_ratio)

    if isinstance(iris_idx, int):
        iris = _landmark_xy(landmarks[iris_idx], aspect_ratio)
    else:
        iris = _iris_centroid_xy(landmarks, iris_idx, aspect_ratio)

    axis_vec = inner - outer
    eye_width = float(np.linalg.norm(axis_vec))
    if eye_width < 1e-6:
        return (0.0, 0.0, 0.0)

    # Orient u_axis consistently left->right (+x in image coordinates) for both eyes.
    u_axis = axis_vec / eye_width
    if u_axis[0] < 0.0:
        u_axis = -u_axis

    # Perpendicular vector aligned consistently with image-downward direction
    # (lower_eyelid - upper_eyelid has positive y in normalized image coords).
    v_candidate = np.array([-u_axis[1], u_axis[0]], dtype=np.float64)
    lid_vec = lower - upper
    if float(np.dot(v_candidate, lid_vec)) < 0.0:
        v_axis = -v_candidate
    else:
        v_axis = v_candidate

    corner_mid = 0.5 * (inner + outer)
    lid_mid = 0.5 * (upper + lower)
    eye_height = max(float(np.linalg.norm(lid_vec)), 1e-4)

    iris_x = float(np.dot(iris - corner_mid, u_axis)) / eye_width
    iris_y_eyelid = float(np.dot(iris - lid_mid, v_axis)) / eye_height
    iris_y_corner = float(np.dot(iris - corner_mid, v_axis)) / eye_width
    return (iris_x, iris_y_eyelid, iris_y_corner)


def extract_features_from_result(
    result: Any,
    blink_threshold: float = DEFAULT_BLINK_THRESHOLD,
    aspect_ratio: float = 1.0,
) -> FrameFeatures:
    """Convert a MediaPipe ``FaceLandmarkerResult`` into ``FrameFeatures``."""
    face_landmarks_list = getattr(result, "face_landmarks", None)
    if not face_landmarks_list:
        return FrameFeatures(face_detected=False)

    landmarks = face_landmarks_list[0]
    max_needed = max(*LEFT_IRIS_INDICES, *RIGHT_IRIS_INDICES)
    if len(landmarks) <= max_needed:
        return FrameFeatures(face_detected=False)

    left_feats = extract_eye_iris_features(
        landmarks,
        LEFT_EYE_INNER,
        LEFT_EYE_OUTER,
        LEFT_EYE_UPPER,
        LEFT_EYE_LOWER,
        LEFT_IRIS_INDICES,
        aspect_ratio=aspect_ratio,
    )
    right_feats = extract_eye_iris_features(
        landmarks,
        RIGHT_EYE_INNER,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_UPPER,
        RIGHT_EYE_LOWER,
        RIGHT_IRIS_INDICES,
        aspect_ratio=aspect_ratio,
    )

    # Binocular averages (both eyes share identical left->right & top->bottom axes)
    avg_iris_x = 0.5 * (left_feats[0] + right_feats[0])
    avg_iris_y_eyelid = 0.5 * (left_feats[1] + right_feats[1])
    avg_iris_y_corner = 0.5 * (left_feats[2] + right_feats[2])

    # Extract 3D head pose from facial transformation matrix
    matrices = getattr(result, "facial_transformation_matrixes", None)
    if matrices:
        head_pose = extract_head_pose(matrices[0])
    else:
        head_pose = (0.0, 0.0, 0.0)

    # Extract blink and eye-look blendshapes
    blendshape_map: dict[str, float] = {}
    blendshapes_list = getattr(result, "face_blendshapes", None)
    if blendshapes_list:
        for category in blendshapes_list[0]:
            name = getattr(category, "category_name", "")
            score = float(getattr(category, "score", 0.0))
            blendshape_map[name] = score

    blink_left = blendshape_map.get("eyeBlinkLeft", 0.0)
    blink_right = blendshape_map.get("eyeBlinkRight", 0.0)
    is_blinking = max(blink_left, blink_right) >= blink_threshold

    # Smooth signed binocular eye-look blendshape axes (no ReLU kinks)
    left_look_h = blendshape_map.get("eyeLookOutLeft", 0.0) - blendshape_map.get(
        "eyeLookInLeft", 0.0
    )
    left_look_v = blendshape_map.get("eyeLookDownLeft", 0.0) - blendshape_map.get(
        "eyeLookUpLeft", 0.0
    )
    right_look_h = blendshape_map.get("eyeLookInRight", 0.0) - blendshape_map.get(
        "eyeLookOutRight", 0.0
    )
    right_look_v = blendshape_map.get("eyeLookDownRight", 0.0) - blendshape_map.get(
        "eyeLookUpRight", 0.0
    )
    avg_look_h = 0.5 * (left_look_h + right_look_h)
    avg_look_v = 0.5 * (left_look_v + right_look_v)

    # 3D head translation proxies in camera frame:
    # midpoint of outer eye corners (lateral/vertical shift) + inter-ocular distance (depth)
    left_outer_norm = _landmark_xy(landmarks[LEFT_EYE_OUTER], aspect_ratio=1.0)
    right_outer_norm = _landmark_xy(landmarks[RIGHT_EYE_OUTER], aspect_ratio=1.0)
    face_cx = 0.5 * float(left_outer_norm[0] + right_outer_norm[0])
    face_cy = 0.5 * float(left_outer_norm[1] + right_outer_norm[1])

    left_outer_iso = _landmark_xy(landmarks[LEFT_EYE_OUTER], aspect_ratio=aspect_ratio)
    right_outer_iso = _landmark_xy(landmarks[RIGHT_EYE_OUTER], aspect_ratio=aspect_ratio)
    face_iod = float(np.linalg.norm(left_outer_iso - right_outer_iso))

    feature_vector = np.array(
        [
            avg_iris_x,
            avg_iris_y_eyelid,
            avg_iris_y_corner,
            avg_look_h,
            avg_look_v,
            *head_pose,
            face_cx,
            face_cy,
            face_iod,
        ],
        dtype=np.float64,
    )

    left_center = _iris_centroid_xy(landmarks, LEFT_IRIS_INDICES, aspect_ratio=1.0)
    right_center = _iris_centroid_xy(landmarks, RIGHT_IRIS_INDICES, aspect_ratio=1.0)
    iris_centers = (
        (float(left_center[0]), float(left_center[1])),
        (float(right_center[0]), float(right_center[1])),
    )

    return FrameFeatures(
        face_detected=True,
        feature_vector=feature_vector,
        blink_left=blink_left,
        blink_right=blink_right,
        is_blinking=is_blinking,
        head_pose=head_pose,
        iris_centers=iris_centers,
    )


class FaceFeatureExtractor:
    """Runs MediaPipe Tasks ``FaceLandmarker`` on video frames."""

    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_PATH,
        blink_threshold: float = DEFAULT_BLINK_THRESHOLD,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.blink_threshold = blink_threshold
        resolved_model = ensure_face_landmarker_model(model_path)

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int,
    ) -> FrameFeatures:
        """Process a BGR OpenCV frame and return extracted ``FrameFeatures``."""
        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        height, width = bgr_frame.shape[:2]
        aspect_ratio = float(width) / float(height) if height > 0 else 1.0

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        return extract_features_from_result(
            result,
            blink_threshold=self.blink_threshold,
            aspect_ratio=aspect_ratio,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceFeatureExtractor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
