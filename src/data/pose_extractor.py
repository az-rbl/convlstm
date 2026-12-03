"""YOLO pose estimation and multi-person skeleton rendering on black backgrounds."""

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.data.gamma import apply_gamma_correction

PART_COLORS = {
    "head": (255, 0, 255),
    "torso": (0, 255, 0),
    "left_arm": (255, 200, 0),
    "right_arm": (0, 255, 255),
    "left_leg": (0, 0, 255),
    "right_leg": (255, 0, 100),
}

# COCO's 17-keypoint ordering, used by Ultralytics YOLO pose models.
CONNECTIONS = [
    (0, 1, PART_COLORS["head"]),
    (0, 2, PART_COLORS["head"]),
    (1, 3, PART_COLORS["head"]),
    (2, 4, PART_COLORS["head"]),
    (5, 6, PART_COLORS["torso"]),
    (5, 11, PART_COLORS["torso"]),
    (6, 12, PART_COLORS["torso"]),
    (11, 12, PART_COLORS["torso"]),
    (5, 7, PART_COLORS["left_arm"]),
    (7, 9, PART_COLORS["left_arm"]),
    (6, 8, PART_COLORS["right_arm"]),
    (8, 10, PART_COLORS["right_arm"]),
    (11, 13, PART_COLORS["left_leg"]),
    (13, 15, PART_COLORS["left_leg"]),
    (12, 14, PART_COLORS["right_leg"]),
    (14, 16, PART_COLORS["right_leg"]),
]


class SkeletonRenderer:
    """Extracts multi-person YOLO poses and renders colored skeletons on black."""

    def __init__(
        self,
        model_path: str = "yolo11n-pose.pt",
        num_poses: int = 4,
        min_pose_detection_confidence: float = 0.5,
        line_thickness: int = 2,
        joint_radius: int = 3,
        pose_model: Optional[object] = None,
    ):
        """Initializes the renderer, loading YOLO's pretrained pose weights if needed."""
        self.num_poses = num_poses
        self.confidence = min_pose_detection_confidence
        self.line_thickness = line_thickness
        self.joint_radius = joint_radius

        if pose_model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "YOLO pose preprocessing requires Ultralytics; install it with "
                    "`pip install ultralytics`."
                ) from exc
            self.pose_model = YOLO(model_path)
        else:
            self.pose_model = pose_model

    def render_on_black(
        self,
        frame_bgr: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Run YOLO pose on a frame and draw detected skeletons on a black canvas."""
        orig_h, orig_w = frame_bgr.shape[:2]
        out_h, out_w = target_size if target_size else (orig_h, orig_w)
        black_canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        if self.pose_model is None:
            raise RuntimeError("SkeletonRenderer is closed")

        results = self.pose_model.predict(
            source=frame_bgr,
            verbose=False,
            conf=self.confidence,
            max_det=self.num_poses,
        )
        if not results or results[0].keypoints is None:
            return black_canvas

        keypoints = results[0].keypoints.data.cpu().numpy()
        for person in keypoints[: self.num_poses]:
            points = []
            visible = []
            for x, y, confidence in person:
                points.append((
                    int(np.clip(x * out_w / orig_w, 0, out_w - 1)),
                    int(np.clip(y * out_h / orig_h, 0, out_h - 1)),
                ))
                visible.append(confidence >= self.confidence)

            for idx1, idx2, color in CONNECTIONS:
                if visible[idx1] and visible[idx2]:
                    cv2.line(
                        black_canvas,
                        points[idx1],
                        points[idx2],
                        color,
                        self.line_thickness,
                    )

            for point, is_visible in zip(points, visible):
                if is_visible:
                    cv2.circle(black_canvas, point, self.joint_radius, (255, 255, 255), -1)

        return black_canvas

    def close(self):
        self.pose_model = None


def process_video_skeletons(
    video_path: str,
    output_path: Optional[str] = None,
    gamma: float = 0.67,
    target_size: Optional[Tuple[int, int]] = None,
    renderer: Optional[SkeletonRenderer] = None,
) -> np.ndarray:
    """Gamma-correct a video, render YOLO skeletons, and optionally save them."""
    own_renderer = renderer is None
    if renderer is None:
        renderer = SkeletonRenderer()

    cap = cv2.VideoCapture(video_path)
    writer = None
    skeleton_frames: List[np.ndarray] = []
    try:
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_h, out_w = target_size if target_size else (orig_h, orig_w)
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            enhanced_native = apply_gamma_correction(frame, gamma=gamma)
            skel_bgr = renderer.render_on_black(enhanced_native, target_size=(out_h, out_w))
            if writer:
                writer.write(skel_bgr)
            skeleton_frames.append(cv2.cvtColor(skel_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
        if writer:
            writer.release()
        if own_renderer:
            renderer.close()

    return np.array(skeleton_frames, dtype=np.uint8)
