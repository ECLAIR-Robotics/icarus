"""Classify a lying posture from COCO body keypoints predicted by YOLO11n Pose."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

DEFAULT_WEIGHTS = (
    Path.home() / ".cache" / "icarus" / "person_approach" / "yolo11n-pose.pt"
)
Box = tuple[int, int, int, int]
Posture = Literal["lying", "not_lying", "unknown"]
SHOULDERS = [5, 6]
HIPS = [11, 12]
KNEES = [13, 14]
SKELETON = ((5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (12, 14), (13, 15), (14, 16))


@dataclass(frozen=True)
class PersonDetection:
    box: Box
    score: float
    posture: Posture
    keypoints: tuple[tuple[float, float, float], ...]


def classify_posture(box: Box, keypoints: np.ndarray, min_confidence: float) -> Posture:
    if keypoints.shape != (17, 3):
        return "unknown"
    trusted = np.isfinite(keypoints).all(axis=1) & (keypoints[:, 2] >= min_confidence)
    sides = trusted[SHOULDERS] & trusted[HIPS]
    if not sides.any():
        return "unknown"

    shoulder = keypoints[SHOULDERS, :2][sides].mean(axis=0)
    hip = keypoints[HIPS, :2][sides].mean(axis=0)
    delta = hip - shoulder
    length = math.hypot(*delta)
    if length < 12:
        return "unknown"
    dx, dy = np.abs(delta)
    if dy >= dx:
        return "not_lying"
    if dy > 0.60 * dx:
        return "unknown"

    # One complete thigh is enough with side-on occlusion, but a torso alone can be a lean.
    visible_thighs = sides & trusted[KNEES]
    if not visible_thighs.any():
        return "unknown"
    thighs = keypoints[KNEES, :2][visible_thighs] - keypoints[HIPS, :2][visible_thighs]
    projection = thighs @ (delta / length)
    if not np.any(projection >= max(6.0, 0.27 * length)):
        return "unknown"
    width, height = box[2] - box[0], box[3] - box[1]
    if width < 1.10 * height:
        return "unknown"
    return "lying"


class YoloPose:
    def __init__(
        self,
        weights: Path,
        device: str,
        box_threshold: float,
        keypoint_threshold: float,
    ) -> None:
        import torch
        from ultralytics import YOLO

        if not weights.is_file():
            raise FileNotFoundError(
                f"Missing YOLO Pose weights at {weights}. Run scripts/setup_person_approach.sh."
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install the PyTorch build for this JetPack."
            )
        self._device = 0 if device == "cuda" else "cpu"
        self._box_threshold = box_threshold
        self._keypoint_threshold = keypoint_threshold
        self._net = YOLO(str(weights), task="pose")
        if self._net.task != "pose":
            raise ValueError(f"Expected a pose checkpoint at {weights}")

    def detect(self, bgr: np.ndarray) -> list[PersonDetection]:
        height, width = bgr.shape[:2]
        result = self._net.predict(
            bgr,
            device=self._device,
            imgsz=640,
            conf=self._box_threshold,
            verbose=False,
        )[0]
        if result.boxes is None or result.keypoints is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        poses = result.keypoints.data.cpu().numpy()
        detections = []
        for coords, score, pose in zip(boxes, scores, poses, strict=True):
            if (
                pose.shape != (17, 3)
                or not np.isfinite(coords).all()
                or not math.isfinite(score)
            ):
                continue
            x0, y0, x1, y1 = coords
            box = (
                max(0, math.floor(x0)),
                max(0, math.floor(y0)),
                min(width, math.ceil(x1)),
                min(height, math.ceil(y1)),
            )
            if box[2] - box[0] < 12 or box[3] - box[1] < 12:
                continue
            pose = np.where(np.isfinite(pose), pose, 0.0)
            detections.append(
                PersonDetection(
                    box,
                    float(score),
                    classify_posture(box, pose, self._keypoint_threshold),
                    tuple(
                        (float(x), float(y), float(confidence))
                        for x, y, confidence in pose
                    ),
                )
            )
        return detections


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image {args.image}")
    detector = YoloPose(args.weights.expanduser(), args.device, 0.35, 0.45)
    results = [asdict(detection) for detection in detector.detect(image)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
