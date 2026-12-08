"""Capture one webcam image and mark people whose pose appears to be lying down."""

import argparse
import os
import time
from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

PROJECT_DIR = Path(__file__).resolve().parent
WEIGHTS = PROJECT_DIR / "yolo26s-pose.pt"
WINDOW = "Lying person detection"
MIN_TORSO_CONFIDENCE = 0.35


class LyingPoseDetector:
    def __init__(self, weights: Path, imgsz: int, *, require_cuda: bool = False) -> None:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        cuda = torch.cuda.is_available()
        engine = weights.suffix.lower() == ".engine"
        if (engine or require_cuda) and not cuda:
            raise RuntimeError("CUDA is unavailable. Check that PyTorch matches your JetPack version.")
        backend = "TensorRT" if engine else "CUDA FP16"
        self.device_name = f"{torch.cuda.get_device_name(0)} ({backend})" if cuda else "CPU"
        self._model = YOLO(str(weights), task="pose")
        self._device = 0 if cuda else "cpu"
        self._imgsz = imgsz
        if engine:
            self._precision = {}
        elif "quantize" in DEFAULT_CFG_DICT:
            self._precision = {"quantize": 16 if cuda else 32}
        else:
            self._precision = {"half": cuda}

    def detect(self, frame: NDArray[np.uint8]) -> list[tuple[NDArray[np.float32], NDArray[np.float32]]]:
        result = self._model.predict(
            frame, device=self._device, imgsz=self._imgsz, conf=0.25, verbose=False, **self._precision
        )[0]
        if result.boxes is None or result.keypoints is None:
            return []
        boxes = result.boxes.xyxy.cpu().float().numpy()
        poses = result.keypoints.data.cpu().float().numpy()
        return [(box, pose) for box, pose in zip(boxes, poses) if is_lying(box, pose)]


def capture_frame(camera_index: int) -> NDArray[np.uint8]:
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open webcam {camera_index}.")

        # Let auto exposure settle before selecting the frame to analyze.
        ready_at = time.monotonic() + 1.0
        timeout = ready_at + 4.0
        while time.monotonic() < timeout:
            success, frame = camera.read()
            if (
                success
                and frame is not None
                and frame.size
                and time.monotonic() >= ready_at
            ):
                return frame
            if not success:
                time.sleep(0.05)
        raise RuntimeError(f"Webcam {camera_index} did not return an image.")
    finally:
        camera.release()


def is_lying(box: NDArray[np.float32], pose: NDArray[np.float32]) -> bool:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0 or width < 0.95 * height:
        return False

    # COCO orders left and right shoulders at 5–6 and hips at 11–12.
    # Use matched sides so a single visible side works even with occlusion.
    shoulders, hips = pose[5:7], pose[11:13]
    visible_sides = (shoulders[:, 2] >= MIN_TORSO_CONFIDENCE) & (hips[:, 2] >= MIN_TORSO_CONFIDENCE)
    if not visible_sides.any():
        return False

    dx, dy = (shoulders[visible_sides, :2] - hips[visible_sides, :2]).mean(axis=0)
    if abs(dx) < 0.15 * width:
        return False
    return degrees(atan2(abs(dy), abs(dx))) <= 35


def annotate_frame(frame: NDArray[np.uint8]) -> int:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))
    from ultralytics import YOLO

    cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"Inference device: {device_name}", flush=True)
    model = YOLO(str(WEIGHTS))
    result = model.predict(frame, device=0 if cuda else "cpu", conf=0.25, verbose=False)[0]
    if result.boxes is None or result.keypoints is None:
        return 0

    count = 0
    boxes = result.boxes.xyxy.cpu().numpy()
    poses = result.keypoints.data.cpu().numpy()
    for box, pose in zip(boxes, poses, strict=True):
        if not is_lying(box, pose):
            continue
        x1, y1, x2, y2 = np.rint(box).astype(int).tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            frame,
            "Lying down",
            (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    source.add_argument("--image", type=Path, help="Read an existing photo instead of the webcam")
    parser.add_argument("--output", type=Path, help="Save the result instead of opening a window")
    args = parser.parse_args()

    if args.image is None:
        print(f"Capturing one image from webcam {args.camera}...", flush=True)
        try:
            frame = capture_frame(args.camera)
        except RuntimeError as error:
            parser.exit(
                1, f"{error}\nCheck Windows camera permissions and close other camera apps.\n"
            )
    else:
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.exit(1, f"Could not read image: {args.image}\n")

    count = annotate_frame(frame)
    print(f"People detected lying down: {count}")
    if args.output is not None:
        if not cv2.imwrite(str(args.output), frame):
            parser.exit(1, f"Could not save image: {args.output}\n")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        cv2.imshow(WINDOW, frame)
        while cv2.waitKey(50) < 0 and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
            pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
