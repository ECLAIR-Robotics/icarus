"""Display lying-person detections on a live webcam or video file."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2
import torch

from detect_lying import PROJECT_DIR, WEIGHTS, is_lying

WINDOW = "Lying person detection - video"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    source_options.add_argument("--video", type=Path, help="Read a video file instead of the webcam")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (default: 640)")
    args = parser.parse_args()
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT

    cuda = torch.cuda.is_available()
    device_name = f"{torch.cuda.get_device_name(0)} (CUDA FP16)" if cuda else "CPU"
    print(f"Inference device: {device_name}", flush=True)
    model = YOLO(str(WEIGHTS))
    if "quantize" in DEFAULT_CFG_DICT:
        precision = {"quantize": 16 if cuda else 32}
    else:
        precision = {"half": cuda}

    video_source = str(args.video) if args.video is not None else args.camera
    capture = cv2.VideoCapture(video_source)
    window_open = False
    frame_count = 0
    started_at = 0.0
    try:
        if not capture.isOpened():
            if args.video is not None:
                parser.exit(1, f"Could not open video: {args.video}\n")
            parser.exit(1, f"Could not open webcam {args.camera}. Check camera access.\n")

        while True:
            success, frame = capture.read()
            if not success or frame is None:
                if args.video is None or frame_count == 0:
                    parser.exit(1, f"Could not read a frame from {video_source}.\n")
                break

            result = model.predict(
                frame,
                device=0 if cuda else "cpu",
                imgsz=args.imgsz,
                conf=0.25,
                verbose=False,
                **precision,
            )[0]
            if result.boxes is not None and result.keypoints is not None:
                boxes = result.boxes.xyxy.cpu().float().numpy()
                poses = result.keypoints.data.cpu().float().numpy()
                for box, pose in zip(boxes, poses, strict=True):
                    if is_lying(box, pose):
                        x1, y1, x2, y2 = box.round().astype(int).tolist()
                        green = (0, 220, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), green, 2)
                        cv2.putText(
                            frame,
                            "Lying down",
                            (x1, max(20, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            green,
                            2,
                            cv2.LINE_AA,
                        )

            if not window_open:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                window_open = True
                started_at = perf_counter()
            cv2.imshow(WINDOW, frame)
            frame_count += 1
            key = cv2.pollKey() & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        if window_open:
            cv2.destroyAllWindows()

    elapsed = perf_counter() - started_at
    if frame_count > 1 and elapsed > 0:
        print(f"Processed {frame_count} frames at {(frame_count - 1) / elapsed:.1f} FPS after startup.")


if __name__ == "__main__":
    main()
