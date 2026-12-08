"""Display or stream lying-person detections from a webcam, video file, or ROS camera."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from detect_lying import LyingPoseDetector, MIN_TORSO_CONFIDENCE, WEIGHTS
from mjpeg_stream import MjpegStream

WINDOW = "Lying person detection - video"


def torso_depth_sample(
    depth: NDArray[np.float32], box: NDArray[np.float32], pose: NDArray[np.float32]
) -> tuple[float, float, float] | None:
    """Estimate torso pixel coordinates and optical-axis depth."""
    shoulders, hips = pose[5:7], pose[11:13]
    visible = (shoulders[:, 2] >= MIN_TORSO_CONFIDENCE) & (hips[:, 2] >= MIN_TORSO_CONFIDENCE)
    torso = np.concatenate((shoulders[visible, :2], hips[visible, :2]))
    if not len(torso) or not np.isfinite(torso).all():
        return None
    cx, cy = torso.mean(axis=0)
    x1, y1, x2, y2 = box
    height, width = depth.shape
    # A small torso patch reduces the influence of the floor around the person.
    rx = max(2, (x2 - x1) * 0.12)
    ry = max(2, (y2 - y1) * 0.12)
    left = max(0, math.floor(max(x1, cx - rx)))
    right = min(width, math.ceil(min(x2, cx + rx)))
    top = max(0, math.floor(max(y1, cy - ry)))
    bottom = min(height, math.ceil(min(y2, cy + ry)))
    if left >= right or top >= bottom:
        return None
    patch = depth[top:bottom, left:right]
    valid = np.isfinite(patch) & (patch > 0)
    if np.count_nonzero(valid) < max(8, math.ceil(patch.size * 0.2)):
        return None
    return float(cx), float(cy), float(np.median(patch[valid]))


def person_depth_m(
    depth: NDArray[np.float32], box: NDArray[np.float32], pose: NDArray[np.float32]
) -> float | None:
    sample = torso_depth_sample(depth, box, pose)
    return sample[2] if sample is not None else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    source_options.add_argument("--video", type=Path, help="Read a video file instead of the webcam")
    source_options.add_argument("--ros-topic", help="Subscribe to a ROS 2 CompressedImage topic")
    source_options.add_argument("--stereo", action="store_true", help="Use the built-in MARS color and stereo depth topics")
    parser.add_argument("--depth-topic", help="Override the aligned ROS 2 depth topic")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (default: 640)")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="YOLO Pose weights or TensorRT engine")
    parser.add_argument("--require-cuda", action="store_true", help="Exit if CUDA is unavailable")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="Save an annotated MP4 instead of opening a window")
    destination.add_argument("--stream-port", type=int, help="Serve MJPEG over HTTP")
    parser.add_argument("--stream-host", help="Stream listen address (default: 127.0.0.1)")
    args = parser.parse_args()
    ros_source = args.stereo or args.ros_topic is not None
    if args.depth_topic is not None and not ros_source:
        parser.error("--depth-topic requires --stereo or --ros-topic")
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    if args.stream_port is not None and not 1 <= args.stream_port <= 65535:
        parser.error("--stream-port must be between 1 and 65535")
    if args.stream_host is not None and args.stream_port is None:
        parser.error("--stream-host requires --stream-port")
    if args.output is not None:
        if args.output.suffix.lower() != ".mp4":
            parser.error("--output must have an .mp4 extension")
        if args.video is not None and args.video.resolve() == args.output.resolve():
            parser.error("--output must differ from the input video")

    try:
        detector = LyingPoseDetector(args.weights, args.imgsz, require_cuda=args.require_cuda)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(f"Inference device: {detector.device_name}", flush=True)

    source_stack = ExitStack()
    video_source = str(args.video) if args.video is not None else args.camera
    writer = None
    stream = None
    window_open = False
    frame_count = 0
    started_at = 0.0
    color_topic = args.ros_topic
    depth_topic = args.depth_topic
    try:
        if ros_source:
            try:
                from ros_camera import MARS_COLOR_TOPIC, MARS_DEPTH_TOPIC, open_ros_camera
            except ImportError as error:
                parser.exit(1, f"Load the robot's ROS 2 environment before using a ROS camera: {error}\n")
            color_topic = color_topic or MARS_COLOR_TOPIC
            if depth_topic is None and color_topic == MARS_COLOR_TOPIC:
                depth_topic = MARS_DEPTH_TOPIC
            capture = source_stack.enter_context(open_ros_camera(color_topic, depth_topic))
            print(f"Waiting for images on {color_topic}", flush=True)
            if depth_topic is not None:
                print(f"Matching stereo depth from {depth_topic}", flush=True)
        else:
            capture = cv2.VideoCapture(video_source)
            source_stack.callback(capture.release)
            if not capture.isOpened():
                if args.video is not None:
                    parser.exit(1, f"Could not open video: {args.video}\n")
                parser.exit(1, f"Could not open webcam {args.camera}. Check camera access.\n")

        if args.stream_port is not None:
            host = args.stream_host or "127.0.0.1"
            try:
                stream = MjpegStream(args.stream_port, host=host, stereo=depth_topic is not None)
            except OSError as error:
                parser.exit(1, f"Could not bind stream to {host}:{args.stream_port}: {error}\n")
            if host == "0.0.0.0":
                print(f"Streaming on port {stream.port}. Open it using the Jetson's IP address.", flush=True)
            else:
                print(f"Streaming on http://{host}:{stream.port}/", flush=True)

        while True:
            success, frame = capture.read()
            if not success or frame is None:
                if ros_source:
                    parser.exit(1, f"No decodable images received on {color_topic} within 10 seconds.\n")
                if args.video is None or frame_count == 0:
                    parser.exit(1, f"Could not read a frame from {video_source}.\n")
                break

            depth = capture.depth if ros_source else None
            distances = []
            for box, pose in detector.detect(frame):
                distance = person_depth_m(depth, box, pose) if depth is not None else None
                distances.append(distance)
                label = "Lying down"
                if depth_topic is not None or stream is not None:
                    label = f"{len(distances)}. {label}"
                if distance is not None:
                    label += f" {distance:.2f} m"
                x1, y1, x2, y2 = box.round().astype(int).tolist()
                green = (0, 220, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), green, 2)
                cv2.putText(
                    frame, label, (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, green, 2, cv2.LINE_AA,
                )

            if frame_count == 0:
                started_at = perf_counter()
            frame_count += 1
            if stream is not None:
                encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if encoded:
                    stream.publish(jpeg.tobytes(), distances)
                continue

            if frame_count == 1:
                if args.output is None:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                    window_open = True
                else:
                    fps = 0.0 if ros_source else capture.get(cv2.CAP_PROP_FPS)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps if math.isfinite(fps) and fps > 0 else 30.0,
                        (width, height),
                    )
                    if not writer.isOpened():
                        parser.exit(1, f"Could not write video: {args.output}\n")
            if writer is not None:
                writer.write(frame)
                continue

            cv2.imshow(WINDOW, frame)
            key = cv2.pollKey() & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source_stack.close()
        if stream is not None:
            stream.close()
        if writer is not None:
            writer.release()
        if window_open:
            cv2.destroyAllWindows()

    elapsed = perf_counter() - started_at
    if frame_count > 1 and elapsed > 0:
        print(f"Processed {frame_count} frames at {(frame_count - 1) / elapsed:.1f} FPS after startup.")


if __name__ == "__main__":
    main()
