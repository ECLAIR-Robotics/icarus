"""Read compressed color frames and their matching stereo depth from ROS 2."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic

import cv2
import numpy as np
import rclpy
from numpy.typing import NDArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage, Image

MARS_COLOR_TOPIC = "/mars/main_camera/left/image_rect_color/compressed"
MARS_DEPTH_TOPIC = "/mars/main_camera/depth/image_rect_raw"
DEPTH_WAIT_S = 0.1


def decode_depth(message: Image) -> NDArray[np.float32] | None:
    if message.encoding == "16UC1":
        dtype, scale = "u2", 0.001
    elif message.encoding == "32FC1":
        dtype, scale = "f4", 1.0
    else:
        return None
    byte_order = ">" if message.is_bigendian else "<"
    dtype = np.dtype(byte_order + dtype)
    if (
        not message.width or not message.height
        or message.step < message.width * dtype.itemsize
        or len(message.data) < message.height * message.step
    ):
        return None
    pixels = np.ndarray(
        (message.height, message.width), dtype=dtype, buffer=message.data,
        strides=(message.step, dtype.itemsize),
    )
    return pixels.astype(np.float32) * np.float32(scale)


class RosCamera:
    def __init__(self, node: Node, topic: str, depth_topic: str | None = None) -> None:
        self._node = node
        self._message: CompressedImage | None = None
        self._depth_topic = depth_topic
        self._depth_messages: deque[Image] = deque(maxlen=4)
        self.depth: NDArray[np.float32] | None = None
        # Keep only the latest available image while inference is running.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(CompressedImage, topic, self._receive, qos)
        if depth_topic is not None:
            node.create_subscription(Image, depth_topic, self._depth_messages.append, qos)

    def _receive(self, message: CompressedImage) -> None:
        self._message = message

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        self.depth = None
        deadline = monotonic() + 10.0
        while (remaining := deadline - monotonic()) > 0:
            message, self._message = self._message, None
            if message is not None and message.data:
                frame = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None and frame.size:
                    if self._depth_topic is not None:
                        self.depth = self._matching_depth(message, frame.shape[:2])
                    return True, frame
            rclpy.spin_once(self._node, timeout_sec=remaining)
        return False, None

    def _matching_depth(
        self, color: CompressedImage, shape: tuple[int, int]
    ) -> NDArray[np.float32] | None:
        # Innate publishes both images with the same capture stamp and optical frame.
        if not color.header.frame_id or not (color.header.stamp.sec or color.header.stamp.nanosec):
            return None
        deadline = monotonic() + DEPTH_WAIT_S
        while True:
            for depth in reversed(self._depth_messages):
                if depth.header.stamp == color.header.stamp and depth.header.frame_id == color.header.frame_id:
                    if (depth.height, depth.width) != shape:
                        return None
                    return decode_depth(depth)
            remaining = deadline - monotonic()
            if remaining <= 0:
                return None
            rclpy.spin_once(self._node, timeout_sec=remaining)


@contextmanager
def open_ros_camera(topic: str, depth_topic: str | None = None) -> Iterator[RosCamera]:
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = rclpy.create_node("icarus_lying_video")
        try:
            yield RosCamera(node, topic, depth_topic)
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
