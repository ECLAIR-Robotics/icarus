"""Read compressed frames from an existing ROS 2 camera publisher."""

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
from sensor_msgs.msg import CompressedImage


class RosCamera:
    def __init__(self, node: Node, topic: str) -> None:
        self._node = node
        self._message: CompressedImage | None = None
        # Keep only the latest available image while inference is running.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(CompressedImage, topic, self._receive, qos)

    def _receive(self, message: CompressedImage) -> None:
        self._message = message

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        deadline = monotonic() + 10.0
        while (remaining := deadline - monotonic()) > 0:
            rclpy.spin_once(self._node, timeout_sec=remaining)
            message, self._message = self._message, None
            if message is not None and message.data:
                frame = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None and frame.size:
                    return True, frame
        return False, None


@contextmanager
def open_ros_camera(topic: str) -> Iterator[RosCamera]:
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = rclpy.create_node("icarus_lying_video")
        try:
            yield RosCamera(node, topic)
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
