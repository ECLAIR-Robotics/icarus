import signal
from types import FrameType

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions


class IcarusNode(Node):
    def __init__(self) -> None:
        super().__init__("icarus_node")
        self.declare_parameter("person_approach", False)
        self.get_logger().info("icarus_node started")


def _on_sigterm(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = IcarusNode()
    approach = None
    original_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        if node.get_parameter("person_approach").value:
            from .person_approach import PersonApproach

            approach = PersonApproach(node)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if approach is not None:
                approach.close()
        finally:
            signal.signal(signal.SIGTERM, original_sigterm)
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
