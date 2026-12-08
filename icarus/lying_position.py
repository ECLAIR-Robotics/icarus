"""Remember a confirmed prone position until its occupant stands up."""

from dataclasses import dataclass

from .person_approach_geometry import Point2
from .yolo_pose import Box

STAND_WINDOW_S = 5.0
STANDING_FRAMES = 2


@dataclass
class LyingPosition:
    target: Point2 | None = None
    ready: bool = False
    _box: Box | None = None
    _last_lying_s: float = 0.0
    _standing_frames: int = 0

    def save(self, target: Point2, box: Box, stamp_s: float) -> None:
        self.target = target
        self._box = box
        self._last_lying_s = stamp_s
        self._standing_frames = 0
        self.ready = False

    def observe_standing(self, box: Box | None) -> None:
        if self.ready or self._box is None:
            return
        if box is None or not _overlaps(self._box, box):
            self._standing_frames = 0
            return
        self._standing_frames += 1
        self.ready = self._standing_frames >= STANDING_FRAMES

    def expire(self, now_s: float) -> None:
        if not self.ready and now_s - self._last_lying_s > STAND_WINDOW_S:
            self.clear()

    def clear(self) -> None:
        self.target = None
        self.ready = False
        self._box = None
        self._standing_frames = 0


def _overlaps(a: Box, b: Box) -> bool:
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller_area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return overlap_width * overlap_height >= 0.12 * smaller_area
