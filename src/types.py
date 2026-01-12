from typing import NamedTuple

class FrameMeta(NamedTuple):
    frame_id: int
    pts_ms: float
    slot_id: int

class Detection(NamedTuple):
    x: int
    y: int
    w: int
    h: int

class FrameWithDetections(NamedTuple):
    frame_id: int
    pts_ms: float
    slot_id: int
    boxes: list[Detection]
