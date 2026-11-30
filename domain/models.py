from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def foot_point(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, self.y2)

    def scale_to(self, src_w: int, src_h: int, dst_w: int, dst_h: int) -> "BoundingBox":
        sx = dst_w / float(src_w)
        sy = dst_h / float(src_h)
        return BoundingBox(
            int(self.x1 * sx),
            int(self.y1 * sy),
            int(self.x2 * sx),
            int(self.y2 * sy),
        )


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox_inf: BoundingBox
    bbox_hd: BoundingBox
    is_known: bool = False
    person_name: str = "Desconocido"
    category: str = "unidentified"
    face_bbox_inf: Optional[BoundingBox] = None


class PTZConfig(BaseModel):
    enabled: bool = False
    host: str = ""
    port: int = 80
    user: str = "admin"
    password: str = ""
    auto_tracking: bool = False
    return_to_home: bool = True
    home_preset: str = "1"
    home_return_sec: int = 20
    invert_pan: bool = False
    invert_tilt: bool = False
    settling_sec: float = 1.2


class DetectionConfig(BaseModel):
    classes: List[int] = Field(default_factory=lambda: [0])
    min_confidence: float = 0.55
    cooldown_seconds: int = 10
    record_clip: bool = True
    post_detection_sec: int = 30
    max_clip_duration_sec: int = 600
    roi_polygon: List[List[int]] = Field(default_factory=list)
    notify_only_unknown: bool = True
    detect_motion: bool = True
    min_motion_area: int = 1500


class CameraConfig(BaseModel):
    id: str
    name: str
    enabled: bool = True
    rtsp_url: str
    ptz: PTZConfig = Field(default_factory=PTZConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)


class GlobalSettings(BaseModel):
    server: Dict[str, Any] = Field(default_factory=dict)
    auth: Dict[str, Any] = Field(default_factory=dict)
    inference: Dict[str, Any] = Field(default_factory=dict)
    storage: Dict[str, Any] = Field(default_factory=dict)
    notifications: Dict[str, Any] = Field(default_factory=dict)