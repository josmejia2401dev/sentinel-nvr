from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class PTZConfig(BaseModel):
    enabled: bool = False
    host: Optional[str] = None
    port: int = 8899
    user: str = "admin"
    password: str = ""
    auto_tracking: bool = False
    return_to_home: bool = True
    return_mode: str = "auto"  # "auto" (odometría + alineación visual) | "preset" (ONVIF nativo)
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
    track_animals: bool = False


class CameraConfig(BaseModel):
    id: str
    name: str
    enabled: bool = True
    rtsp_url: str
    ptz: PTZConfig = Field(default_factory=PTZConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)


class AppSettings(BaseModel):
    app: dict
    auth: dict
    inference: dict
    storage: dict
    notifications: dict


@dataclass(frozen=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def head_anchor(self) -> Tuple[int, int]:
        """Punto estimado del rostro (20% superior de la silueta) en lugar del pecho."""
        height = max(1, self.y2 - self.y1)
        return ((self.x1 + self.x2) // 2, int(self.y1 + height * 0.20))

    @property
    def foot_point(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def scale_to(self, src_w: int, src_h: int, dst_w: int, dst_h: int) -> "BoundingBox":
        sx, sy = dst_w / float(src_w), dst_h / float(src_h)
        return BoundingBox(
            x1=int(self.x1 * sx),
            y1=int(self.y1 * sy),
            x2=int(self.x2 * sx),
            y2=int(self.y2 * sy),
        )


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox_inf: BoundingBox
    bbox_hd: BoundingBox
    is_known: bool = False
    person_name: Optional[str] = None
    category: Optional[str] = None
    face_bbox_inf: Optional[BoundingBox] = None


@dataclass
class VideoMetadata:
    filename: str
    extension: str
    size_bytes: int
    size_mb: float


@dataclass
class DetectionEvent:
    event_id: str
    camera_id: str
    camera_name: str
    event_type: str
    timestamp: float
    max_confidence: float
    person_count: int
    detections: List[Detection] = field(default_factory=list)
    snapshot_path: Optional[str] = None
    clip_path: Optional[str] = None
    video_meta: Optional[VideoMetadata] = None