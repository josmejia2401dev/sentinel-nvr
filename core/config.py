import os
from dataclasses import dataclass
from typing import Dict

# Prefijo base centralizado (DRY)
API_PREFIX: str = os.getenv("SENTINEL_API_PREFIX", "/api/v1/sentinel").rstrip("/")
LEGACY_API_PREFIX: str = "/api"
MEDIA_PREFIX: str = f"{API_PREFIX}/media"
LEGACY_MEDIA_PREFIX: str = "/media"

LAN_DEFAULT_ORIGIN: str = os.getenv("SENTINEL_LAN_ORIGIN", "http://192.168.1.55:8000").rstrip("/")
TAILSCALE_DUMMY_ORIGIN: str = os.getenv(
    "SENTINEL_TAILSCALE_ORIGIN", "http://sentinel-tailscale-dummy.ts.net"
).rstrip("/")

CORS_ALLOW_ORIGINS = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
    "http://192.168.0.55:4200",
    "http://192.168.1.55",
    "http://192.168.1.55:8000",
    "http://192.168.1.55:4200",
    "http://sentinel-tailscale-dummy.ts.net",
    "https://sentinel-tailscale-dummy.ts.net",
]

# Permite orígenes LAN (192.168.x.x / 10.x.x.x / localhost) y nodos Tailscale (*.ts.net)
CORS_ALLOW_ORIGIN_REGEX = (
    r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|"
    r"172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+|[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+)*\.ts\.net)(:\d+)?$"
)


@dataclass(frozen=True)
class StreamQualityProfile:
    key: str
    label: str
    max_width: int
    max_height: int
    jpeg_quality: int
    frame_interval_sec: float


STREAM_QUALITY_PROFILES: Dict[str, StreamQualityProfile] = {
    "auto": StreamQualityProfile(
        key="auto",
        label="Auto",
        max_width=1280,
        max_height=720,
        jpeg_quality=76,
        frame_interval_sec=0.055,
    ),
    "low": StreamQualityProfile(
        key="low",
        label="Menor calidad",
        max_width=426,
        max_height=240,
        jpeg_quality=45,
        frame_interval_sec=0.125,
    ),
    "sd": StreamQualityProfile(
        key="sd",
        label="SD",
        max_width=640,
        max_height=360,
        jpeg_quality=65,
        frame_interval_sec=0.083,
    ),
    "hd": StreamQualityProfile(
        key="hd",
        label="HD",
        max_width=1280,
        max_height=720,
        jpeg_quality=80,
        frame_interval_sec=0.055,
    ),
    "fhd": StreamQualityProfile(
        key="fhd",
        label="FHD",
        max_width=1920,
        max_height=1080,
        jpeg_quality=90,
        frame_interval_sec=0.042,
    ),
}


def resolve_stream_profile(quality: str) -> StreamQualityProfile:
    normalized = (quality or "auto").strip().lower()
    return STREAM_QUALITY_PROFILES.get(normalized, STREAM_QUALITY_PROFILES["auto"])