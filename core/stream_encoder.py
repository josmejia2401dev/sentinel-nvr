from collections import deque
import threading
import time
from typing import Deque, Dict, Optional, Tuple
import cv2
import numpy as np
from core.config import StreamQualityProfile


class StreamFrameCache:
    """Codifica JPEG una sola vez por (cámara, perfil, frame_seq) y mide telemetría por perfil."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str], Tuple[int, bytes, int, int]] = {}
        self._tx_samples: Dict[Tuple[str, str], Deque[Tuple[float, int]]] = {}
        self._last_output_dim: Dict[Tuple[str, str], Tuple[int, int]] = {}
        self._active_viewers: Dict[Tuple[str, str], int] = {}
        self._last_profile_by_cam: Dict[str, str] = {}

    def get_encoded_jpeg(
        self,
        cam_id: str,
        frame: np.ndarray,
        frame_seq: int,
        profile: StreamQualityProfile,
    ) -> Optional[bytes]:
        cache_key = (cam_id, profile.key)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and cached[0] == frame_seq:
                self._last_output_dim[cache_key] = (cached[2], cached[3])
                self._last_profile_by_cam[cam_id] = profile.key
                return cached[1]

        out = frame
        fh, fw = frame.shape[:2]
        if fw > profile.max_width or fh > profile.max_height:
            scale = min(profile.max_width / float(fw), profile.max_height / float(fh))
            new_w = max(2, int(fw * scale))
            new_h = max(2, int(fh * scale))
            out = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        out_h, out_w = out.shape[:2]
        ok, buf = cv2.imencode(
            ".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(profile.jpeg_quality)]
        )
        if not ok:
            return None

        payload = buf.tobytes()
        with self._lock:
            self._cache[cache_key] = (frame_seq, payload, int(out_w), int(out_h))
            self._last_output_dim[cache_key] = (int(out_w), int(out_h))
            self._last_profile_by_cam[cam_id] = profile.key
        return payload

    def register_viewer(self, cam_id: str, profile_key: str = "auto") -> None:
        key = (cam_id, profile_key)
        with self._lock:
            self._active_viewers[key] = self._active_viewers.get(key, 0) + 1
            self._last_profile_by_cam[cam_id] = profile_key

    def unregister_viewer(self, cam_id: str, profile_key: str = "auto") -> None:
        key = (cam_id, profile_key)
        with self._lock:
            current = self._active_viewers.get(key, 0)
            new_val = max(0, current - 1)
            if new_val == 0:
                self._active_viewers.pop(key, None)
            else:
                self._active_viewers[key] = new_val

    def record_sent(self, cam_id: str, num_bytes: int, profile_key: str = "auto") -> None:
        now = time.time()
        key = (cam_id, profile_key)
        with self._lock:
            samples = self._tx_samples.setdefault(key, deque(maxlen=180))
            samples.append((now, int(num_bytes)))
            self._last_profile_by_cam[cam_id] = profile_key

    def get_transfer_stats(self, cam_id: str, profile_key: Optional[str] = None) -> dict:
        now = time.time()
        window_sec = 2.0
        with self._lock:
            resolved_key = profile_key or self._last_profile_by_cam.get(cam_id, "auto")
            key = (cam_id, resolved_key)
            samples = self._tx_samples.get(key)
            viewers = self._active_viewers.get(key, 0)
            total_cam_viewers = sum(v for (cid, _), v in self._active_viewers.items() if cid == cam_id)
            out_w, out_h = self._last_output_dim.get(key, (0, 0))

            if not samples:
                return {
                    "quality": resolved_key,
                    "transfer_kb_s": 0.0,
                    "bitrate_mbps": 0.0,
                    "stream_fps": 0.0,
                    "stream_width": out_w,
                    "stream_height": out_h,
                    "active_viewers": total_cam_viewers,
                }

            cutoff = now - window_sec
            while samples and samples[0][0] < cutoff:
                samples.popleft()

            if not samples:
                return {
                    "quality": resolved_key,
                    "transfer_kb_s": 0.0,
                    "bitrate_mbps": 0.0,
                    "stream_fps": 0.0,
                    "stream_width": out_w,
                    "stream_height": out_h,
                    "active_viewers": total_cam_viewers,
                }

            total_bytes = sum(b for _, b in samples)
            span = max(0.5, now - samples[0][0])
            divisor = max(1, viewers)
            bytes_per_sec = (total_bytes / span) / divisor
            kb_s = round(bytes_per_sec / 1024.0, 1)
            mbps = round((bytes_per_sec * 8.0) / 1_000_000.0, 2)
            stream_fps = round((len(samples) / span) / divisor, 1)

            return {
                "quality": resolved_key,
                "transfer_kb_s": kb_s,
                "bitrate_mbps": mbps,
                "stream_fps": stream_fps,
                "stream_width": out_w,
                "stream_height": out_h,
                "active_viewers": total_cam_viewers,
            }

    def clear_camera(self, cam_id: str) -> None:
        with self._lock:
            for d in (self._cache, self._tx_samples, self._last_output_dim, self._active_viewers):
                for key in [k for k in d if k[0] == cam_id]:
                    d.pop(key, None)
            self._last_profile_by_cam.pop(cam_id, None)


stream_frame_cache = StreamFrameCache()