import threading
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
from core.config import StreamQualityProfile


class StreamFrameCache:
    """Codifica JPEG una sola vez por (cámara, perfil, frame_seq) y comparte bytes entre clientes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[str, str], Tuple[int, bytes]] = {}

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
                return cached[1]

        out = frame
        fh, fw = frame.shape[:2]
        if fw > profile.max_width or fh > profile.max_height:
            scale = min(profile.max_width / float(fw), profile.max_height / float(fh))
            new_w = max(2, int(fw * scale))
            new_h = max(2, int(fh * scale))
            out = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(
            ".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(profile.jpeg_quality)]
        )
        if not ok:
            return None

        payload = buf.tobytes()
        with self._lock:
            self._cache[cache_key] = (frame_seq, payload)
        return payload

    def clear_camera(self, cam_id: str) -> None:
        with self._lock:
            for key in [k for k in self._cache if k[0] == cam_id]:
                self._cache.pop(key, None)


stream_frame_cache = StreamFrameCache()
