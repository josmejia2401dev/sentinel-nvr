import logging
import os
import threading
from typing import Optional, Tuple
import cv2
import numpy as np
from core.interfaces import IVideoSource
from domain.models import CameraConfig

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
logger = logging.getLogger("CameraWorker")


class CameraWorker(IVideoSource):
    def __init__(self, config: CameraConfig):
        self.config = config
        self.cam_id = config.id
        self.name = config.name
        self.rtsp_url = config.rtsp_url
        self._raw_frame: Optional[np.ndarray] = None
        self._annotated_frame: Optional[np.ndarray] = None
        self._raw_seq: int = 0
        self._annotated_seq: int = 0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._connected = False
        self._thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name=f"rtsp-{self.cam_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._connected = False

    def _capture_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    self._connected = False
                    if self._stop_event.is_set():
                        break
                    self._stop_event.wait(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                    continue

                self._connected = True
                backoff = 1.0
                while not self._stop_event.is_set():
                    if not cap.grab():
                        self._connected = False
                        break
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        with self._lock:
                            self._raw_frame = frame
                            self._raw_seq += 1
            finally:
                cap.release()

            self._stop_event.wait(0.3)

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def get_frame_with_seq(self) -> Tuple[Optional[np.ndarray], int]:
        """Devuelve referencia inmutable del último frame crudo junto a su secuencia."""
        with self._lock:
            return self._raw_frame, self._raw_seq

    def get_inference_frame(self, width: int, height: int) -> Optional[np.ndarray]:
        with self._lock:
            raw = self._raw_frame
        if raw is None:
            return None
        return cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)

    def set_annotated_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._annotated_frame = frame
            self._annotated_seq += 1

    def get_annotated_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._annotated_frame is not None:
                return self._annotated_frame.copy()
            return self._raw_frame.copy() if self._raw_frame is not None else None

    def get_annotated_with_seq(self) -> Tuple[Optional[np.ndarray], int]:
        """Devuelve el último frame anotado (o crudo) y su secuencia para caché de stream."""
        with self._lock:
            if self._annotated_frame is not None:
                return self._annotated_frame, self._annotated_seq
            return self._raw_frame, self._raw_seq
