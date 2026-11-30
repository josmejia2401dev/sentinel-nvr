import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np

logger = logging.getLogger("FFmpegRecorder")


class _ClipWriter:
    def __init__(
        self,
        event_id: str,
        abs_path: Path,
        rel_path: str,
        width: int,
        height: int,
        fps: float,
    ):
        self.event_id = event_id
        self.abs_path = abs_path
        self.rel_path = rel_path
        self.width = width
        self.height = height
        self.fps = fps
        self.started_at = time.time()
        self.last_write_ts = 0.0
        self.frame_count = 0
        self.min_frame_interval = 1.0 / max(4.0, fps)
        self.lock = threading.Lock()

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.2f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(abs_path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> bool:
        now = time.time()
        with self.lock:
            if self.proc.poll() is not None or self.proc.stdin is None:
                return False
            if (now - self.last_write_ts) < self.min_frame_interval:
                return True

            out = frame
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                out = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

            try:
                self.proc.stdin.write(out.tobytes())
                self.last_write_ts = now
                self.frame_count += 1
                return True
            except Exception:
                return False

    def close(self) -> Optional[dict]:
        with self.lock:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=8.0)
            except Exception:
                self.proc.kill()

        if not self.abs_path.exists():
            return None

        size_bytes = self.abs_path.stat().st_size
        if size_bytes <= 0:
            return None

        elapsed = max(0.0, time.time() - self.started_at)
        calc_duration = round(self.frame_count / max(1.0, self.fps), 1)
        duration_sec = max(calc_duration, round(elapsed, 1)) if self.frame_count > 0 else round(elapsed, 1)

        return {
            "filename": self.abs_path.name,
            "extension": self.abs_path.suffix.lower(),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "duration_sec": duration_sec,
        }


class FFmpegRecorder:
    def __init__(self, clips_dir: str = "storage/clips"):
        self.clips_dir = Path(clips_dir)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self._writers: Dict[str, _ClipWriter] = {}
        self._lock = threading.Lock()

    def start_clip(
        self, event_id: str, width: int, height: int, fps: float = 12.0
    ) -> Optional[str]:
        even_w = width if width % 2 == 0 else width - 1
        even_h = height if height % 2 == 0 else height - 1
        if even_w < 64 or even_h < 64:
            return None

        filename = f"{event_id}.mp4"
        abs_path = self.clips_dir / filename
        rel_path = f"clips/{filename}"

        try:
            writer = _ClipWriter(event_id, abs_path, rel_path, even_w, even_h, fps)
            with self._lock:
                self._writers[event_id] = writer
            return rel_path
        except Exception as exc:
            logger.error(f"No se pudo iniciar FFmpeg para {event_id}: {exc}")
            return None

    def write_frame(self, event_id: str, frame: np.ndarray) -> bool:
        with self._lock:
            writer = self._writers.get(event_id)
        if not writer:
            return False
        return writer.write(frame)

    def stop_clip(self, event_id: str) -> Optional[dict]:
        with self._lock:
            writer = self._writers.pop(event_id, None)
        if not writer:
            return None
        return writer.close()

    def stop_all(self) -> None:
        with self._lock:
            writers = list(self._writers.values())
            self._writers.clear()
        for w in writers:
            w.close()