from collections import deque
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Optional
from core.interfaces import IRecorder

logger = logging.getLogger("FFmpegRecorder")


@dataclass
class _RecordingSession:
    camera_id: str
    event_id: str
    output_path: str
    proc: subprocess.Popen
    start_ts: float
    last_activity_ts: float
    post_detection_sec: int
    max_duration_sec: int
    on_complete: Optional[Callable[[str], None]] = None
    on_failed: Optional[Callable[[], None]] = None
    stderr_tail: Deque[str] = field(default_factory=lambda: deque(maxlen=15))


class FFmpegRecorder(IRecorder):
    def __init__(self, clips_dir: str):
        self.clips_dir = Path(clips_dir)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: Dict[str, _RecordingSession] = {}
        self._lock = threading.Lock()
        self._stopping = False

    def is_recording_event(self, event_id: str) -> bool:
        with self._lock:
            return any(
                s.event_id == event_id and s.proc.poll() is None
                for s in self._sessions.values()
            )

    def keep_alive(self, camera_id: str) -> bool:
        with self._lock:
            session = self._sessions.get(camera_id)
            if session and session.proc.poll() is None:
                session.last_activity_ts = time.time()
                return True
            return False

    def stop_camera(self, camera_id: str) -> None:
        with self._lock:
            session = self._sessions.get(camera_id)
        if session:
            self._finalize_process(session.proc)

    def stop_all(self) -> None:
        self._stopping = True
        with self._lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            self._finalize_process(s.proc)

    @staticmethod
    def _finalize_process(proc: subprocess.Popen) -> None:
        try:
            if proc.poll() is None and proc.stdin:
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
                proc.wait(timeout=8.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    @staticmethod
    def _drain_stderr(session: _RecordingSession) -> None:
        if not session.proc.stderr:
            return
        try:
            for raw_line in iter(session.proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    session.stderr_tail.append(line)
        except Exception:
            pass

    def start_recording(
        self,
        camera_id: str,
        rtsp_url: str,
        output_path: str,
        post_detection_sec: int = 30,
        max_duration_sec: int = 600,
        on_complete: Optional[Callable[[str], None]] = None,
        event_id: str = "",
        on_failed: Optional[Callable[[], None]] = None,
    ) -> bool:
        if self._stopping or self.keep_alive(camera_id):
            return False
        hold_sec = max(30, int(post_detection_sec))
        max_sec = max(60, int(max_duration_sec))
        with self._lock:
            if camera_id in self._sessions:
                return False
            cmd = [
                "ffmpeg",
                "-y",
                "-fflags",
                "+genpts",
                "-rtsp_transport",
                "tcp",
                "-i",
                rtsp_url,
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-movflags",
                "+faststart",
                output_path,
            ]
            kwargs = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            try:
                proc = subprocess.Popen(cmd, **kwargs)
                now = time.time()
                session = _RecordingSession(
                    camera_id,
                    event_id,
                    output_path,
                    proc,
                    now,
                    now,
                    hold_sec,
                    max_sec,
                    on_complete,
                    on_failed,
                )
                self._sessions[camera_id] = session
            except Exception as exc:
                logger.error(f"[{camera_id}] Error iniciando FFmpeg: {exc}")
                if on_failed:
                    on_failed()
                return False

        logger.info(f"[{camera_id}] Grabación iniciada (espera={hold_sec}s) -> {output_path}")
        threading.Thread(target=self._drain_stderr, args=(session,), daemon=True).start()
        threading.Thread(target=self._watchdog_loop, args=(session,), daemon=True).start()
        return True

    def _watchdog_loop(self, session: _RecordingSession) -> None:
        cam_id = session.camera_id
        try:
            while not self._stopping:
                time.sleep(0.5)
                if session.proc.poll() is not None:
                    break
                now = time.time()
                if (now - session.last_activity_ts) >= session.post_detection_sec or (
                    now - session.start_ts
                ) >= session.max_duration_sec:
                    self._finalize_process(session.proc)
                    break

            session.proc.wait(timeout=5.0)
            if os.path.exists(session.output_path) and os.path.getsize(session.output_path) > 0:
                logger.info(f"[{cam_id}] Clip cerrado correctamente: {session.output_path}")
                if session.on_complete:
                    session.on_complete(session.output_path)
            else:
                tail = " | ".join(session.stderr_tail)
                logger.error(f"[{cam_id}] Clip vacío o fallido. FFmpeg: {tail}")
                if session.on_failed:
                    session.on_failed()
        except Exception as exc:
            logger.warning(f"[{cam_id}] Error finalizando clip: {exc}")
            if session.on_failed:
                session.on_failed()
        finally:
            with self._lock:
                self._sessions.pop(cam_id, None)