from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional
import uuid
import cv2
import numpy as np
from core.recorder import FFmpegRecorder
from core.storage_manager import StorageManager
from database.repositories import SQLiteEventRepository
from domain.models import CameraConfig, Detection

logger = logging.getLogger("EventManager")

SEVERITY_RANK = {
    "dangerous": 4,
    "unidentified": 3,
    "known": 2,
    "household": 1,
    "motion": 0,
}


@dataclass
class _ActiveRecording:
    event_id: str
    camera_id: str
    started_at: float
    deadline_ts: float
    max_end_ts: float
    event_type: str
    person_count: int
    max_confidence: float
    detected_names: List[str] = field(default_factory=list)
    snapshot_abs: Optional[Path] = None


class EventManager:
    def __init__(
        self,
        configs: Dict[str, CameraConfig],
        evt_repo: SQLiteEventRepository,
        recorder: FFmpegRecorder,
        notifiers: list,
        storage_manager: StorageManager,
        snapshots_dir: str = "storage/snapshots",
        clips_dir: str = "storage/clips",
    ):
        self.configs = configs
        self.evt_repo = evt_repo
        self.recorder = recorder
        self.notifiers = notifiers
        self.storage_manager = storage_manager
        self.snapshots_dir = Path(snapshots_dir)
        self.clips_dir = Path(clips_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._active_recordings: Dict[str, _ActiveRecording] = {}
        self._last_event_ts: Dict[str, float] = {}
        self._last_notify_ts: Dict[str, float] = {}
        self._running = True

        self._watchdog = threading.Thread(
            target=self._watchdog_loop, name="clip-watchdog", daemon=True
        )
        self._watchdog.start()

    def update_configs(self, configs: Dict[str, CameraConfig]) -> None:
        with self._lock:
            self.configs = configs

    def is_recording(self, cam_id: str) -> bool:
        with self._lock:
            return cam_id in self._active_recordings

    def feed_active_frame(self, cam_id: str, frame: np.ndarray) -> None:
        """Alimenta fotogramas continuos al MP4 mientras la grabación esté abierta."""
        with self._lock:
            rec = self._active_recordings.get(cam_id)
            event_id = rec.event_id if rec else None
        if event_id:
            self.recorder.write_frame(event_id, frame)

    def _classify_detections(
        self, detections: List[Detection], is_motion_only: bool
    ) -> tuple[str, int, float, List[str]]:
        if is_motion_only or not detections:
            return "motion", 0, 0.50, []

        top_det = max(detections, key=lambda d: SEVERITY_RANK.get(d.category or "unidentified", 0))
        event_type = top_det.category or "unidentified"
        person_count = len(detections)
        max_conf = max(float(d.confidence) for d in detections)
        names = list(
            dict.fromkeys(
                d.person_name
                for d in detections
                if d.person_name and d.person_name != "Desconocido"
            )
        )
        return event_type, person_count, round(max_conf, 3), names

    def handle_detections(
        self,
        cam_id: str,
        annotated_frame: np.ndarray,
        detections: List[Detection],
        is_motion_only: bool,
    ) -> None:
        cfg = self.configs.get(cam_id)
        if not cfg:
            return

        now = time.time()
        det_cfg = cfg.detection
        hold_sec = max(30.0, float(det_cfg.post_detection_sec))
        max_clip_sec = max(60.0, float(det_cfg.max_clip_duration_sec))

        event_type, person_count, max_conf, names = self._classify_detections(
            detections, is_motion_only
        )

        # 1. Si ya hay grabación activa en esta cámara: extender 30s y continuar el mismo video
        with self._lock:
            active = self._active_recordings.get(cam_id)
            if active is not None:
                active.deadline_ts = min(active.max_end_ts, now + hold_sec)
                should_upgrade = False

                if SEVERITY_RANK.get(event_type, 0) > SEVERITY_RANK.get(active.event_type, 0):
                    active.event_type = event_type
                    should_upgrade = True
                if person_count > active.person_count:
                    active.person_count = person_count
                    should_upgrade = True
                if max_conf > active.max_confidence:
                    active.max_confidence = max_conf
                    should_upgrade = True
                for n in names:
                    if n not in active.detected_names:
                        active.detected_names.append(n)
                        should_upgrade = True

                event_id = active.event_id
                snap_abs = active.snapshot_abs
                upgrade_payload = (
                    {
                        "event_type": active.event_type,
                        "person_count": active.person_count,
                        "max_confidence": active.max_confidence,
                        "detected_names": list(active.detected_names),
                    }
                    if should_upgrade
                    else None
                )
            else:
                event_id = None
                snap_abs = None
                upgrade_payload = None

        if event_id is not None:
            self.recorder.write_frame(event_id, annotated_frame)
            if upgrade_payload:
                if snap_abs is not None:
                    cv2.imwrite(str(snap_abs), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                self.evt_repo.update_event_details(event_id, upgrade_payload)
            return

        # 2. Nueva detección sin grabación activa
        cooldown = max(2.0, float(det_cfg.cooldown_seconds))
        if not det_cfg.record_clip:
            last_ev = self._last_event_ts.get(cam_id, 0.0)
            if (now - last_ev) < cooldown:
                return

        self._last_event_ts[cam_id] = now
        new_event_id = f"evt_{int(now)}_{uuid.uuid4().hex[:6]}"
        snap_filename = f"{new_event_id}.jpg"
        snap_abs_path = self.snapshots_dir / snap_filename
        snap_rel_path = f"snapshots/{snap_filename}"
        cv2.imwrite(str(snap_abs_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        clip_rel_path: Optional[str] = None
        clip_status = "disabled"

        if det_cfg.record_clip:
            fh, fw = annotated_frame.shape[:2]
            started_rel = self.recorder.start_clip(new_event_id, fw, fh, fps=12.0)
            if started_rel:
                clip_rel_path = started_rel
                clip_status = "recording"
                self.recorder.write_frame(new_event_id, annotated_frame)
                with self._lock:
                    self._active_recordings[cam_id] = _ActiveRecording(
                        event_id=new_event_id,
                        camera_id=cam_id,
                        started_at=now,
                        deadline_ts=now + hold_sec,
                        max_end_ts=now + max_clip_sec,
                        event_type=event_type,
                        person_count=person_count,
                        max_confidence=max_conf,
                        detected_names=list(names),
                        snapshot_abs=snap_abs_path,
                    )
                logger.info(
                    f"[{cam_id}] Grabación iniciada ({new_event_id}) · tipo={event_type} · espera={int(hold_sec)}s"
                )
            else:
                clip_status = "failed"

        event_record = {
            "event_id": new_event_id,
            "camera_id": cam_id,
            "camera_name": cfg.name,
            "event_type": event_type,
            "timestamp": now,
            "max_confidence": max_conf,
            "person_count": person_count,
            "detected_names": names,
            "snapshot_path": snap_rel_path,
            "clip_path": clip_rel_path,
            "clip_status": clip_status,
            "video_meta": None,
        }
        self.evt_repo.save_event(event_record)

        # Notificaciones (con enfriamiento para no saturar)
        should_notify = True
        if det_cfg.notify_only_unknown and event_type not in {"unidentified", "dangerous"}:
            should_notify = False

        if should_notify and (now - self._last_notify_ts.get(cam_id, 0.0)) >= cooldown:
            self._last_notify_ts[cam_id] = now
            for notifier in self.notifiers:
                try:
                    notifier.notify(event_record, str(snap_abs_path))
                except Exception:
                    pass

    def _watchdog_loop(self) -> None:
        while self._running:
            now = time.time()
            expired: List[_ActiveRecording] = []

            with self._lock:
                for cam_id, rec in list(self._active_recordings.items()):
                    if now >= rec.deadline_ts or now >= rec.max_end_ts:
                        expired.append(self._active_recordings.pop(cam_id))

            for rec in expired:
                video_meta = self.recorder.stop_clip(rec.event_id)
                status = "ready" if video_meta else "failed"
                self.evt_repo.update_event_clip(rec.event_id, status, video_meta)
                logger.info(
                    f"[{rec.camera_id}] Grabación cerrada tras {int(hold_elapsed := now - rec.started_at)}s "
                    f"({rec.event_id}, estado={status}, meta={video_meta})"
                )
                self.storage_manager.enforce_quota()

            time.sleep(0.5)