from dataclasses import dataclass
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import cv2
from core.interfaces import INotifier, IRecorder
from core.storage_manager import StorageManager
from database.repositories import SQLiteEventRepository
from domain.models import CameraConfig, Detection, DetectionEvent

logger = logging.getLogger("EventManager")

EVENT_TYPE_RANK = {
    "motion": 0,
    "animal": 1,
    "unidentified": 2,
    "known": 3,
    "household": 4,
    "dangerous": 5,
}


@dataclass
class _ActiveEventSession:
    event_id: str
    cam_id: str
    start_ts: float
    last_seen_ts: float
    event_type: str
    max_confidence: float
    has_identified_face: bool
    notified: bool
    record_clip: bool


class EventManager:
    def __init__(
        self,
        configs: Dict[str, CameraConfig],
        repository: SQLiteEventRepository,
        recorder: IRecorder,
        notifiers: List[INotifier],
        storage_manager: StorageManager,
        snapshots_dir: str,
        clips_dir: str,
    ):
        self._configs = configs
        self._repo = repository
        self._recorder = recorder
        self._notifiers = notifiers
        self._storage = storage_manager
        self._snapshots_dir = Path(snapshots_dir)
        self._clips_dir = Path(clips_dir)
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._clips_dir.mkdir(parents=True, exist_ok=True)

        self._active_sessions: Dict[str, _ActiveEventSession] = {}
        self._lock = threading.Lock()

        threading.Thread(target=self._reaper_loop, name="event-reaper", daemon=True).start()

    def update_configs(self, configs: Dict[str, CameraConfig]) -> None:
        self._configs = configs

    def is_event_active(self, event_id: str) -> bool:
        with self._lock:
            return any(s.event_id == event_id for s in self._active_sessions.values())

    def clear_all_sessions(self) -> None:
        with self._lock:
            self._active_sessions.clear()

    def _reaper_loop(self) -> None:
        while True:
            time.sleep(1.0)
            now = time.time()
            to_close: List[tuple[str, _ActiveEventSession]] = []

            with self._lock:
                for cam_id, session in list(self._active_sessions.items()):
                    cfg = self._configs.get(cam_id)
                    absence_timeout = max(
                        30.0, float(cfg.detection.post_detection_sec) if cfg else 30.0
                    )
                    if (now - session.last_seen_ts) >= absence_timeout:
                        if session.record_clip and self._recorder.is_recording_event(
                            session.event_id
                        ):
                            continue
                        to_close.append((cam_id, session))
                        self._active_sessions.pop(cam_id, None)

            for cam_id, session in to_close:
                logger.info(
                    f"[{cam_id}] Episodio único cerrado ({session.event_id}) tras ausencia."
                )
                if not session.record_clip:
                    self._repo.update_clip_status(session.event_id, "disabled")

    @staticmethod
    def _classify_detections(
        cfg: CameraConfig, detections: List[Detection]
    ) -> tuple[str, bool, bool]:
        if not detections:
            return "motion", True, False

        cats = [getattr(d, "category", "unidentified") for d in detections]
        has_named_face = any(
            d.class_id == 0
            and d.person_name
            and not d.person_name.startswith("Desconocido")
            for d in detections
        )

        if "dangerous" in cats:
            return "dangerous", True, has_named_face
        if "unidentified" in cats:
            return "unidentified", True, has_named_face
        if "known" in cats:
            return "known", True, has_named_face
        if "household" in cats:
            should_notify = not cfg.detection.notify_only_unknown
            return "household", should_notify, has_named_face
        if "animal" in cats:
            should_notify = not cfg.detection.notify_only_unknown
            return "animal", should_notify, False
        return "motion", True, False

    def handle_detections(
        self, cam_id: str, ann_frame, detections: List[Detection], motion: bool
    ) -> None:
        cfg = self._configs.get(cam_id)
        if not cfg:
            return

        event_type, should_notify, has_named_face = self._classify_detections(cfg, detections)
        max_conf = max((d.confidence for d in detections), default=0.0)
        person_count = sum(1 for d in detections if d.class_id == 0)
        now = time.time()

        absence_timeout = max(30.0, float(cfg.detection.post_detection_sec))
        max_episode_sec = max(300.0, float(cfg.detection.max_clip_duration_sec))

        with self._lock:
            existing = self._active_sessions.get(cam_id)
            if existing is not None:
                is_still_within_window = (now - existing.last_seen_ts) < absence_timeout and (
                    now - existing.start_ts
                ) < max_episode_sec
                is_clip_still_running = existing.record_clip and self._recorder.is_recording_event(
                    existing.event_id
                )

                if is_still_within_window or is_clip_still_running:
                    existing.last_seen_ts = now
                    if existing.record_clip:
                        self._recorder.keep_alive(cam_id)

                    old_rank = EVENT_TYPE_RANK.get(existing.event_type, 0)
                    new_rank = EVENT_TYPE_RANK.get(event_type, 0)
                    better_identity = (new_rank > old_rank) or (
                        not existing.has_identified_face and has_named_face
                    )
                    better_confidence = (new_rank == old_rank) and (
                        max_conf > existing.max_confidence + 0.06
                    )

                    should_upgrade_snapshot = better_identity or better_confidence
                    if should_upgrade_snapshot:
                        if new_rank > old_rank:
                            existing.event_type = event_type
                        existing.max_confidence = max(existing.max_confidence, max_conf)
                        if has_named_face:
                            existing.has_identified_face = True

                    trigger_late_alert = (
                        should_notify
                        and not existing.notified
                        and existing.event_type in ("dangerous", "unidentified", "known")
                    )
                    if trigger_late_alert:
                        existing.notified = True

                    target_event_id = existing.event_id
                    updated_type = existing.event_type
                    updated_conf = existing.max_confidence
                else:
                    existing = None

            if existing is None:
                event_id = (
                    f"{cam_id}_{datetime.fromtimestamp(now).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
                )
                want_clip = bool(cfg.detection.record_clip)
                session = _ActiveEventSession(
                    event_id=event_id,
                    cam_id=cam_id,
                    start_ts=now,
                    last_seen_ts=now,
                    event_type=event_type,
                    max_confidence=max_conf,
                    has_identified_face=has_named_face,
                    notified=should_notify,
                    record_clip=want_clip,
                )
                self._active_sessions[cam_id] = session
                target_event_id = event_id
                updated_type = event_type
                updated_conf = max_conf
                should_upgrade_snapshot = False
                trigger_late_alert = False

        snap_rel = f"snapshots/{target_event_id}.jpg"
        snap_abs = str(self._snapshots_dir / f"{target_event_id}.jpg")

        if existing is not None:
            if should_upgrade_snapshot:
                cv2.imwrite(snap_abs, ann_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                self._repo.update_event_details(
                    target_event_id,
                    updated_type,
                    updated_conf,
                    person_count,
                    detections,
                )
            if trigger_late_alert:
                ev_alert = DetectionEvent(
                    target_event_id,
                    cam_id,
                    cfg.name,
                    updated_type,
                    now,
                    updated_conf,
                    person_count,
                    detections,
                    snap_rel,
                    None,
                    None,
                )
                for n in self._notifiers:
                    threading.Thread(target=n.notify, args=(ev_alert,), daemon=True).start()
            return

        cv2.imwrite(snap_abs, ann_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        event = DetectionEvent(
            target_event_id,
            cam_id,
            cfg.name,
            updated_type,
            now,
            updated_conf,
            person_count,
            detections,
            snap_rel,
            None,
            None,
        )
        self._repo.save(event, clip_status="recording" if want_clip else "disabled")

        if want_clip:
            clip_rel = f"clips/{target_event_id}.mp4"
            clip_abs = str(self._clips_dir / f"{target_event_id}.mp4")

            def on_complete(path: str):
                sz = os.path.getsize(path) if os.path.exists(path) else 0
                self._repo.update_video_meta(target_event_id, clip_rel, sz)
                self._storage.enforce_quota()

            def on_failed():
                self._repo.update_clip_status(target_event_id, "failed")

            self._recorder.start_recording(
                cam_id,
                cfg.rtsp_url,
                clip_abs,
                max(30, int(cfg.detection.post_detection_sec)),
                max(60, int(cfg.detection.max_clip_duration_sec)),
                on_complete,
                event_id=target_event_id,
                on_failed=on_failed,
            )

        if should_notify:
            for n in self._notifiers:
                threading.Thread(target=n.notify, args=(event,), daemon=True).start()