import logging
import os
import threading
import urllib.request
from typing import Dict
from core.auto_tracker import AutoTracker
from core.camera_worker import CameraWorker
from core.face_identifier import FaceIdentifier
from core.inference_engine import InferenceEngine
from core.interfaces import IPTZController, IVideoSource
from core.ptz_controller import ONVIFPTZController
from core.recorder import FFmpegRecorder
from core.storage_manager import StorageManager
from database.bootstrapper import DatabaseBootstrapper
from database.connection import SQLiteConnectionManager
from database.repositories import (
    SQLiteCameraRepository,
    SQLiteEventRepository,
    SQLiteFaceRepository,
    SQLiteSettingsRepository,
)
from domain.models import CameraConfig
from events.event_manager import EventManager
from events.notifiers import ConsoleNotifier, TelegramNotifier, WebhookNotifier

logger = logging.getLogger("NVROrchestrator")


class NVROrchestrator:
    def __init__(self):
        self.conn_mgr = SQLiteConnectionManager()
        DatabaseBootstrapper.bootstrap(self.conn_mgr)

        self.stg_repo = SQLiteSettingsRepository(self.conn_mgr)
        self.cam_repo = SQLiteCameraRepository(self.conn_mgr)
        self.evt_repo = SQLiteEventRepository(self.conn_mgr)
        self.fac_repo = SQLiteFaceRepository(self.conn_mgr)

        self.settings = self.stg_repo.get_global()
        camera_list = self.cam_repo.get_all(only_enabled=True)

        self.configs: Dict[str, CameraConfig] = {c.id: c for c in camera_list}
        self.workers: Dict[str, IVideoSource] = {}
        self.ptz_controllers: Dict[str, IPTZController] = {}
        self._reload_lock = threading.Lock()
        self.is_stopping = False

        stg = self.settings.storage
        self.recorder = FFmpegRecorder(clips_dir=stg.get("clips_dir", "storage/clips"))
        self.storage_manager = StorageManager(self.settings, self.evt_repo)

        nots = [ConsoleNotifier()]
        nf = self.settings.notifications
        if nf.get("webhook_enabled"):
            nots.append(WebhookNotifier(nf["webhook_url"]))
        if nf.get("telegram_enabled"):
            nots.append(TelegramNotifier(nf["telegram_bot_token"], nf["telegram_chat_id"]))

        self.event_manager = EventManager(
            self.configs,
            self.evt_repo,
            self.recorder,
            nots,
            self.storage_manager,
            stg.get("snapshots_dir", "storage/snapshots"),
            stg.get("clips_dir", "storage/clips"),
        )

        for c in camera_list:
            self.workers[c.id] = CameraWorker(c)
            self.ptz_controllers[c.id] = ONVIFPTZController(c)

        frame_getters = {cid: w.get_frame for cid, w in self.workers.items()}
        self.auto_tracker = AutoTracker(self.configs, self.ptz_controllers, frame_getters)
        inf = self.settings.inference

        models_d = "storage/models"
        self.face_identifier = FaceIdentifier(
            self.fac_repo,
            models_d,
            "storage/faces/thumbs",
            inf["face_recognition"]["cosine_threshold"],
        )

        yolo_path = os.path.join(models_d, inf["model_path"])
        if not os.path.exists(yolo_path):
            os.makedirs(models_d, exist_ok=True)
            logger.info(f"Descargando YOLOv11 {inf['model_path']} a {models_d}...")
            urllib.request.urlretrieve(
                f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{inf['model_path']}",
                yolo_path,
            )

        self.inference_engine = InferenceEngine(
            yolo_path,
            inf.get("width", 640),
            inf.get("height", 360),
            inf.get("loop_delay_sec", 0.02),
            self.workers,
            self.configs,
            self.auto_tracker,
            self.face_identifier,
            self.event_manager.handle_detections,
        )

    def start(self) -> None:
        logger.info(f"Iniciando Sentinel NVR (SQLite Mode) con {len(self.configs)} cámara(s)...")
        self.storage_manager.enforce_quota()
        for w in self.workers.values():
            w.start()
        self.inference_engine.start()

    def reconnect_camera(self, cam_id: str) -> bool:
        """Reinicia únicamente el worker RTSP de la cámara indicada."""
        with self._reload_lock:
            cfg = self.configs.get(cam_id)
            if not cfg:
                return False

            old_worker = self.workers.get(cam_id)
            if old_worker is not None:
                old_worker.stop()

            new_worker = CameraWorker(cfg)
            new_worker.start()
            self.workers[cam_id] = new_worker

            frame_getters = {cid: w.get_frame for cid, w in self.workers.items()}
            self.auto_tracker.update_references(self.configs, self.ptz_controllers, frame_getters)
            self.inference_engine.update_references(self.workers, self.configs)
            logger.info(f"[{cam_id}] Reconexión RTSP manual ejecutada.")
            return True

    def reload_cameras(self) -> None:
        """Recarga cámaras en caliente SIN cortar el stream RTSP si la URL no cambió."""
        with self._reload_lock:
            active_list = self.cam_repo.get_all(only_enabled=True)
            new_configs = {c.id: c for c in active_list}

            for cam_id, old_worker in list(self.workers.items()):
                new_cfg = new_configs.get(cam_id)
                if not new_cfg or getattr(old_worker, "rtsp_url", None) != new_cfg.rtsp_url:
                    old_worker.stop()
                    self.workers.pop(cam_id, None)

            new_workers: Dict[str, IVideoSource] = {}
            new_ptz: Dict[str, IPTZController] = {}
            for c in active_list:
                existing_w = self.workers.get(c.id)
                if existing_w is not None:
                    existing_w.config = c
                    existing_w.name = c.name
                    new_workers[c.id] = existing_w
                else:
                    w = CameraWorker(c)
                    w.start()
                    new_workers[c.id] = w

                old_cfg = self.configs.get(c.id)
                existing_ptz = self.ptz_controllers.get(c.id)
                same_ptz_conn = (
                    old_cfg is not None
                    and existing_ptz is not None
                    and old_cfg.ptz.enabled == c.ptz.enabled
                    and old_cfg.ptz.host == c.ptz.host
                    and old_cfg.ptz.port == c.ptz.port
                    and old_cfg.ptz.user == c.ptz.user
                    and old_cfg.ptz.password == c.ptz.password
                )
                if same_ptz_conn:
                    existing_ptz.cfg = c.ptz
                    new_ptz[c.id] = existing_ptz
                else:
                    new_ptz[c.id] = ONVIFPTZController(c)

            self.configs = new_configs
            self.workers = new_workers
            self.ptz_controllers = new_ptz
            frame_getters = {cid: w.get_frame for cid, w in new_workers.items()}
            self.event_manager.update_configs(new_configs)
            self.auto_tracker.update_references(new_configs, new_ptz, frame_getters)
            self.inference_engine.update_references(new_workers, new_configs)

    def shutdown(self) -> None:
        if getattr(self, "_shutting_down", False):
            return
        self._shutting_down = True
        self.is_stopping = True
        self.inference_engine.stop()
        self.recorder.stop_all()
        for w in self.workers.values():
            w.stop()
        self.conn_mgr.close_all()
