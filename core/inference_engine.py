import logging
import threading
import time
from typing import Callable, Dict, List
import cv2
import numpy as np
from ultralytics import YOLO
from core.auto_tracker import AutoTracker
from core.face_identifier import FaceIdentifier, IdentifiedFace
from core.interfaces import IVideoSource
from core.motion_detector import MotionDetector
from domain.models import BoundingBox, CameraConfig, Detection

logger = logging.getLogger("InferenceEngine")

ANIMAL_CLASS_NAMES: Dict[int, str] = {
    14: "Ave",
    15: "Gato",
    16: "Perro",
    17: "Caballo",
    18: "Oveja",
    19: "Vaca",
    20: "Elefante",
    21: "Oso",
    22: "Cebra",
    23: "Jirafa",
}

CATEGORY_COLORS_BGR = {
    "household": (80, 230, 0),     # Verde
    "known": (255, 160, 0),        # Azul
    "unidentified": (0, 180, 255), # Ámbar
    "dangerous": (0, 0, 255),      # Rojo
    "animal": (220, 120, 255),     # Violeta
}

CATEGORY_PRIORITY = {
    "dangerous": 5,
    "unidentified": 4,
    "known": 3,
    "household": 2,
    "animal": 1,
}

PERSON_CONFIRM_STREAK = 2
ANIMAL_CONFIRM_STREAK = 3
MOTION_CONFIRM_STREAK = 4


class InferenceEngine:
    def __init__(
        self,
        model_path: str,
        inf_width: int,
        inf_height: int,
        loop_delay_sec: float,
        workers: Dict[str, IVideoSource],
        configs: Dict[str, CameraConfig],
        auto_tracker: AutoTracker,
        face_identifier: FaceIdentifier,
        on_detections: Callable[[str, np.ndarray, List[Detection], bool], None],
    ):
        logger.info(f"Cargando modelo YOLO: {model_path}")
        self._model = YOLO(model_path)
        self._inf_w = inf_width
        self._inf_h = inf_height
        self._loop_delay = loop_delay_sec
        self._workers = workers
        self._configs = configs
        self._tracker = auto_tracker
        self._face_identifier = face_identifier
        self._on_detections = on_detections
        self._motion_detectors = {
            cam_id: MotionDetector(cfg.detection.min_motion_area)
            for cam_id, cfg in configs.items()
        }
        self._confirm_streak: Dict[str, int] = {}
        self._last_frame_seq: Dict[str, int] = {}
        self._running = False
        self._thread = None

    def update_references(
        self, workers: Dict[str, IVideoSource], configs: Dict[str, CameraConfig]
    ) -> None:
        self._workers = workers
        self._configs = configs
        self._motion_detectors = {
            cam_id: MotionDetector(cfg.detection.min_motion_area)
            for cam_id, cfg in configs.items()
        }
        active_ids = set(configs.keys())
        self._last_frame_seq = {k: v for k, v in self._last_frame_seq.items() if k in active_ids}
        self._confirm_streak = {k: v for k, v in self._confirm_streak.items() if k in active_ids}

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="yolo-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    @staticmethod
    def _point_in_roi(point, polygon) -> bool:
        if not polygon or len(polygon) < 3:
            return True
        pts = np.array(polygon, dtype=np.int32)
        return cv2.pointPolygonTest(pts, (float(point[0]), float(point[1])), False) >= 0

    def _run_loop(self) -> None:
        while self._running:
            processed_any = False
            current_workers = list(self._workers.items())
            for cam_id, worker in current_workers:
                try:
                    cfg = self._configs.get(cam_id)
                    if not cfg or not worker.is_connected:
                        continue

                    if hasattr(worker, "get_frame_with_seq"):
                        hd, seq = worker.get_frame_with_seq()
                        if hd is None or seq == self._last_frame_seq.get(cam_id, -1):
                            continue
                        self._last_frame_seq[cam_id] = seq
                        small = cv2.resize(
                            hd, (self._inf_w, self._inf_h), interpolation=cv2.INTER_LINEAR
                        )
                    else:
                        small = worker.get_inference_frame(self._inf_w, self._inf_h)
                        hd = worker.get_frame()
                        if small is None or hd is None:
                            continue

                    processed_any = True
                    self._tracker.ensure_home_snapshot(cam_id, hd)

                    hd_h, hd_w = hd.shape[:2]
                    det_cfg = cfg.detection
                    target_classes = det_cfg.classes if det_cfg.classes else [0]

                    results = self._model.predict(
                        small, classes=target_classes, conf=det_cfg.min_confidence, verbose=False
                    )

                    raw_boxes = []
                    for res in results:
                        for box in res.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            bbox_inf = BoundingBox(x1, y1, x2, y2)
                            if self._point_in_roi(bbox_inf.foot_point, det_cfg.roi_polygon):
                                cls_id = int(box.cls[0])
                                bbox_hd = bbox_inf.scale_to(self._inf_w, self._inf_h, hd_w, hd_h)
                                raw_boxes.append(
                                    (
                                        cls_id,
                                        res.names.get(cls_id, "objeto"),
                                        float(box.conf[0]),
                                        bbox_inf,
                                        bbox_hd,
                                    )
                                )

                    # Reconocimiento facial SOLO sobre cajas de personas (class_id == 0)
                    person_boxes_hd = [item[4] for item in raw_boxes if item[0] == 0]
                    identified_faces: List[IdentifiedFace] = (
                        self._face_identifier.identify_faces_in_frame(hd, person_boxes_hd)
                        if person_boxes_hd
                        else []
                    )

                    body_only_min_conf = max(float(det_cfg.min_confidence), 0.65)

                    valid: List[Detection] = []
                    for cls_id, label, conf, bbox_inf, bbox_hd in raw_boxes:
                        if cls_id != 0:
                            animal_label = ANIMAL_CLASS_NAMES.get(cls_id, str(label).capitalize())
                            valid.append(
                                Detection(
                                    class_id=cls_id,
                                    label=animal_label,
                                    confidence=conf,
                                    bbox_inf=bbox_inf,
                                    bbox_hd=bbox_hd,
                                    is_known=False,
                                    person_name=animal_label,
                                    category="animal",
                                    face_bbox_inf=None,
                                )
                            )
                            continue

                        matched_faces = [
                            f
                            for f in identified_faces
                            if (bbox_hd.x1 - int((f.face_bbox_hd.x2 - f.face_bbox_hd.x1) * 0.35))
                            <= f.face_bbox_hd.center[0]
                            <= (bbox_hd.x2 + int((f.face_bbox_hd.x2 - f.face_bbox_hd.x1) * 0.35))
                            and (bbox_hd.y1 - int((f.face_bbox_hd.y2 - f.face_bbox_hd.y1) * 0.65))
                            <= f.face_bbox_hd.center[1]
                            <= bbox_hd.y2
                        ]

                        if not matched_faces and conf < body_only_min_conf:
                            continue

                        face_box_inf = None
                        if matched_faces:
                            top_face = max(
                                matched_faces,
                                key=lambda f: (
                                    CATEGORY_PRIORITY.get(f.category, 0),
                                    f.face_bbox_hd.area,
                                ),
                            )
                            unique_names = list(dict.fromkeys(f.person_name for f in matched_faces))
                            person_name = ", ".join(unique_names)
                            is_known = any(f.is_known for f in matched_faces)
                            category = top_face.category
                            face_box_inf = top_face.face_bbox_hd.scale_to(
                                hd_w, hd_h, self._inf_w, self._inf_h
                            )
                        else:
                            person_name = "Desconocido"
                            is_known = False
                            category = "unidentified"

                        valid.append(
                            Detection(
                                class_id=cls_id,
                                label=label,
                                confidence=conf,
                                bbox_inf=bbox_inf,
                                bbox_hd=bbox_hd,
                                is_known=is_known,
                                person_name=person_name,
                                category=category,
                                face_bbox_inf=face_box_inf,
                            )
                        )

                    motion_box = None
                    if det_cfg.detect_motion and not valid:
                        detector = self._motion_detectors.get(cam_id)
                        if detector:
                            motion_box = detector.detect(small, det_cfg.roi_polygon)

                    has_activity = bool(valid) or (motion_box is not None)
                    if has_activity:
                        streak = min(10, self._confirm_streak.get(cam_id, 0) + 1)
                    else:
                        streak = 0
                    self._confirm_streak[cam_id] = streak

                    needs_overlay = bool(
                        valid
                        or identified_faces
                        or motion_box is not None
                        or (det_cfg.roi_polygon and len(det_cfg.roi_polygon) >= 3)
                    )
                    ann_hd = hd.copy() if needs_overlay else hd

                    if det_cfg.roi_polygon and len(det_cfg.roi_polygon) >= 3:
                        sx, sy = hd_w / float(self._inf_w), hd_h / float(self._inf_h)
                        pts = np.array(
                            [[int(x * sx), int(y * sy)] for x, y in det_cfg.roi_polygon],
                            dtype=np.int32,
                        )
                        cv2.polylines(ann_hd, [pts], isClosed=True, color=(255, 200, 0), thickness=2)

                    for d in valid:
                        b = d.bbox_hd
                        color = CATEGORY_COLORS_BGR.get(d.category or "unidentified", (0, 180, 255))
                        cv2.rectangle(ann_hd, (b.x1, b.y1), (b.x2, b.y2), color, 2)
                        cv2.putText(
                            ann_hd,
                            f"{d.person_name} ({d.confidence:.0%})",
                            (b.x1, max(20, b.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            color,
                            2,
                        )

                    for f in identified_faces:
                        fb = f.face_bbox_hd
                        fcolor = CATEGORY_COLORS_BGR.get(f.category, (0, 180, 255))
                        cv2.rectangle(ann_hd, (fb.x1, fb.y1), (fb.x2, fb.y2), fcolor, 2)

                    if motion_box is not None:
                        mb_hd = motion_box.scale_to(self._inf_w, self._inf_h, hd_w, hd_h)
                        cv2.rectangle(
                            ann_hd, (mb_hd.x1, mb_hd.y1), (mb_hd.x2, mb_hd.y2), (0, 215, 255), 2
                        )
                        cv2.putText(
                            ann_hd,
                            "Movimiento",
                            (mb_hd.x1, max(20, mb_hd.y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 215, 255),
                            2,
                        )

                    worker.set_annotated_frame(ann_hd)

                    person_dets = [d for d in valid if d.class_id == 0]
                    animal_dets = [d for d in valid if d.class_id != 0]

                    if person_dets and streak >= PERSON_CONFIRM_STREAK:
                        primary = max(
                            person_dets,
                            key=lambda x: (
                                CATEGORY_PRIORITY.get(x.category or "unidentified", 0),
                                x.bbox_inf.area,
                            ),
                        )
                        if primary.face_bbox_inf is not None:
                            self._tracker.track_target(
                                cam_id,
                                primary.face_bbox_inf,
                                self._inf_w,
                                self._inf_h,
                                target_mode="face",
                            )
                        else:
                            self._tracker.track_target(
                                cam_id,
                                primary.bbox_inf,
                                self._inf_w,
                                self._inf_h,
                                target_mode="person",
                            )
                        self._on_detections(cam_id, ann_hd, valid, False)
                    elif animal_dets and streak >= ANIMAL_CONFIRM_STREAK:
                        if getattr(det_cfg, "track_animals", False):
                            primary_animal = max(animal_dets, key=lambda x: x.bbox_inf.area)
                            self._tracker.track_target(
                                cam_id,
                                primary_animal.bbox_inf,
                                self._inf_w,
                                self._inf_h,
                                target_mode="motion",
                            )
                        else:
                            self._tracker.check_idle_return(cam_id)
                        self._on_detections(cam_id, ann_hd, valid, False)
                    elif motion_box is not None and streak >= 2:
                        self._tracker.track_target(
                            cam_id,
                            motion_box,
                            self._inf_w,
                            self._inf_h,
                            target_mode="motion",
                        )
                        if streak >= MOTION_CONFIRM_STREAK:
                            self._on_detections(cam_id, ann_hd, [], True)
                    else:
                        self._tracker.check_idle_return(cam_id)
                except Exception:
                    logger.exception(f"[{cam_id}] Error procesando fotograma en InferenceEngine")

            time.sleep(self._loop_delay if processed_any else 0.05)