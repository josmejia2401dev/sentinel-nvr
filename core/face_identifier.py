import logging
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from database.repositories import SQLiteFaceRepository
from domain.models import BoundingBox

logger = logging.getLogger("FaceIdentifier")

KNOWN_CATEGORIES = {"household", "known", "dangerous"}
MAX_MANUAL_EMBEDDINGS = 10
MAX_AUTO_EMBEDDINGS = 8
MANUAL_ANCHOR_MIN_SIM = 0.45
AUTO_LEARN_COOLDOWN_SEC = 15.0


@dataclass
class IdentifiedFace:
    profile_id: str
    person_name: str
    category: str
    is_known: bool
    confidence: float
    face_bbox_hd: BoundingBox


class FaceIdentifier:
    def __init__(
        self,
        repo: SQLiteFaceRepository,
        models_dir: str,
        thumbs_dir: str,
        cosine_threshold: float = 0.40,
    ):
        self.repo = repo
        self.models_dir = Path(models_dir)
        self.thumbs_dir = Path(thumbs_dir)
        self.cosine_threshold = cosine_threshold

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)

        self._detector = None
        self._recognizer = None
        self._manual_embeddings: Dict[str, np.ndarray] = {}
        self._auto_embeddings: Dict[str, np.ndarray] = {}
        self._profiles_cache: Dict[str, dict] = {}
        self._last_auto_learn_ts: Dict[str, float] = {}
        self._lock = threading.Lock()

        self._load_models()
        self.reload_known_faces()

    def _load_models(self) -> None:
        det_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        rec_url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        det_path = self.models_dir / "yunet.onnx"
        rec_path = self.models_dir / "sface.onnx"
        for url, path in [(det_url, det_path), (rec_url, rec_path)]:
            if not path.exists():
                urllib.request.urlretrieve(url, str(path))
        self._detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), 0.65, 0.3, 5000)
        self._recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    def reload_known_faces(self) -> int:
        pools = self.repo.get_embeddings_pools()
        profiles_map = {p["id"]: p for p in self.repo.get_all_profiles()}
        with self._lock:
            self._manual_embeddings = pools["manual"]
            self._auto_embeddings = pools["auto"]
            self._profiles_cache = profiles_map
            total = len(self._manual_embeddings) + len(self._auto_embeddings)
        logger.info(
            f"Pool facial cargado en RAM: {len(self._manual_embeddings)} manuales, "
            f"{len(self._auto_embeddings)} automáticos ({len(profiles_map)} perfiles)."
        )
        return total

    @staticmethod
    def _get_quality_score(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _resize_max(img: np.ndarray, max_size: int) -> np.ndarray:
        if img is None or img.size == 0:
            return img
        h, w = img.shape[:2]
        if max(h, w) <= max_size:
            return img.copy()
        scale = max_size / float(max(h, w))
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _crop_portrait(
        frame: np.ndarray, fx: int, fy: int, fw: int, fh: int, max_size: int = 256
    ) -> Tuple[np.ndarray, BoundingBox]:
        img_h, img_w = frame.shape[:2]
        pad_x = int(fw * 0.35)
        pad_y_top = int(fh * 0.45)
        pad_y_bot = int(fh * 0.30)

        cx1 = max(0, fx - pad_x)
        cy1 = max(0, fy - pad_y_top)
        cx2 = min(img_w, fx + fw + pad_x)
        cy2 = min(img_h, fy + fh + pad_y_bot)

        portrait = frame[cy1:cy2, cx1:cx2].copy()
        if portrait.size > 0 and max(portrait.shape[:2]) > max_size:
            ph, pw = portrait.shape[:2]
            scale = max_size / float(max(ph, pw))
            portrait = cv2.resize(
                portrait, (int(pw * scale), int(ph * scale)), interpolation=cv2.INTER_AREA
            )
        return portrait, BoundingBox(cx1, cy1, cx2, cy2)

    def _match_embedding(self, feat: np.ndarray) -> Tuple[Optional[str], float, str]:
        with self._lock:
            manual_items = list(self._manual_embeddings.items())
            auto_items = list(self._auto_embeddings.items())

        best_manual_pid: Optional[str] = None
        best_manual_score = 0.0
        for key, known_feat in manual_items:
            score = float(self._recognizer.match(feat, known_feat, cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_manual_score:
                best_manual_score = score
                best_manual_pid = key.split("::", 1)[0]

        if best_manual_score >= self.cosine_threshold and best_manual_pid:
            return best_manual_pid, best_manual_score, "manual"

        best_auto_pid: Optional[str] = None
        best_auto_score = 0.0
        for key, known_feat in auto_items:
            score = float(self._recognizer.match(feat, known_feat, cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_auto_score:
                best_auto_score = score
                best_auto_pid = key.split("::", 1)[0]

        if best_auto_score >= self.cosine_threshold and best_auto_pid:
            return best_auto_pid, best_auto_score, "auto"

        return None, max(best_manual_score, best_auto_score), "none"

    def _max_similarity_against_manual(self, profile_id: str, feat: np.ndarray) -> float:
        prefix = f"{profile_id}::"
        with self._lock:
            profile_manuals = [
                vec for key, vec in self._manual_embeddings.items() if key.startswith(prefix)
            ]
        if not profile_manuals:
            return -1.0
        return max(
            float(self._recognizer.match(feat, m_vec, cv2.FaceRecognizerSF_FR_COSINE))
            for m_vec in profile_manuals
        )

    def _save_thumb(self, filename: str, portrait: np.ndarray, quality: int = 92) -> str:
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        thumb_abs = self.thumbs_dir / filename
        cv2.imwrite(str(thumb_abs), portrait, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return f"faces/thumbs/{filename}"

    def identify_faces_in_frame(
        self, hd_frame: np.ndarray, person_boxes_hd: List[BoundingBox]
    ) -> List[IdentifiedFace]:
        if not person_boxes_hd or hd_frame is None or hd_frame.size == 0:
            return []

        hd_h, hd_w = hd_frame.shape[:2]
        with self._lock:
            self._detector.setScoreThreshold(0.68)
            self._detector.setInputSize((hd_w, hd_h))
            _, faces = self._detector.detect(hd_frame)

        if faces is None or len(faces) == 0:
            return []

        now = time.time()
        with self._lock:
            profiles = dict(self._profiles_cache)
        if not profiles:
            profiles = {p["id"]: p for p in self.repo.get_all_profiles()}
            with self._lock:
                self._profiles_cache = dict(profiles)

        identified: List[IdentifiedFace] = []

        for face in faces:
            det_score = float(face[-1])
            if det_score < 0.70:
                continue

            fx, fy, fw, fh = map(int, face[:4])
            if fw < 32 or fh < 32:
                continue

            fcx, fcy = fx + fw // 2, fy + fh // 2
            belongs_to_person = any(
                (b.x1 - int(fw * 0.40)) <= fcx <= (b.x2 + int(fw * 0.40))
                and (b.y1 - int(fh * 0.70)) <= fcy <= b.y2
                for b in person_boxes_hd
            )
            if not belongs_to_person:
                continue

            portrait, face_bbox = self._crop_portrait(hd_frame, fx, fy, fw, fh)
            if portrait.size == 0:
                continue

            quality = self._get_quality_score(portrait)
            if quality < 25.0:
                continue

            with self._lock:
                aligned = self._recognizer.alignCrop(hd_frame, face)
                feat = self._recognizer.feature(aligned)

            best_match_pid, best_score, match_source = self._match_embedding(feat)

            if best_score >= self.cosine_threshold and best_match_pid and best_match_pid in profiles:
                p = profiles[best_match_pid]
                p["last_seen"] = now
                p["seen_count"] = int(p.get("seen_count", 0)) + 1

                has_manual = int(p.get("manual_count", 0)) > 0
                last_learn = self._last_auto_learn_ts.get(p["id"], 0.0)
                cooldown_ok = (now - last_learn) >= AUTO_LEARN_COOLDOWN_SEC

                can_learn = False
                if p.get("auto_learn", True) and cooldown_ok and self.cosine_threshold <= best_score < 0.88:
                    if has_manual:
                        manual_sim = self._max_similarity_against_manual(p["id"], feat)
                        can_learn = manual_sim >= MANUAL_ANCHOR_MIN_SIM
                    else:
                        can_learn = match_source == "auto"

                if can_learn:
                    emb_id = f"emb_{uuid.uuid4().hex[:8]}"
                    thumb_rel = self._save_thumb(f"{best_match_pid}_{emb_id}.jpg", portrait, 92)
                    self.repo.save_embedding(
                        emb_id, best_match_pid, feat, thumb_rel, quality, source="auto"
                    )
                    self.repo.trim_source_embeddings(
                        best_match_pid, "auto", keep_limit=MAX_AUTO_EMBEDDINGS
                    )
                    self._last_auto_learn_ts[p["id"]] = now
                    self.reload_known_faces()
                    logger.info(
                        f"Captura automática guardada para '{p['name']}' (sim={best_score:.2f}, q={quality:.1f})."
                    )

                self.repo.update_profile(p["id"], {"last_seen": now, "seen_count": p["seen_count"]})
                identified.append(
                    IdentifiedFace(
                        profile_id=p["id"],
                        person_name=p["name"],
                        category=p["category"],
                        is_known=p["category"] in KNOWN_CATEGORIES,
                        confidence=best_score,
                        face_bbox_hd=face_bbox,
                    )
                )
            else:
                new_id = f"prof_{uuid.uuid4().hex[:8]}"
                emb_id = f"emb_{uuid.uuid4().hex[:8]}"
                thumb_rel = self._save_thumb(f"{new_id}_{emb_id}.jpg", portrait, 92)

                new_p = {
                    "id": new_id,
                    "name": f"Desconocido #{new_id[-4:].upper()}",
                    "category": "unidentified",
                    "notes": "",
                    "lives_in_house": False,
                    "relation_tag": "Visitante",
                    "auto_learn": True,
                    "created_at": now,
                    "last_seen": now,
                    "seen_count": 1,
                    "manual_count": 0,
                    "auto_count": 1,
                    "embedding_count": 1,
                }
                self.repo.save_profile(new_p)
                self.repo.save_embedding(emb_id, new_id, feat, thumb_rel, quality, source="auto")
                self._last_auto_learn_ts[new_id] = now
                with self._lock:
                    self._auto_embeddings[f"{new_id}::{emb_id}"] = feat
                    self._profiles_cache[new_id] = new_p
                profiles[new_id] = new_p
                logger.info(
                    f"Nuevo rostro desconocido registrado: {new_p['name']} (det={det_score:.2f}, q={quality:.1f})."
                )

                identified.append(
                    IdentifiedFace(
                        profile_id=new_id,
                        person_name=new_p["name"],
                        category="unidentified",
                        is_known=False,
                        confidence=0.0,
                        face_bbox_hd=face_bbox,
                    )
                )

        return identified

    def _detect_best_face_in_upload(self, img: np.ndarray) -> Optional[np.ndarray]:
        ih, iw = img.shape[:2]
        pad_x = int(iw * 0.45)
        pad_y = int(ih * 0.45)
        padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]

        with self._lock:
            self._detector.setScoreThreshold(0.58)
            self._detector.setInputSize((pw, ph))
            _, faces = self._detector.detect(padded)
            self._detector.setScoreThreshold(0.68)

        if faces is None or len(faces) == 0:
            return None

        valid_candidates = []
        for f in faces:
            score = float(f[-1])
            fx = float(f[0]) - pad_x
            fy = float(f[1]) - pad_y
            fw = float(f[2])
            fh = float(f[3])

            if score < 0.58 or fw < 36 or fh < 36:
                continue

            if fw < (iw * 0.22) or fh < (ih * 0.22):
                continue

            aspect = fw / max(1.0, fh)
            if not (0.55 <= aspect <= 1.65):
                continue

            unpadded = f.copy()
            unpadded[0] = fx
            unpadded[1] = fy
            for i in range(4, 14, 2):
                unpadded[i] -= pad_x
                unpadded[i + 1] -= pad_y

            area_score = (fw * fh) * score
            valid_candidates.append((area_score, unpadded))

        if not valid_candidates:
            return None

        valid_candidates.sort(key=lambda item: item[0], reverse=True)
        return valid_candidates[0][1]

    def extract_and_enroll_images(
        self, profile_id: str, image_items: List[Tuple[str, bytes]]
    ) -> dict:
        added = 0
        errors: List[str] = []

        for filename, raw_bytes in image_items:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                errors.append(f"{filename}: Archivo de imagen inválido")
                continue

            ih, iw = img.shape[:2]
            if iw < 48 or ih < 48:
                errors.append(f"{filename}: Resolución demasiado pequeña ({iw}x{ih})")
                continue

            if max(ih, iw) > 1280:
                img = self._resize_max(img, 1280)
                ih, iw = img.shape[:2]

            best_face = self._detect_best_face_in_upload(img)

            if best_face is not None:
                fx, fy, fw, fh = map(int, best_face[:4])
                if fw >= int(iw * 0.65) and fh >= int(ih * 0.65):
                    portrait = self._resize_max(img, 320)
                else:
                    portrait, _ = self._crop_portrait(img, fx, fy, fw, fh, max_size=320)

                with self._lock:
                    aligned = self._recognizer.alignCrop(img, best_face)
                    feat = self._recognizer.feature(aligned)
            else:
                aspect = iw / float(max(1, ih))
                if not (0.45 <= aspect <= 1.90):
                    errors.append(f"{filename}: No se detectó ningún rostro claro")
                    continue

                portrait = self._resize_max(img, 320)
                face_112 = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
                with self._lock:
                    feat = self._recognizer.feature(face_112)

            if portrait is None or portrait.size == 0:
                errors.append(f"{filename}: No se pudo procesar el recorte facial")
                continue

            quality = max(self._get_quality_score(portrait), 120.0)
            emb_id = f"emb_{uuid.uuid4().hex[:8]}"
            thumb_rel = self._save_thumb(f"{profile_id}_{emb_id}.jpg", portrait, 95)

            self.repo.save_embedding(
                emb_id, profile_id, feat, thumb_rel, quality, source="manual"
            )
            added += 1

        self.repo.trim_source_embeddings(
            profile_id, "manual", keep_limit=MAX_MANUAL_EMBEDDINGS
        )
        self.reload_known_faces()
        return {"added": added, "errors": errors}