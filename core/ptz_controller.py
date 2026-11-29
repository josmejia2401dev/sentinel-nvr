import json
import logging
from pathlib import Path
import threading
import time
from typing import Callable, Optional, Tuple
import cv2
import numpy as np
from onvif import ONVIFCamera
from core.interfaces import IPTZController
from domain.models import CameraConfig

logger = logging.getLogger("PTZController")

UNIT_PULSE_SEC = 0.16
COARSE_PAN_SPEED = 0.50
COARSE_TILT_SPEED = 0.45
FINE_PAN_SPEED = 0.32
FINE_TILT_SPEED = 0.30
REF_W = 640
REF_H = 360


class ONVIFPTZController(IPTZController):
    """Controlador PTZ ONVIF con servo-alineación visual en lazo cerrado (ORB-RANSAC + Template Matching)."""

    def __init__(self, config: CameraConfig, min_interval_sec: float = 0.25):
        self.cam_id = config.id
        self.cfg = config.ptz
        self._min_interval = min_interval_sec
        self._ptz = None
        self._profile_token: Optional[str] = None
        self._ready = False
        self._last_cmd_ts = 0.0
        self._cmd_lock = threading.Lock()

        # Pulsos equivalentes acumulados desde la posición natural
        self._pan_pulses = 0.0
        self._tilt_pulses = 0.0

        # Calibración aprendida automáticamente (fracción de pantalla desplazada por segundo de pulso)
        self._cal_path = Path(f"storage/models/ptz_cal_{self.cam_id}.json")
        self._gain_x, self._gain_y = self._load_calibration()

        # Fotograma de referencia HD reducido (640x360 escala de grises)
        self._home_ref_path = Path(f"storage/models/home_{self.cam_id}.jpg")
        self._home_gray: Optional[np.ndarray] = self._load_home_snapshot()
        self._orb = cv2.ORB_create(nfeatures=800)

        if self.cfg.enabled and self.cfg.host:
            threading.Thread(target=self._connect, daemon=True).start()

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def has_home_reference(self) -> bool:
        return self._home_gray is not None

    def reset_home_origin(self) -> None:
        with self._cmd_lock:
            self._pan_pulses = 0.0
            self._tilt_pulses = 0.0

    def _load_calibration(self) -> Tuple[float, float]:
        if self._cal_path.exists():
            try:
                data = json.loads(self._cal_path.read_text(encoding="utf-8"))
                gx = float(data.get("gain_x", 0.90))
                gy = float(data.get("gain_y", 0.75))
                return (max(0.20, min(3.5, gx)), max(0.20, min(3.5, gy)))
            except Exception:
                pass
        return (0.90, 0.75)

    def _save_calibration(self) -> None:
        try:
            self._cal_path.parent.mkdir(parents=True, exist_ok=True)
            self._cal_path.write_text(
                json.dumps({"gain_x": round(self._gain_x, 4), "gain_y": round(self._gain_y, 4)}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_home_snapshot(self) -> Optional[np.ndarray]:
        if self._home_ref_path.exists():
            img = cv2.imread(str(self._home_ref_path), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                return cv2.resize(img, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
        return None

    def _save_home_snapshot(self, frame: Optional[np.ndarray]) -> bool:
        if frame is None or frame.size == 0:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        small = cv2.resize(gray, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
        self._home_gray = small
        self._home_ref_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self._home_ref_path), small, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return True

    def ensure_initial_home(self, frame: Optional[np.ndarray]) -> None:
        if self._home_gray is None and frame is not None and frame.size > 0:
            if self._save_home_snapshot(frame):
                self.reset_home_origin()
                logger.info(
                    f"[{self.cam_id}] Posición natural inicial capturada automáticamente ({self._home_ref_path})."
                )

    def _connect(self) -> None:
        try:
            cam = ONVIFCamera(self.cfg.host, self.cfg.port, self.cfg.user, self.cfg.password)
            media = cam.create_media_service()
            self._ptz = cam.create_ptz_service()
            self._profile_token = media.GetProfiles()[0].token
            self._ready = True
            logger.info(
                f"[{self.cam_id}] ONVIF PTZ listo en {self.cfg.host}:{self.cfg.port} "
                f"(Ref visual: {'Cargada' if self._home_gray is not None else 'Pendiente'})"
            )
        except Exception as exc:
            self._ready = False
            logger.warning(f"[{self.cam_id}] Error conectando ONVIF PTZ: {exc}")

    def _stop_unlocked(self) -> None:
        if not self._ready or self._ptz is None:
            return
        try:
            self._ptz.Stop({"ProfileToken": self._profile_token, "PanTilt": True, "Zoom": True})
        except Exception:
            pass

    def _execute_move_blocking(
        self, pan: float, tilt: float, duration: float, record_odometry: bool = True
    ) -> bool:
        if not self._ready or self._ptz is None:
            return False
        dur = max(0.04, min(float(duration), 4.0))
        with self._cmd_lock:
            try:
                req = self._ptz.create_type("ContinuousMove")
                req.ProfileToken = self._profile_token
                req.Velocity = {"PanTilt": {"x": pan, "y": tilt}}
                self._ptz.ContinuousMove(req)
                time.sleep(dur)
                self._stop_unlocked()

                if record_odometry:
                    if abs(pan) > 0.01:
                        speed_factor_x = abs(pan) / COARSE_PAN_SPEED
                        weight_x = (dur / UNIT_PULSE_SEC) * speed_factor_x
                        self._pan_pulses += (1.0 if pan > 0 else -1.0) * weight_x
                    if abs(tilt) > 0.01:
                        speed_factor_y = abs(tilt) / COARSE_TILT_SPEED
                        weight_y = (dur / UNIT_PULSE_SEC) * speed_factor_y
                        self._tilt_pulses += (1.0 if tilt > 0 else -1.0) * weight_y
                return True
            except Exception as exc:
                logger.warning(f"[{self.cam_id}] Error en ContinuousMove: {exc}")
                return False

    def move(self, pan_speed: float, tilt_speed: float, duration: float = 0.35) -> bool:
        if not self._ready or self._ptz is None:
            return False
        now = time.time()
        if now - self._last_cmd_ts < self._min_interval:
            return False
        self._last_cmd_ts = now
        pan = max(-1.0, min(1.0, float(pan_speed)))
        tilt = max(-1.0, min(1.0, float(tilt_speed)))

        threading.Thread(
            target=self._execute_move_blocking,
            args=(pan, tilt, duration, True),
            daemon=True,
        ).start()
        return True

    def stop(self) -> None:
        with self._cmd_lock:
            self._stop_unlocked()

    def set_preset(
        self,
        preset_token: Optional[str] = None,
        preset_name: str = "Home",
        reference_frame: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        if not self._ready or self._ptz is None:
            return None

        self.reset_home_origin()
        saved_img = self._save_home_snapshot(reference_frame)
        token = str(preset_token or self.cfg.home_preset or "1")

        if getattr(self.cfg, "return_mode", "auto") == "preset":
            with self._cmd_lock:
                self._stop_unlocked()
                try:
                    req = self._ptz.create_type("SetPreset")
                    req.ProfileToken = self._profile_token
                    req.PresetName = preset_name
                    req.PresetToken = token
                    resp = self._ptz.SetPreset(req)
                    if resp:
                        token = str(resp)
                except Exception:
                    pass

        logger.info(
            f"[{self.cam_id}] Posición natural fijada (640x360, Pulsos=0, Captura={'OK' if saved_img else 'Sin frame'})."
        )
        return token

    def _estimate_visual_offset(
        self, frame_getter: Optional[Callable[[], Optional[np.ndarray]]]
    ) -> Optional[Tuple[float, float, str]]:
        if frame_getter is None or self._home_gray is None:
            return None

        raw = frame_getter()
        if raw is None or raw.size == 0:
            return None

        h, w = self._home_gray.shape
        curr_gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        curr_small = cv2.resize(curr_gray, (w, h), interpolation=cv2.INTER_AREA)

        tx1, tx2 = int(w * 0.18), int(w * 0.82)
        ty1, ty2 = int(h * 0.18), int(h * 0.82)
        tpl = self._home_gray[ty1:ty2, tx1:tx2]
        res = cv2.matchTemplate(curr_small, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= 0.72:
            norm_x = (max_loc[0] - tx1) / float(w)
            norm_y = (max_loc[1] - ty1) / float(h)
            return (norm_x, norm_y, f"TM({max_val:.2f})")

        kp1, des1 = self._orb.detectAndCompute(self._home_gray, None)
        kp2, des2 = self._orb.detectAndCompute(curr_small, None)
        if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
            return None

        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        knn = bf.knnMatch(des1, des2, k=2)
        good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
        if len(good) < 10:
            return None

        pts_home = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_curr = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        matrix, inliers = cv2.estimateAffinePartial2D(
            pts_home, pts_curr, method=cv2.RANSAC, ransacReprojThreshold=5.0
        )
        if matrix is None or inliers is None or int(inliers.sum()) < 8:
            return None

        dx = float(matrix[0, 2])
        dy = float(matrix[1, 2])
        return (dx / float(w), dy / float(h), f"ORB({int(inliers.sum())})")

    def _visual_servo_align(
        self, frame_getter: Optional[Callable[[], Optional[np.ndarray]]]
    ) -> bool:
        if frame_getter is None or self._home_gray is None:
            return False

        prev_err_x: Optional[float] = None
        prev_err_y: Optional[float] = None
        prev_dur_x = 0.0
        prev_dur_y = 0.0
        gain_updated = False

        for step in range(8):
            time.sleep(0.95)
            offset = self._estimate_visual_offset(frame_getter)
            if offset is None:
                time.sleep(0.6)
                offset = self._estimate_visual_offset(frame_getter)
                if offset is None:
                    logger.warning(f"[{self.cam_id}] Alineación visual sin coincidencias en paso {step + 1}.")
                    break

            norm_x, norm_y, method = offset

            if prev_err_x is not None and prev_dur_x >= 0.06:
                moved_x = abs(prev_err_x - norm_x)
                if moved_x > 0.015:
                    measured_gx = moved_x / prev_dur_x
                    self._gain_x = 0.65 * self._gain_x + 0.35 * max(0.20, min(3.5, measured_gx))
                    gain_updated = True

            if prev_err_y is not None and prev_dur_y >= 0.06:
                moved_y = abs(prev_err_y - norm_y)
                if moved_y > 0.015:
                    measured_gy = moved_y / prev_dur_y
                    self._gain_y = 0.65 * self._gain_y + 0.35 * max(0.20, min(3.5, measured_gy))
                    gain_updated = True

            if abs(norm_x) <= 0.020 and abs(norm_y) <= 0.020:
                logger.info(
                    f"[{self.cam_id}] Posición natural exacta alcanzada [{method}] "
                    f"(error X={norm_x:+.1%}, Y={norm_y:+.1%})."
                )
                if gain_updated:
                    self._save_calibration()
                return True

            dur_x = 0.0
            pan = 0.0
            if abs(norm_x) > 0.020:
                is_fine_x = abs(norm_x) < 0.12
                speed_x = FINE_PAN_SPEED if is_fine_x else COARSE_PAN_SPEED
                scale_x = COARSE_PAN_SPEED / speed_x
                raw_dur_x = (abs(norm_x) / self._gain_x) * 0.82 * scale_x
                dur_x = max(0.05, min(0.45, raw_dur_x))
                pan = speed_x if norm_x > 0 else -speed_x

            dur_y = 0.0
            tilt = 0.0
            if abs(norm_y) > 0.020:
                is_fine_y = abs(norm_y) < 0.12
                speed_y = FINE_TILT_SPEED if is_fine_y else COARSE_TILT_SPEED
                scale_y = COARSE_TILT_SPEED / speed_y
                raw_dur_y = (abs(norm_y) / self._gain_y) * 0.82 * scale_y
                dur_y = max(0.05, min(0.38, raw_dur_y))
                tilt = -speed_y if norm_y > 0 else speed_y

            if getattr(self.cfg, "invert_pan", False):
                pan = -pan
            if getattr(self.cfg, "invert_tilt", False):
                tilt = -tilt

            logger.info(
                f"[{self.cam_id}] Servo visual paso {step + 1} [{method}]: "
                f"error X={norm_x:+.1%}, Y={norm_y:+.1%} -> durX={dur_x:.2f}s, durY={dur_y:.2f}s"
            )

            prev_err_x, prev_err_y = norm_x, norm_y
            prev_dur_x, prev_dur_y = dur_x, dur_y

            if dur_x > 0.0:
                self._execute_move_blocking(pan, 0.0, dur_x, record_odometry=False)
            if dur_y > 0.0:
                if dur_x > 0.0:
                    time.sleep(0.18)
                self._execute_move_blocking(0.0, tilt, dur_y, record_odometry=False)

        if gain_updated:
            self._save_calibration()
        return False

    def _return_by_pulses_and_vision(
        self, frame_getter: Optional[Callable[[], Optional[np.ndarray]]] = None
    ) -> bool:
        with self._cmd_lock:
            p_pulses = self._pan_pulses
            t_pulses = self._tilt_pulses

        n_pan = int(round(abs(p_pulses)))
        n_tilt = int(round(abs(t_pulses)))

        if n_pan > 0 or n_tilt > 0:
            dir_p = -1.0 if p_pulses > 0 else 1.0
            dir_t = -1.0 if t_pulses > 0 else 1.0
            logger.info(
                f"[{self.cam_id}] Rebobinando {n_pan} pulso(s) Pan y {n_tilt} pulso(s) Tilt..."
            )

            for _ in range(min(n_pan, 24)):
                self._execute_move_blocking(
                    dir_p * COARSE_PAN_SPEED, 0.0, UNIT_PULSE_SEC, record_odometry=False
                )
                time.sleep(0.25)

            for _ in range(min(n_tilt, 14)):
                self._execute_move_blocking(
                    0.0, dir_t * COARSE_TILT_SPEED, UNIT_PULSE_SEC, record_odometry=False
                )
                time.sleep(0.25)

        self._visual_servo_align(frame_getter)
        self.reset_home_origin()
        return True

    def goto_preset(
        self,
        preset_token: Optional[str] = None,
        frame_getter: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> bool:
        if not self._ready or self._ptz is None:
            return False

        mode = getattr(self.cfg, "return_mode", "auto")
        if mode != "preset":
            return self._return_by_pulses_and_vision(frame_getter=frame_getter)

        token = str(preset_token or self.cfg.home_preset or "1")
        with self._cmd_lock:
            try:
                self._stop_unlocked()
                req = self._ptz.create_type("GotoPreset")
                req.ProfileToken = self._profile_token
                req.PresetToken = token
                self._ptz.GotoPreset(req)
                logger.info(f"[{self.cam_id}] Comando GotoPreset({token}) ejecutado vía ONVIF.")
                self._pan_pulses = 0.0
                self._tilt_pulses = 0.0
                return True
            except Exception as exc:
                logger.warning(f"[{self.cam_id}] GotoPreset({token}) falló ({exc}). Usando retorno híbrido...")

        return self._return_by_pulses_and_vision(frame_getter=frame_getter)