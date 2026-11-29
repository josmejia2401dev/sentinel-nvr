import logging
import threading
import time
from typing import Callable, Dict, Optional, Tuple
import numpy as np
from core.interfaces import IPTZController
from domain.models import BoundingBox, CameraConfig

logger = logging.getLogger("AutoTracker")


class AutoTracker:
    """Controlador PTZ adaptativo: persecución rápida a distancia y amortiguación suave en primer plano."""

    def __init__(
        self,
        configs: Dict[str, CameraConfig],
        ptz_controllers: Dict[str, IPTZController],
        frame_getters: Optional[Dict[str, Callable[[], Optional[np.ndarray]]]] = None,
    ):
        self._configs = configs
        self._ptz = ptz_controllers
        self._frame_getters = frame_getters or {}
        self._last_target_ts: Dict[str, float] = {}
        self._last_move_ts: Dict[str, float] = {}
        self._home_returned: Dict[str, bool] = {}
        self._returning: Dict[str, bool] = {}

        # Filtro suavizado (EMA) de posición para evitar saltos bruscos si parpadea rostro/cuerpo
        self._smooth_err: Dict[str, Tuple[float, float]] = {}
        # Estado de velocidad: (ts, err_x, err_y, vel_x, vel_y, last_pan_dir, was_closeup)
        self._motion_state: Dict[str, Tuple[float, float, float, float, float, float, bool]] = {}
        self._coast_attempts: Dict[str, int] = {}

    def update_references(
        self,
        configs: Dict[str, CameraConfig],
        ptz_controllers: Dict[str, IPTZController],
        frame_getters: Optional[Dict[str, Callable[[], Optional[np.ndarray]]]] = None,
    ) -> None:
        self._configs = configs
        self._ptz = ptz_controllers
        if frame_getters is not None:
            self._frame_getters = frame_getters

    def ensure_home_snapshot(self, cam_id: str, hd_frame: np.ndarray) -> None:
        ptz = self._ptz.get(cam_id)
        if ptz and ptz.is_ready and not ptz.has_home_reference:
            ptz.ensure_initial_home(hd_frame)

    def mark_at_home(self, cam_id: str) -> None:
        self._home_returned[cam_id] = True
        self._last_target_ts[cam_id] = 0.0
        self._motion_state.pop(cam_id, None)
        self._smooth_err.pop(cam_id, None)
        self._coast_attempts[cam_id] = 0
        ptz = self._ptz.get(cam_id)
        if ptz:
            ptz.reset_home_origin()

    def notify_manual_move(self, cam_id: str) -> None:
        self._last_target_ts[cam_id] = time.time()
        self._home_returned[cam_id] = False
        self._motion_state.pop(cam_id, None)
        self._smooth_err.pop(cam_id, None)

    def trigger_return_home(self, cam_id: str, preset_token: Optional[str] = None) -> bool:
        """Dispara el retorno inmediato a Home pausando el seguimiento durante el viaje."""
        cfg = self._configs.get(cam_id)
        ptz = self._ptz.get(cam_id)
        if not ptz or not ptz.is_ready:
            return False
        if self._returning.get(cam_id, False):
            return True

        self._returning[cam_id] = True
        self._motion_state.pop(cam_id, None)
        self._smooth_err.pop(cam_id, None)
        self._coast_attempts[cam_id] = 0
        token = preset_token or (cfg.ptz.home_preset if cfg else "1")
        getter = self._frame_getters.get(cam_id)

        def _worker():
            try:
                if ptz.goto_preset(token, frame_getter=getter):
                    self._home_returned[cam_id] = True
                    self._last_target_ts[cam_id] = 0.0
            finally:
                self._returning[cam_id] = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    @staticmethod
    def _compute_raw_error(
        target_box: BoundingBox, frame_w: int, frame_h: int, target_mode: str
    ) -> Tuple[float, float, float, float, bool]:
        """Devuelve (err_x, err_y, deadzone_x, deadzone_y, is_closeup) priorizando rostro/cabeza."""
        cx = (target_box.x1 + target_box.x2) / 2.0
        box_w = max(1.0, float(target_box.x2 - target_box.x1))
        box_h = max(1.0, float(target_box.y2 - target_box.y1))
        w_ratio = box_w / float(max(1, frame_w))
        h_ratio = box_h / float(max(1, frame_h))

        if target_mode == "face":
            cy = (target_box.y1 + target_box.y2) / 2.0
            desired_y = frame_h * 0.44
            err_x = (cx - (frame_w / 2.0)) / (frame_w / 2.0)
            err_y = (desired_y - cy) / (frame_h / 2.0)
            is_closeup = (w_ratio >= 0.22) or (h_ratio >= 0.32)
            if is_closeup:
                return err_x, err_y, 0.32, 0.24, True
            return err_x, err_y, 0.20, 0.20, False

        if target_mode == "person":
            head_y = target_box.y1 + box_h * 0.20
            is_closeup = (h_ratio >= 0.62) or (w_ratio >= 0.48)
            if target_box.y1 <= frame_h * 0.06 and is_closeup:
                head_y = max(0.0, target_box.y1 - box_h * 0.12)

            err_x = (cx - (frame_w / 2.0)) / (frame_w / 2.0)
            err_y = ((frame_h / 2.0) - head_y) / (frame_h / 2.0)
            if is_closeup:
                return err_x, err_y, 0.34, 0.22, True
            return err_x, err_y, 0.22, 0.22, False

        cy = (target_box.y1 + target_box.y2) / 2.0
        err_x = (cx - (frame_w / 2.0)) / (frame_w / 2.0)
        err_y = ((frame_h / 2.0) - cy) / (frame_h / 2.0)
        return err_x, err_y, 0.26, 0.28, False

    def _update_velocity(
        self, cam_id: str, now: float, err_x: float, err_y: float, is_closeup: bool
    ) -> Tuple[float, float]:
        prev = self._motion_state.get(cam_id)
        vel_x = 0.0
        vel_y = 0.0

        if prev is not None:
            prev_ts, prev_x, prev_y, prev_vx, prev_vy, prev_dir, _ = prev
            dt = now - prev_ts
            since_move = now - self._last_move_ts.get(cam_id, 0.0)
            if 0.05 <= dt <= 1.2 and since_move > 0.45 and not is_closeup:
                inst_vx = max(-2.5, min(2.5, (err_x - prev_x) / dt))
                inst_vy = max(-2.0, min(2.0, (err_y - prev_y) / dt))
                vel_x = 0.55 * prev_vx + 0.45 * inst_vx
                vel_y = 0.55 * prev_vy + 0.45 * inst_vy
            elif dt <= 1.2:
                vel_x = prev_vx * 0.60
                vel_y = prev_vy * 0.60
        else:
            prev_dir = 0.0

        last_dir = (1.0 if err_x > 0 else -1.0) if abs(err_x) > 0.18 else prev_dir
        self._motion_state[cam_id] = (now, err_x, err_y, vel_x, vel_y, last_dir, is_closeup)
        return vel_x, vel_y

    def track_target(
        self,
        cam_id: str,
        target_box: BoundingBox,
        frame_w: int,
        frame_h: int,
        target_mode: str = "person",
    ) -> None:
        cfg = self._configs.get(cam_id)
        ptz = self._ptz.get(cam_id)
        if not cfg or not ptz or not cfg.ptz.auto_tracking or not ptz.is_ready:
            return
        if self._returning.get(cam_id, False):
            return

        now = time.time()
        self._last_target_ts[cam_id] = now
        self._home_returned[cam_id] = False
        self._coast_attempts[cam_id] = 0

        raw_ex, raw_ey, dz_x, dz_y, is_closeup = self._compute_raw_error(
            target_box, frame_w, frame_h, target_mode
        )

        # Suavizado exponencial (EMA): amortigua saltos cuando el rostro entra/sale de perfil
        prev_smooth = self._smooth_err.get(cam_id)
        if prev_smooth is not None:
            alpha = 0.35 if is_closeup else 0.65
            err_x = alpha * raw_ex + (1.0 - alpha) * prev_smooth[0]
            err_y = alpha * raw_ey + (1.0 - alpha) * prev_smooth[1]
        else:
            err_x, err_y = raw_ex, raw_ey
        self._smooth_err[cam_id] = (err_x, err_y)

        vel_x, vel_y = self._update_velocity(cam_id, now, err_x, err_y, is_closeup)
        base_settling = max(0.50, float(getattr(cfg.ptz, "settling_sec", 1.2)))

        if is_closeup:
            # MODO PRIMER PLANO: sin predicción agresiva, pausa larga (>=1.15s) y micropulsos suaves
            pred_err_x = err_x
            pred_err_y = err_y
            eff_settling = max(base_settling, 1.15)
            abs_ex = abs(pred_err_x)
            abs_ey = abs(pred_err_y)

            if (now - self._last_move_ts.get(cam_id, 0.0)) < eff_settling:
                return

            pan = (0.40 if pred_err_x > 0 else -0.40) if abs_ex > dz_x else 0.0
            tilt = (0.36 if pred_err_y > 0 else -0.36) if abs_ey > dz_y else 0.0
            pulse_dur = 0.12
        else:
            # MODO DISTANCIA MEDIA/LEJANA: persecución predictiva y velocidad proporcional
            pred_err_x = max(-1.25, min(1.25, err_x + vel_x * 0.30))
            pred_err_y = max(-1.25, min(1.25, err_y + vel_y * 0.20))
            abs_ex = abs(pred_err_x)
            abs_ey = abs(pred_err_y)

            if abs_ex > 0.55 or abs(vel_x) > 0.45:
                eff_settling = max(0.42, min(base_settling, 0.48))
            elif abs_ex > 0.36 or abs(vel_x) > 0.25:
                eff_settling = max(0.60, min(base_settling, 0.75))
            else:
                eff_settling = base_settling

            if (now - self._last_move_ts.get(cam_id, 0.0)) < eff_settling:
                return

            pan = 0.0
            dur_x = 0.0
            if abs_ex > dz_x:
                ratio_x = min(1.0, max(0.0, (abs_ex - dz_x) / (0.85 - dz_x)))
                mag_pan = round(0.50 + ratio_x * 0.35, 2)
                pan = mag_pan if pred_err_x > 0 else -mag_pan
                dur_x = round(0.16 + ratio_x * 0.13, 2)

            tilt = 0.0
            dur_y = 0.0
            if abs_ey > dz_y:
                ratio_y = min(1.0, max(0.0, (abs_ey - dz_y) / (0.85 - dz_y)))
                mag_tilt = round(0.45 + ratio_y * 0.28, 2)
                tilt = mag_tilt if pred_err_y > 0 else -mag_tilt
                dur_y = round(0.15 + ratio_y * 0.10, 2)

            pulse_dur = max(dur_x, dur_y, 0.16)

        if getattr(cfg.ptz, "invert_pan", False):
            pan = -pan
        if getattr(cfg.ptz, "invert_tilt", False):
            tilt = -tilt

        if pan != 0.0 or tilt != 0.0:
            if ptz.move(pan, tilt, duration=pulse_dur):
                self._last_move_ts[cam_id] = now
                state = self._motion_state.get(cam_id)
                if state:
                    self._motion_state[cam_id] = (
                        state[0],
                        state[1],
                        state[2],
                        state[3],
                        state[4],
                        1.0 if pan > 0 else (-1.0 if pan < 0 else state[5]),
                        state[6],
                    )

    def check_idle_return(self, cam_id: str) -> None:
        cfg = self._configs.get(cam_id)
        ptz = self._ptz.get(cam_id)
        if not cfg or not ptz or not ptz.is_ready:
            return
        if not cfg.ptz.auto_tracking or not getattr(cfg.ptz, "return_to_home", True):
            return
        if self._returning.get(cam_id, False):
            return

        now = time.time()
        last_ts = self._last_target_ts.get(cam_id, 0.0)
        if last_ts <= 0.0:
            return

        elapsed = now - last_ts

        # Barrido por inercia solo si el objetivo estaba lejos/medio (nunca en primer plano)
        state = self._motion_state.get(cam_id)
        attempts = self._coast_attempts.get(cam_id, 0)
        if state is not None and not state[6] and attempts < 2 and 0.42 <= elapsed <= 1.35:
            _, last_ex, _, last_vx, _, last_dir, _ = state
            if (abs(last_ex) > 0.45 or abs(last_vx) > 0.38) and abs(last_dir) > 0.1:
                if (now - self._last_move_ts.get(cam_id, 0.0)) >= 0.45:
                    coast_pan = round(0.72 * last_dir, 2)
                    if ptz.move(coast_pan, 0.0, duration=0.24):
                        self._last_move_ts[cam_id] = now
                        self._coast_attempts[cam_id] = attempts + 1
                        logger.info(
                            f"[{cam_id}] Barrido por inercia ({attempts + 1}/2) hacia "
                            f"{'Derecha' if coast_pan > 0 else 'Izquierda'}."
                        )
                        return

        if not self._home_returned.get(cam_id, True) and elapsed >= cfg.ptz.home_return_sec:
            logger.info(
                f"[{cam_id}] Objetivo perdido hace {elapsed:.1f}s. Regresando a posición natural..."
            )
            self.trigger_return_home(cam_id, cfg.ptz.home_preset)