from typing import List, Optional
import cv2
import numpy as np
from domain.models import BoundingBox


class MotionDetector:
    def __init__(self, min_area: int = 1500):
        self.min_area = max(300, int(min_area))
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=400, varThreshold=42, detectShadows=True
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._warmup_frames = 0
        self._prev_mean_luma: Optional[float] = None

    def detect(self, frame: np.ndarray, roi_polygon: List[List[int]]) -> Optional[BoundingBox]:
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))

        # Calentamiento inicial del modelo de fondo
        if self._warmup_frames < 15:
            self._warmup_frames += 1
            self._prev_mean_luma = mean_luma
            self._bg.apply(gray, learningRate=0.2)
            return None

        # 1. Filtro anti-destellos nocturnos (faros de carros/motos o cambio IR):
        # Si el brillo promedio de toda la imagen salta bruscamente entre frames, reabsorber sin disparar
        luma_delta = abs(mean_luma - (self._prev_mean_luma or mean_luma))
        self._prev_mean_luma = mean_luma
        if luma_delta > 11.5:
            self._bg.apply(gray, learningRate=0.35)
            return None

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        fg = self._bg.apply(blurred, learningRate=0.015)

        # Umbral alto (250) para descartar sombras difusas (127) proyectadas por luces de vehículos
        _, thresh = cv2.threshold(fg, 250, 255, cv2.THRESH_BINARY)

        if roi_polygon and len(roi_polygon) >= 3:
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(roi_polygon, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
            thresh = cv2.bitwise_and(thresh, mask)

        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self._kernel)
        thresh = cv2.dilate(thresh, self._kernel, iterations=2)

        # 2. Rechazo de barrido de luz ambiental/faros: si >28% del cuadro cambia de golpe, no es un objeto físico
        changed_ratio = cv2.countNonZero(thresh) / float(max(1, h * w))
        if changed_ratio > 0.28:
            self._bg.apply(blurred, learningRate=0.30)
            return None

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box: Optional[BoundingBox] = None
        best_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            bbox_area = max(1, bw * bh)
            solidity = area / float(bbox_area)
            aspect = bw / float(max(1, bh))

            # Descartar reflejos dispersos o franjas horizontales delgadas de faros
            if solidity < 0.24 or not (0.20 <= aspect <= 4.2):
                continue

            if area > best_area:
                best_area = int(area)
                best_box = BoundingBox(x, y, x + bw, y + bh)

        return best_box