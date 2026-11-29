from typing import Optional
import cv2
import numpy as np
from domain.models import BoundingBox


class MotionDetector:
    """Detecta movimiento por sustracción de fondo MOG2 y devuelve la caja del área principal."""

    def __init__(self, min_area: int = 1500):
        self.min_area = min_area
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=25, detectShadows=False
        )

    def detect(self, frame: np.ndarray, roi_polygon: list) -> Optional[BoundingBox]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        fg_mask = self.bg_subtractor.apply(gray)

        if roi_polygon and len(roi_polygon) >= 3:
            mask = np.zeros_like(fg_mask)
            pts = np.array(roi_polygon, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
            fg_mask = cv2.bitwise_and(fg_mask, mask)

        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_contour = None
        best_area = float(self.min_area)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > best_area:
                best_area = area
                best_contour = contour

        if best_contour is None:
            return None

        x, y, w, h = cv2.boundingRect(best_contour)
        return BoundingBox(x1=int(x), y1=int(y), x2=int(x + w), y2=int(y + h))
