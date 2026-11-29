from abc import ABC, abstractmethod
from typing import Callable, Optional
import numpy as np
from domain.models import DetectionEvent


class IVideoSource(ABC):
    @abstractmethod
    def start(self) -> None:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass

    @abstractmethod
    def get_frame(self) -> Optional[np.ndarray]:
        pass

    @abstractmethod
    def get_inference_frame(self, width: int, height: int) -> Optional[np.ndarray]:
        pass

    @abstractmethod
    def set_annotated_frame(self, frame: np.ndarray) -> None:
        pass

    @abstractmethod
    def get_annotated_frame(self) -> Optional[np.ndarray]:
        pass


class IPTZController(ABC):
    @property
    @abstractmethod
    def is_ready(self) -> bool:
        pass

    @property
    @abstractmethod
    def has_home_reference(self) -> bool:
        pass

    @abstractmethod
    def ensure_initial_home(self, frame: Optional[np.ndarray]) -> None:
        pass

    @abstractmethod
    def move(self, pan_speed: float, tilt_speed: float, duration: float = 0.35) -> bool:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @abstractmethod
    def goto_preset(
        self,
        preset_token: Optional[str] = None,
        frame_getter: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> bool:
        pass

    @abstractmethod
    def set_preset(
        self,
        preset_token: Optional[str] = None,
        preset_name: str = "Home",
        reference_frame: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        pass

    @abstractmethod
    def reset_home_origin(self) -> None:
        pass


class IRecorder(ABC):
    @abstractmethod
    def start_recording(
        self,
        camera_id: str,
        rtsp_url: str,
        output_path: str,
        post_detection_sec: int = 10,
        max_duration_sec: int = 300,
        on_complete: Optional[Callable[[str], None]] = None,
    ) -> bool:
        pass

    @abstractmethod
    def keep_alive(self, camera_id: str) -> bool:
        pass

    @abstractmethod
    def stop_all(self) -> None:
        pass


class INotifier(ABC):
    @abstractmethod
    def notify(self, event: DetectionEvent) -> None:
        pass