import logging
from pathlib import Path
import httpx
from core.interfaces import INotifier
from domain.models import DetectionEvent

logger = logging.getLogger("Notifiers")


class ConsoleNotifier(INotifier):
    def notify(self, event: DetectionEvent) -> None:
        logger.info(
            f"[ALERTA] {event.camera_name} | Tipo={event.event_type} | "
            f"Personas={event.person_count} | Conf={event.max_confidence:.0%}"
        )


class WebhookNotifier(INotifier):
    def __init__(self, webhook_url: str):
        self.url = webhook_url

    def notify(self, event: DetectionEvent) -> None:
        try:
            httpx.post(
                self.url,
                json={
                    "event_id": event.event_id,
                    "camera_id": event.camera_id,
                    "camera_name": event.camera_name,
                    "type": event.event_type,
                    "timestamp": event.timestamp,
                },
                timeout=3.0,
            )
        except Exception:
            pass


class TelegramNotifier(INotifier):
    def __init__(self, bot_token: str, chat_id: str):
        self.chat_id = chat_id
        self.url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"

    def notify(self, event: DetectionEvent) -> None:
        if not event.snapshot_path:
            return
        abs_path = Path("storage") / event.snapshot_path
        if not abs_path.exists():
            return
        caption = (
            f"🚨 {event.camera_name}\n"
            f"Evento: {event.event_type.upper()}\n"
            f"Confianza: {event.max_confidence:.0%}"
        )
        try:
            with open(abs_path, "rb") as f:
                httpx.post(
                    self.url,
                    data={"chat_id": self.chat_id, "caption": caption},
                    files={"photo": f},
                    timeout=5.0,
                )
        except Exception:
            pass
