from pathlib import Path
from database.repositories import SQLiteEventRepository
from domain.models import AppSettings


class StorageManager:
    def __init__(self, settings: AppSettings, repository: SQLiteEventRepository):
        self.repo = repository
        cfg = settings.storage
        self.snapshots_dir = Path(cfg.get("snapshots_dir", "storage/snapshots"))
        self.clips_dir = Path(cfg.get("clips_dir", "storage/clips"))
        self.max_bytes = cfg.get("max_storage_gb", 30.0) * 1073741824
        self.high_wm = self.max_bytes * cfg.get("cleanup_high_watermark", 0.90)
        self.low_wm = self.max_bytes * cfg.get("cleanup_low_watermark", 0.80)

    def get_usage_bytes(self) -> int:
        return sum(
            f.stat().st_size
            for folder in [self.snapshots_dir, self.clips_dir]
            if folder.exists()
            for f in folder.glob("*.*")
            if f.is_file()
        )

    def delete_event_media(self, event_id: str) -> None:
        self.repo.delete_by_id(event_id)
        for ext, folder in [(".jpg", self.snapshots_dir), (".mp4", self.clips_dir)]:
            p = folder / f"{event_id}{ext}"
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def purge_all_events(self) -> None:
        conn = self.repo.conn_mgr.get_connection()
        conn.execute("DELETE FROM events")
        conn.commit()
        for folder in (self.snapshots_dir, self.clips_dir):
            if folder.exists():
                for f in folder.glob("*.*"):
                    if f.is_file():
                        try:
                            f.unlink()
                        except OSError:
                            pass

    def enforce_quota(self) -> None:
        current = self.get_usage_bytes()
        if current < self.high_wm:
            return
        while current > self.low_wm:
            oldest = self.repo.get_oldest(limit=10)
            if not oldest:
                break
            for ev in oldest:
                self.delete_event_media(ev["event_id"])
            current = self.get_usage_bytes()