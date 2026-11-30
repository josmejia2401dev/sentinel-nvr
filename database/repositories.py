import json
import time
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
from database.connection import SQLiteConnectionManager
from domain.models import AppSettings, CameraConfig, Detection, DetectionEvent


class SQLiteSettingsRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self.conn_mgr = conn_mgr

    def get_global(self) -> AppSettings:
        conn = self.conn_mgr.get_connection()
        row = conn.execute("SELECT value_json FROM system_settings WHERE key = 'global_config'").fetchone()
        data = json.loads(row[0]) if row else {}
        return AppSettings(
            app={"name": "Sentinel NVR", "port": 8000},
            auth=data.get("auth", {}),
            inference=data.get("inference", {}),
            storage=data.get("storage", {}),
            notifications=data.get("notifications", {}),
        )

    def update_global(self, updates: dict) -> None:
        conn = self.conn_mgr.get_connection()
        row = conn.execute("SELECT value_json FROM system_settings WHERE key = 'global_config'").fetchone()
        data = json.loads(row[0]) if row else {}
        for k, v in updates.items():
            data[k] = v
        conn.execute(
            "UPDATE system_settings SET value_json = ?, updated_at = ? WHERE key = 'global_config'",
            (json.dumps(data), time.time()),
        )
        conn.commit()


class SQLiteCameraRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self.conn_mgr = conn_mgr

    def get_all(self, only_enabled: bool = False) -> List[CameraConfig]:
        conn = self.conn_mgr.get_connection()
        query = "SELECT * FROM cameras" + (" WHERE enabled = 1" if only_enabled else "")
        rows = conn.execute(query).fetchall()
        cams = []
        for r in rows:
            cams.append(
                CameraConfig(
                    id=r["id"],
                    name=r["name"],
                    enabled=bool(r["enabled"]),
                    rtsp_url=r["rtsp_url"],
                    ptz=json.loads(r["ptz_json"]),
                    detection=json.loads(r["detection_json"]),
                )
            )
        return cams

    def save(self, cam: CameraConfig) -> None:
        conn = self.conn_mgr.get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO cameras
               (id, name, enabled, rtsp_url, ptz_json, detection_json, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                cam.id,
                cam.name,
                int(cam.enabled),
                cam.rtsp_url,
                cam.ptz.model_dump_json(),
                cam.detection.model_dump_json(),
                time.time(),
            ),
        )
        conn.commit()

    def delete(self, cam_id: str) -> None:
        conn = self.conn_mgr.get_connection()
        conn.execute("DELETE FROM cameras WHERE id = ?", (cam_id,))
        conn.commit()


class SQLiteEventRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self.conn_mgr = conn_mgr

    @staticmethod
    def _probe_duration_sec(clip_abs: Path) -> float:
        try:
            cap = cv2.VideoCapture(str(clip_abs))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            cap.release()
            if fps > 0.1 and frames > 0:
                return round(frames / fps, 1)
        except Exception:
            pass
        return 0.0

    def save(self, event: DetectionEvent, clip_status: str = "disabled") -> None:
        conn = self.conn_mgr.get_connection()
        d_names = json.dumps([d.person_name for d in event.detections if d.person_name])
        conn.execute(
            """INSERT INTO events
            (event_id, camera_id, camera_name, event_type, timestamp, max_confidence,
             person_count, detected_names_json, snapshot_path, clip_path, clip_status, video_meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.camera_id,
                event.camera_name,
                event.event_type,
                event.timestamp,
                event.max_confidence,
                event.person_count,
                d_names,
                event.snapshot_path,
                event.clip_path,
                clip_status,
                None,
            ),
        )
        conn.commit()

    def update_event_details(
        self,
        event_id: str,
        event_type: str,
        max_confidence: float,
        person_count: int,
        detections: List[Detection],
    ) -> None:
        conn = self.conn_mgr.get_connection()
        d_names = json.dumps([d.person_name for d in detections if d.person_name])
        conn.execute(
            """UPDATE events
               SET event_type = ?, max_confidence = ?, person_count = ?, detected_names_json = ?
               WHERE event_id = ?""",
            (event_type, max_confidence, person_count, d_names, event_id),
        )
        conn.commit()

    def update_video_meta(self, event_id: str, clip_path: str, size_bytes: int) -> None:
        conn = self.conn_mgr.get_connection()
        clip_abs = Path("storage") / clip_path
        duration_sec = self._probe_duration_sec(clip_abs) if clip_abs.exists() else 0.0
        meta = json.dumps(
            {
                "filename": clip_path.split("/")[-1],
                "extension": ".mp4",
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / 1048576, 2),
                "duration_sec": duration_sec,
            }
        )
        conn.execute(
            "UPDATE events SET clip_path = ?, clip_status = 'ready', video_meta_json = ? WHERE event_id = ?",
            (clip_path, meta, event_id),
        )
        conn.commit()

    def update_clip_status(self, event_id: str, clip_status: str) -> None:
        conn = self.conn_mgr.get_connection()
        conn.execute(
            "UPDATE events SET clip_status = ? WHERE event_id = ?",
            (clip_status, event_id),
        )
        conn.commit()

    def delete_by_id(self, event_id: str) -> None:
        conn = self.conn_mgr.get_connection()
        conn.execute("DELETE FROM events WHERE event_id = ?", (event_id,))
        conn.commit()

    def _row_to_dict(self, r) -> dict:
        d = dict(r)
        d["video_meta"] = json.loads(d.pop("video_meta_json")) if d["video_meta_json"] else None
        d["detected_names"] = (
            json.loads(d.pop("detected_names_json")) if d["detected_names_json"] else []
        )
        if d["video_meta"]:
            d["clip_status"] = "ready"
            if not d["video_meta"].get("duration_sec") and d.get("clip_path"):
                clip_abs = Path("storage") / d["clip_path"]
                if clip_abs.exists():
                    d["video_meta"]["duration_sec"] = self._probe_duration_sec(clip_abs)
        elif not d.get("clip_status"):
            d["clip_status"] = "disabled"
        return d

    def list_recent(
        self,
        limit: int = 50,
        camera_id: Optional[str] = None,
        min_duration_sec: Optional[float] = None,
    ) -> List[dict]:
        conn = self.conn_mgr.get_connection()
        fetch_limit = max(limit * 4, 250) if min_duration_sec else limit
        if camera_id:
            rows = conn.execute(
                "SELECT * FROM events WHERE camera_id = ? ORDER BY timestamp DESC LIMIT ?",
                (camera_id, fetch_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (fetch_limit,)
            ).fetchall()
        items = [self._row_to_dict(r) for r in rows]

        if min_duration_sec is not None and min_duration_sec > 0:
            items = [
                ev
                for ev in items
                if ev.get("clip_status") == "recording"
                or float((ev.get("video_meta") or {}).get("duration_sec") or 0.0)
                >= float(min_duration_sec)
            ]

        return items[:limit]

    def get_oldest(self, limit: int) -> List[dict]:
        conn = self.conn_mgr.get_connection()
        rows = conn.execute(
            "SELECT * FROM events ORDER BY timestamp ASC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]


class SQLiteFaceRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self.conn_mgr = conn_mgr

    def _attach_embeddings(self, conn, p: dict) -> dict:
        p["lives_in_house"] = bool(p.get("lives_in_house", 0))
        p["auto_learn"] = bool(p.get("auto_learn", 1))
        rows = conn.execute(
            """SELECT id, thumbnail_path, quality_score, COALESCE(source, 'auto') AS source
               FROM face_embeddings
               WHERE profile_id = ?
               ORDER BY CASE WHEN COALESCE(source, 'auto') = 'manual' THEN 0 ELSE 1 END ASC,
                        created_at DESC,
                        quality_score DESC""",
            (p["id"],),
        ).fetchall()

        p["thumbnails"] = [r["thumbnail_path"] for r in rows]
        p["embeddings"] = [
            {
                "id": r["id"],
                "thumbnail_path": r["thumbnail_path"],
                "quality_score": round(float(r["quality_score"] or 0.0), 1),
                "source": r["source"],
            }
            for r in rows
        ]
        p["manual_count"] = sum(1 for r in rows if r["source"] == "manual")
        p["auto_count"] = sum(1 for r in rows if r["source"] != "manual")
        p["embedding_count"] = len(rows)
        return p

    def get_all_profiles(self) -> List[dict]:
        conn = self.conn_mgr.get_connection()
        profiles = [
            dict(r)
            for r in conn.execute("SELECT * FROM face_profiles ORDER BY last_seen DESC").fetchall()
        ]
        return [self._attach_embeddings(conn, p) for p in profiles]

    def get_profile_by_id(self, profile_id: str) -> Optional[dict]:
        conn = self.conn_mgr.get_connection()
        row = conn.execute("SELECT * FROM face_profiles WHERE id = ?", (profile_id,)).fetchone()
        if not row:
            return None
        return self._attach_embeddings(conn, dict(row))

    def get_embeddings_pools(self) -> Dict[str, Dict[str, np.ndarray]]:
        conn = self.conn_mgr.get_connection()
        rows = conn.execute(
            "SELECT id, profile_id, embedding_blob, COALESCE(source, 'auto') AS source FROM face_embeddings"
        ).fetchall()
        manual_pool: Dict[str, np.ndarray] = {}
        auto_pool: Dict[str, np.ndarray] = {}
        for r in rows:
            key = f"{r['profile_id']}::{r['id']}"
            vec = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
            if r["source"] == "manual":
                manual_pool[key] = vec
            else:
                auto_pool[key] = vec
        return {"manual": manual_pool, "auto": auto_pool}

    def get_embeddings_matrix(self) -> Dict[str, np.ndarray]:
        pools = self.get_embeddings_pools()
        merged = dict(pools["auto"])
        merged.update(pools["manual"])
        return merged

    def save_profile(self, p: dict) -> None:
        conn = self.conn_mgr.get_connection()
        conn.execute(
            """INSERT INTO face_profiles
               (id, name, category, notes, lives_in_house, relation_tag, auto_learn, created_at, last_seen, seen_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                p["id"],
                p["name"],
                p["category"],
                p.get("notes", ""),
                int(bool(p.get("lives_in_house", False))),
                p.get("relation_tag", ""),
                int(bool(p.get("auto_learn", True))),
                p["created_at"],
                p["last_seen"],
                p["seen_count"],
            ),
        )
        conn.commit()

    def update_profile(self, p_id: str, updates: dict) -> None:
        conn = self.conn_mgr.get_connection()
        allowed = {
            "name",
            "category",
            "notes",
            "lives_in_house",
            "relation_tag",
            "auto_learn",
            "last_seen",
            "seen_count",
        }
        clean = {}
        for k, v in updates.items():
            if k in allowed and v is not None:
                clean[k] = int(v) if isinstance(v, bool) else v
        if not clean:
            return
        sets = ", ".join([f"{k} = ?" for k in clean.keys()])
        vals = tuple(list(clean.values()) + [p_id])
        conn.execute(f"UPDATE face_profiles SET {sets} WHERE id = ?", vals)
        conn.commit()

    def save_embedding(
        self,
        emb_id: str,
        profile_id: str,
        emb: np.ndarray,
        thumb_path: str,
        quality: float,
        source: str = "auto",
    ) -> None:
        clean_source = "manual" if source == "manual" else "auto"
        conn = self.conn_mgr.get_connection()
        conn.execute(
            """INSERT INTO face_embeddings
               (id, profile_id, embedding_blob, thumbnail_path, quality_score, source, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                emb_id,
                profile_id,
                emb.astype(np.float32).tobytes(),
                thumb_path,
                quality,
                clean_source,
                time.time(),
            ),
        )
        conn.commit()

    def trim_source_embeddings(
        self, profile_id: str, source: str, keep_limit: int = 8
    ) -> None:
        clean_source = "manual" if source == "manual" else "auto"
        conn = self.conn_mgr.get_connection()
        excess_rows = conn.execute(
            """SELECT id, thumbnail_path FROM face_embeddings
               WHERE profile_id = ? AND COALESCE(source, 'auto') = ?
               ORDER BY created_at DESC, quality_score DESC
               LIMIT -1 OFFSET ?""",
            (profile_id, clean_source, keep_limit),
        ).fetchall()
        for r in excess_rows:
            p = Path("storage") / r["thumbnail_path"]
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
            conn.execute("DELETE FROM face_embeddings WHERE id = ?", (r["id"],))
        if excess_rows:
            conn.commit()

    def delete_embedding(self, profile_id: str, emb_id: str) -> None:
        conn = self.conn_mgr.get_connection()
        row = conn.execute(
            "SELECT thumbnail_path FROM face_embeddings WHERE id = ? AND profile_id = ?",
            (emb_id, profile_id),
        ).fetchone()
        if row:
            p = Path("storage") / row["thumbnail_path"]
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
            conn.execute(
                "DELETE FROM face_embeddings WHERE id = ? AND profile_id = ?",
                (emb_id, profile_id),
            )
            conn.commit()

    def delete_profile(self, profile_id: str) -> None:
        conn = self.conn_mgr.get_connection()
        rows = conn.execute(
            "SELECT thumbnail_path FROM face_embeddings WHERE profile_id = ?", (profile_id,)
        ).fetchall()
        for r in rows:
            p = Path("storage") / r["thumbnail_path"]
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        conn.execute("DELETE FROM face_profiles WHERE id = ?", (profile_id,))
        conn.commit()

    def merge_profiles(
        self, target_id: str, source_ids: List[str], metadata_updates: Optional[dict] = None
    ) -> None:
        sources = [sid for sid in source_ids if sid != target_id]
        if not sources:
            if metadata_updates:
                self.update_profile(target_id, metadata_updates)
            return

        conn = self.conn_mgr.get_connection()
        all_ids = [target_id] + sources
        placeholders = ",".join(["?"] * len(all_ids))

        agg = conn.execute(
            f"SELECT SUM(seen_count) as total_seen, MAX(last_seen) as max_seen FROM face_profiles WHERE id IN ({placeholders})",
            tuple(all_ids),
        ).fetchone()

        src_placeholders = ",".join(["?"] * len(sources))
        conn.execute(
            f"UPDATE face_embeddings SET profile_id = ? WHERE profile_id IN ({src_placeholders})",
            tuple([target_id] + sources),
        )

        conn.execute(f"DELETE FROM face_profiles WHERE id IN ({src_placeholders})", tuple(sources))
        conn.commit()

        self.trim_source_embeddings(target_id, "manual", keep_limit=15)
        self.trim_source_embeddings(target_id, "auto", keep_limit=8)

        updates = {
            "seen_count": int(agg["total_seen"] or 1),
            "last_seen": float(agg["max_seen"] or time.time()),
        }
        if metadata_updates:
            updates.update(metadata_updates)
        self.update_profile(target_id, updates)