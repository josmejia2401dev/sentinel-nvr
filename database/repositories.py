import json
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
from database.connection import SQLiteConnectionManager
from domain.models import CameraConfig, DetectionConfig, GlobalSettings, PTZConfig


class SQLiteSettingsRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self._conn_mgr = conn_mgr

    def get_global(self) -> GlobalSettings:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        data = {r["key"]: json.loads(r["value_json"]) for r in rows}
        return GlobalSettings(**data)

    def save_global(self, settings: GlobalSettings) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            for k, v in settings.model_dump().items():
                conn.execute(
                    "INSERT INTO settings (key, value_json) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (k, json.dumps(v)),
                )
            conn.commit()


class SQLiteCameraRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self._conn_mgr = conn_mgr

    def get_all(self, only_enabled: bool = False) -> List[CameraConfig]:
        conn = self._conn_mgr.get_connection()
        sql = "SELECT * FROM cameras"
        if only_enabled:
            sql += " WHERE enabled = 1"
        rows = conn.execute(sql).fetchall()
        result: List[CameraConfig] = []
        for r in rows:
            ptz_dict = json.loads(r["ptz_json"])
            det_dict = json.loads(r["detection_json"])
            result.append(
                CameraConfig(
                    id=r["id"],
                    name=r["name"],
                    enabled=bool(r["enabled"]),
                    rtsp_url=r["rtsp_url"],
                    ptz=PTZConfig(**ptz_dict),
                    detection=DetectionConfig(**det_dict),
                )
            )
        return result

    def save(self, cam: CameraConfig) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            conn.execute(
                """
                INSERT INTO cameras (id, name, enabled, rtsp_url, ptz_json, detection_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    enabled = excluded.enabled,
                    rtsp_url = excluded.rtsp_url,
                    ptz_json = excluded.ptz_json,
                    detection_json = excluded.detection_json
                """,
                (
                    cam.id,
                    cam.name,
                    1 if cam.enabled else 0,
                    cam.rtsp_url,
                    json.dumps(cam.ptz.model_dump()),
                    json.dumps(cam.detection.model_dump()),
                ),
            )
            conn.commit()

    def delete(self, cam_id: str) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            conn.execute("DELETE FROM cameras WHERE id = ?", (cam_id,))
            conn.commit()


class SQLiteEventRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self._conn_mgr = conn_mgr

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

    @classmethod
    def _hydrate_event(cls, row) -> dict:
        d = dict(row)
        d["detected_names"] = json.loads(d.pop("detected_names_json", "[]") or "[]")
        raw_meta = d.pop("video_meta_json", None)
        d["video_meta"] = json.loads(raw_meta) if raw_meta else None
        d["is_live"] = d.get("clip_status") == "recording"

        clip_rel = d.get("clip_path")
        if clip_rel and d.get("clip_status") == "ready":
            clip_abs = Path("storage") / clip_rel
            if clip_abs.exists():
                if not d["video_meta"]:
                    size_bytes = clip_abs.stat().st_size
                    d["video_meta"] = {
                        "filename": clip_abs.name,
                        "extension": clip_abs.suffix.lower(),
                        "size_bytes": size_bytes,
                        "size_mb": round(size_bytes / (1024 * 1024), 2),
                    }
                if "duration_sec" not in d["video_meta"] or not d["video_meta"]["duration_sec"]:
                    d["video_meta"]["duration_sec"] = cls._probe_duration_sec(clip_abs)
        return d

    def save_event(self, ev: dict) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, camera_id, camera_name, event_type, timestamp,
                    max_confidence, person_count, detected_names_json,
                    snapshot_path, clip_path, clip_status, video_meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["event_id"],
                    ev["camera_id"],
                    ev["camera_name"],
                    ev["event_type"],
                    ev["timestamp"],
                    ev["max_confidence"],
                    ev["person_count"],
                    json.dumps(ev.get("detected_names", [])),
                    ev.get("snapshot_path"),
                    ev.get("clip_path"),
                    ev.get("clip_status", "disabled"),
                    json.dumps(ev["video_meta"]) if ev.get("video_meta") else None,
                ),
            )
            conn.commit()

    def update_event_details(self, event_id: str, updates: dict) -> None:
        conn = self._conn_mgr.get_connection()
        fields = []
        vals = []
        if "event_type" in updates:
            fields.append("event_type = ?")
            vals.append(updates["event_type"])
        if "person_count" in updates:
            fields.append("person_count = ?")
            vals.append(updates["person_count"])
        if "max_confidence" in updates:
            fields.append("max_confidence = ?")
            vals.append(updates["max_confidence"])
        if "detected_names" in updates:
            fields.append("detected_names_json = ?")
            vals.append(json.dumps(updates["detected_names"]))
        if not fields:
            return
        vals.append(event_id)
        with self._conn_mgr.write_lock:
            conn.execute(f"UPDATE events SET {', '.join(fields)} WHERE event_id = ?", vals)
            conn.commit()

    def update_event_clip(
        self, event_id: str, clip_status: str, video_meta: Optional[dict] = None
    ) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            conn.execute(
                "UPDATE events SET clip_status = ?, video_meta_json = ? WHERE event_id = ?",
                (clip_status, json.dumps(video_meta) if video_meta else None, event_id),
            )
            conn.commit()

    def get_recent_events(
        self, limit: int = 50, min_duration_sec: Optional[float] = None
    ) -> List[dict]:
        conn = self._conn_mgr.get_connection()
        fetch_limit = max(limit * 4, 200) if min_duration_sec else limit
        rows = conn.execute(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (fetch_limit,)
        ).fetchall()
        hydrated = [self._hydrate_event(r) for r in rows]

        if min_duration_sec is not None and min_duration_sec > 0:
            hydrated = [
                ev
                for ev in hydrated
                if ev.get("is_live")
                or float((ev.get("video_meta") or {}).get("duration_sec") or 0.0)
                >= float(min_duration_sec)
            ]

        return hydrated[:limit]

    def delete_event(self, event_id: str) -> Optional[dict]:
        conn = self._conn_mgr.get_connection()
        row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if not row:
            return None
        ev = self._hydrate_event(row)
        with self._conn_mgr.write_lock:
            conn.execute("DELETE FROM events WHERE event_id = ?", (event_id,))
            conn.commit()
        return ev

    def delete_events_bulk(self, event_ids: List[str]) -> List[dict]:
        if not event_ids:
            return []
        conn = self._conn_mgr.get_connection()
        placeholders = ",".join("?" for _ in event_ids)
        rows = conn.execute(
            f"SELECT * FROM events WHERE event_id IN ({placeholders})", event_ids
        ).fetchall()
        deleted = [self._hydrate_event(r) for r in rows]
        with self._conn_mgr.write_lock:
            conn.execute(f"DELETE FROM events WHERE event_id IN ({placeholders})", event_ids)
            conn.commit()
        return deleted

    def get_all_events_for_quota(self) -> List[dict]:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute("SELECT * FROM events ORDER BY timestamp ASC").fetchall()
        return [self._hydrate_event(r) for r in rows]

    def get_storage_usage_bytes(self) -> int:
        total = 0
        for sub in ["snapshots", "clips"]:
            p = Path("storage") / sub
            if p.exists():
                for f in p.iterdir():
                    if f.is_file():
                        total += f.stat().st_size
        return total


class SQLiteFaceRepository:
    def __init__(self, conn_mgr: SQLiteConnectionManager):
        self._conn_mgr = conn_mgr
        self._ensure_source_column()

    def _ensure_source_column(self) -> None:
        conn = self._conn_mgr.get_connection()
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(face_embeddings)").fetchall()]
        if "source" not in cols:
            with self._conn_mgr.write_lock:
                conn.execute(
                    "ALTER TABLE face_embeddings ADD COLUMN source TEXT NOT NULL DEFAULT 'manual'"
                )
                conn.commit()

    def _hydrate_profile(self, conn, row) -> dict:
        p = dict(row)
        p["lives_in_house"] = bool(p.get("lives_in_house", 0))
        p["auto_learn"] = bool(p.get("auto_learn", 1))
        embs = conn.execute(
            """
            SELECT id, thumbnail_path, quality_score, COALESCE(source, 'manual') AS source
            FROM face_embeddings
            WHERE profile_id = ?
            ORDER BY CASE WHEN COALESCE(source, 'manual') = 'manual' THEN 0 ELSE 1 END,
                     quality_score DESC
            """,
            (p["id"],),
        ).fetchall()
        emb_list = [dict(e) for e in embs]
        p["embeddings"] = emb_list
        p["thumbnails"] = [e["thumbnail_path"] for e in emb_list if e.get("thumbnail_path")]
        p["manual_count"] = sum(1 for e in emb_list if e.get("source") == "manual")
        p["auto_count"] = sum(1 for e in emb_list if e.get("source") == "auto")
        p["embedding_count"] = len(emb_list)
        return p

    def get_all_profiles(self) -> List[dict]:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute("SELECT * FROM profiles ORDER BY last_seen DESC").fetchall()
        return [self._hydrate_profile(conn, r) for r in rows]

    def get_profile_by_id(self, profile_id: str) -> Optional[dict]:
        conn = self._conn_mgr.get_connection()
        row = conn.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
        return self._hydrate_profile(conn, row) if row else None

    def save_profile(self, p: dict) -> None:
        conn = self._conn_mgr.get_connection()
        with self._conn_mgr.write_lock:
            conn.execute(
                """
                INSERT INTO profiles (
                    id, name, category, notes, lives_in_house, relation_tag,
                    auto_learn, created_at, last_seen, seen_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    category = excluded.category,
                    notes = excluded.notes,
                    lives_in_house = excluded.lives_in_house,
                    relation_tag = excluded.relation_tag,
                    auto_learn = excluded.auto_learn,
                    last_seen = excluded.last_seen,
                    seen_count = excluded.seen_count
                """,
                (
                    p["id"],
                    p["name"],
                    p.get("category", "unidentified"),
                    p.get("notes", ""),
                    1 if p.get("lives_in_house") else 0,
                    p.get("relation_tag", "Visitante"),
                    1 if p.get("auto_learn", True) else 0,
                    p.get("created_at", 0),
                    p.get("last_seen", 0),
                    p.get("seen_count", 1),
                ),
            )
            conn.commit()

    def update_profile(self, profile_id: str, updates: dict) -> None:
        if not updates:
            return
        conn = self._conn_mgr.get_connection()
        fields = []
        vals = []
        for k, v in updates.items():
            if k in {"lives_in_house", "auto_learn"}:
                v = 1 if v else 0
            fields.append(f"{k} = ?")
            vals.append(v)
        vals.append(profile_id)
        with self._conn_mgr.write_lock:
            conn.execute(f"UPDATE profiles SET {', '.join(fields)} WHERE id = ?", vals)
            conn.commit()

    def save_embedding(
        self,
        emb_id: str,
        profile_id: str,
        feat: np.ndarray,
        thumb_rel: str,
        quality: float,
        source: str = "manual",
    ) -> None:
        conn = self._conn_mgr.get_connection()
        blob = feat.astype(np.float32).tobytes()
        with self._conn_mgr.write_lock:
            conn.execute(
                """
                INSERT INTO face_embeddings (id, profile_id, vector_blob, thumbnail_path, quality_score, source)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (emb_id, profile_id, blob, thumb_rel, float(quality), source),
            )
            conn.commit()

    def trim_source_embeddings(self, profile_id: str, source: str, keep_limit: int) -> None:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute(
            """
            SELECT id, thumbnail_path FROM face_embeddings
            WHERE profile_id = ? AND COALESCE(source, 'manual') = ?
            ORDER BY quality_score DESC
            """,
            (profile_id, source),
        ).fetchall()
        to_remove = rows[keep_limit:]
        if not to_remove:
            return
        with self._conn_mgr.write_lock:
            for r in to_remove:
                conn.execute("DELETE FROM face_embeddings WHERE id = ?", (r["id"],))
                if r["thumbnail_path"]:
                    p = Path("storage") / r["thumbnail_path"]
                    if p.exists():
                        try:
                            p.unlink()
                        except Exception:
                            pass
            conn.commit()

    def delete_embedding(self, profile_id: str, emb_id: str) -> None:
        conn = self._conn_mgr.get_connection()
        row = conn.execute(
            "SELECT thumbnail_path FROM face_embeddings WHERE id = ? AND profile_id = ?",
            (emb_id, profile_id),
        ).fetchone()
        with self._conn_mgr.write_lock:
            conn.execute(
                "DELETE FROM face_embeddings WHERE id = ? AND profile_id = ?",
                (emb_id, profile_id),
            )
            conn.commit()
        if row and row["thumbnail_path"]:
            p = Path("storage") / row["thumbnail_path"]
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

    def merge_profiles(self, target_id: str, source_ids: List[str], meta: dict) -> None:
        conn = self._conn_mgr.get_connection()
        clean_sources = [sid for sid in source_ids if sid != target_id]
        with self._conn_mgr.write_lock:
            for sid in clean_sources:
                conn.execute(
                    "UPDATE face_embeddings SET profile_id = ? WHERE profile_id = ?",
                    (target_id, sid),
                )
                conn.execute("DELETE FROM profiles WHERE id = ?", (sid,))
            conn.commit()
        if meta:
            self.update_profile(target_id, meta)

    def delete_profile(self, profile_id: str) -> None:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute(
            "SELECT thumbnail_path FROM face_embeddings WHERE profile_id = ?", (profile_id,)
        ).fetchall()
        with self._conn_mgr.write_lock:
            conn.execute("DELETE FROM face_embeddings WHERE profile_id = ?", (profile_id,))
            conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
            conn.commit()
        for r in rows:
            if r["thumbnail_path"]:
                p = Path("storage") / r["thumbnail_path"]
                if p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass

    def get_embeddings_pools(self) -> Dict[str, Dict[str, np.ndarray]]:
        conn = self._conn_mgr.get_connection()
        rows = conn.execute(
            "SELECT id, profile_id, vector_blob, COALESCE(source, 'manual') AS source FROM face_embeddings"
        ).fetchall()
        pools: Dict[str, Dict[str, np.ndarray]] = {"manual": {}, "auto": {}}
        for r in rows:
            vec = np.frombuffer(r["vector_blob"], dtype=np.float32).reshape(1, -1)
            key = f"{r['profile_id']}::{r['id']}"
            bucket = "auto" if r["source"] == "auto" else "manual"
            pools[bucket][key] = vec
        return pools