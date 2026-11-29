import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Ensure sentinel-nvr root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.server import create_app
from auth.session_manager import SessionManager
from core.config import API_PREFIX, LEGACY_API_PREFIX, STREAM_QUALITY_PROFILES, resolve_stream_profile
from core.stream_encoder import StreamFrameCache
from database.bootstrapper import DatabaseBootstrapper
from database.connection import SQLiteConnectionManager
from database.repositories import (
    SQLiteCameraRepository,
    SQLiteEventRepository,
    SQLiteFaceRepository,
    SQLiteSettingsRepository,
)
from domain.models import CameraConfig


class DummyWorker:
    def __init__(self, cam_id: str):
        self.cam_id = cam_id
        self.is_connected = True
        self._frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
        self._seq = 1

    def get_frame(self):
        return self._frame.copy()

    def get_annotated_frame(self):
        return self._frame.copy()

    def get_annotated_with_seq(self):
        return self._frame, self._seq


class DummyPTZ:
    def __init__(self):
        self.is_ready = True
        self.moves = []

    def move(self, pan, tilt, duration=0.35):
        self.moves.append((pan, tilt, duration))
        return True

    def set_preset(self, preset_id, preset_name="Home", reference_frame=None):
        return str(preset_id)


class DummyAutoTracker:
    def __init__(self):
        self.manual_notified = []
        self.home_triggered = []

    def notify_manual_move(self, cam_id):
        self.manual_notified.append(cam_id)

    def trigger_return_home(self, cam_id, preset_id=None):
        self.home_triggered.append((cam_id, preset_id))
        return True

    def mark_at_home(self, cam_id):
        pass


class DummyRecorder:
    def __init__(self):
        self._stopping = False

    def is_recording_event(self, event_id: str) -> bool:
        return False

    def stop_all(self) -> None:
        self._stopping = True


class DummyEventManager:
    def __init__(self):
        self.active_ids = set()

    def is_event_active(self, event_id: str) -> bool:
        return event_id in self.active_ids

    def clear_all_sessions(self) -> None:
        self.active_ids.clear()


class DummyFaceIdentifier:
    def reload_known_faces(self) -> int:
        return 0


class DummyStorageManager:
    def __init__(self, evt_repo):
        self.evt_repo = evt_repo
        self.max_bytes = 30 * 1073741824

    def get_usage_bytes(self) -> int:
        return 0

    def delete_event_media(self, event_id: str) -> None:
        self.evt_repo.delete_by_id(event_id)

    def purge_all_events(self) -> None:
        conn = self.evt_repo.conn_mgr.get_connection()
        conn.execute("DELETE FROM events")
        conn.commit()


def build_test_app(tmp_db: Path):
    # Reset singleton for isolated E2E test DB
    SQLiteConnectionManager._instance = None
    conn_mgr = SQLiteConnectionManager(str(tmp_db))
    DatabaseBootstrapper.bootstrap(conn_mgr)

    stg_repo = SQLiteSettingsRepository(conn_mgr)
    cam_repo = SQLiteCameraRepository(conn_mgr)
    evt_repo = SQLiteEventRepository(conn_mgr)
    fac_repo = SQLiteFaceRepository(conn_mgr)
    settings = stg_repo.get_global()

    cams = cam_repo.get_all(only_enabled=True)
    configs = {c.id: c for c in cams}
    workers = {c.id: DummyWorker(c.id) for c in cams}
    ptz_controllers = {c.id: DummyPTZ() for c in cams}

    nvr = SimpleNamespace(
        conn_mgr=conn_mgr,
        stg_repo=stg_repo,
        cam_repo=cam_repo,
        evt_repo=evt_repo,
        fac_repo=fac_repo,
        settings=settings,
        configs=configs,
        workers=workers,
        ptz_controllers=ptz_controllers,
        auto_tracker=DummyAutoTracker(),
        recorder=DummyRecorder(),
        event_manager=DummyEventManager(),
        face_identifier=DummyFaceIdentifier(),
        storage_manager=DummyStorageManager(evt_repo),
        is_stopping=False,
        reload_cameras=lambda: None,
        shutdown=lambda: conn_mgr.close_all(),
    )
    session_mgr = SessionManager(settings, conn_mgr)
    app = create_app(nvr_instance=nvr, session_mgr_instance=session_mgr, enable_signals=False)
    return app, nvr


def test_stream_frame_cache_deduplication_and_downscale():
    cache = StreamFrameCache()
    frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)

    p_low = resolve_stream_profile("low")
    b1 = cache.get_encoded_jpeg("cam1", frame, 1, p_low)
    b2 = cache.get_encoded_jpeg("cam1", frame, 1, p_low)
    assert b1 is not None and b1 == b2

    decoded = cv2.imdecode(np.frombuffer(b1, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[1] <= p_low.max_width and decoded.shape[0] <= p_low.max_height

    p_fhd = resolve_stream_profile("fhd")
    b_fhd = cache.get_encoded_jpeg("cam1", frame, 1, p_fhd)
    decoded_fhd = cv2.imdecode(np.frombuffer(b_fhd, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded_fhd.shape[1] == 1920 and decoded_fhd.shape[0] == 1080


def test_e2e_sentinel_api_v1_and_legacy_zero_regressions():
    with tempfile.TemporaryDirectory() as tmp:
        app, nvr = build_test_app(Path(tmp) / "test_sentinel.db")
        with TestClient(app) as client:
            # 1. Health check under /api/v1/sentinel and legacy /api
            r_health = client.get(f"{API_PREFIX}/health")
            assert r_health.status_code == 200
            body = r_health.json()
            assert body["status"] == "ok"
            assert body["api_prefix"] == "/api/v1/sentinel"
            assert set(body["stream_profiles"]) == {"auto", "low", "sd", "hd", "fhd"}

            assert client.get(f"{LEGACY_API_PREFIX}/health").status_code == 200

            # 2. Protected route rejects unauthenticated access
            assert client.get(f"{API_PREFIX}/cameras").status_code == 401

            # 3. CORS check for LAN (192.168.1.55) and Tailscale dummy
            for origin in ("http://192.168.1.55", "http://sentinel-tailscale-dummy.ts.net"):
                r_opt = client.options(
                    f"{API_PREFIX}/auth/login",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                    },
                )
                assert r_opt.status_code == 200
                assert r_opt.headers.get("access-control-allow-origin") == origin

            # 4. Login under /api/v1/sentinel/auth/login
            r_login = client.post(
                f"{API_PREFIX}/auth/login",
                json={"username": "admin", "password": "TuPasswordLocal2026"},
            )
            assert r_login.status_code == 200
            assert r_login.json()["ok"] is True

            # 5. Authenticated /me works on both /api/v1/sentinel and legacy /api
            assert client.get(f"{API_PREFIX}/auth/me").json()["authenticated"] is True
            assert client.get(f"{LEGACY_API_PREFIX}/auth/me").json()["authenticated"] is True

            # 6. Cameras & stream profiles
            r_cams = client.get(f"{API_PREFIX}/cameras")
            assert r_cams.status_code == 200
            cams = r_cams.json()["cameras"]
            assert len(cams) >= 1
            cam_id = cams[0]["id"]

            r_prof = client.get(f"{API_PREFIX}/cameras/stream-profiles")
            assert r_prof.status_code == 200
            assert len(r_prof.json()["profiles"]) == 5

            # 7. PTZ under /api/v1/sentinel/ptz/...
            r_ptz = client.post(
                f"{API_PREFIX}/ptz/{cam_id}/move",
                json={"pan": 0.4, "tilt": 0.0, "duration": 0.2},
            )
            assert r_ptz.status_code == 200 and r_ptz.json()["ok"] is True

            r_preset = client.post(f"{API_PREFIX}/ptz/{cam_id}/preset/1")
            assert r_preset.status_code == 200 and r_preset.json()["ok"] is True

            # 8. Events & Storage under /api/v1/sentinel/events
            r_ev = client.get(f"{API_PREFIX}/events")
            assert r_ev.status_code == 200 and "events" in r_ev.json()
            r_st = client.get(f"{API_PREFIX}/events/storage")
            assert r_st.status_code == 200 and "max_gb" in r_st.json()

            # 9. Profiles under /api/v1/sentinel/profiles
            r_faces = client.get(f"{API_PREFIX}/profiles")
            assert r_faces.status_code == 200 and "profiles" in r_faces.json()

            # 10. Logout clears session
            assert client.post(f"{API_PREFIX}/auth/logout").status_code == 200
            assert client.get(f"{API_PREFIX}/cameras").status_code == 401


if __name__ == "__main__":
    test_stream_frame_cache_deduplication_and_downscale()
    test_e2e_sentinel_api_v1_and_legacy_zero_regressions()
    print("ALL BACKEND E2E TESTS PASSED!")
