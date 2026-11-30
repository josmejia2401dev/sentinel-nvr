from typing import List, Optional
from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(prefix="/events", tags=["Eventos"])


class BulkDeleteEventsRequest(BaseModel):
    event_ids: List[str]


@router.get("")
def get_events(
    request: Request,
    limit: int = 50,
    camera_id: Optional[str] = None,
    min_duration_sec: Optional[float] = None,
):
    nvr = request.app.state.nvr
    events = nvr.evt_repo.list_recent(
        limit=limit, camera_id=camera_id, min_duration_sec=min_duration_sec
    )
    for ev in events:
        eid = ev["event_id"]
        is_live = nvr.event_manager.is_event_active(eid)
        ev["is_live"] = is_live

        if ev.get("clip_status") == "recording" and not ev.get("video_meta"):
            if not nvr.recorder.is_recording_event(eid):
                ev["clip_status"] = "failed"
    return {"events": events}


@router.post("/bulk-delete")
def bulk_delete_events(body: BulkDeleteEventsRequest, request: Request):
    sm = request.app.state.nvr.storage_manager
    deleted = 0
    for eid in body.event_ids:
        sm.delete_event_media(eid)
        deleted += 1
    return {"ok": True, "deleted_count": deleted}


@router.delete("")
def delete_all_events(request: Request):
    nvr = request.app.state.nvr
    nvr.recorder.stop_all()
    nvr.recorder._stopping = False
    nvr.event_manager.clear_all_sessions()
    nvr.storage_manager.purge_all_events()
    return {"ok": True}


@router.delete("/{event_id}")
def delete_event(event_id: str, request: Request):
    request.app.state.nvr.storage_manager.delete_event_media(event_id)
    return {"ok": True}


@router.get("/storage")
def get_storage(request: Request):
    sm = request.app.state.nvr.storage_manager
    ub, mb = sm.get_usage_bytes(), sm.max_bytes
    return {
        "used_gb": round(ub / 1073741824, 2),
        "max_gb": round(mb / 1073741824, 2),
        "percent": round((ub / mb) * 100, 1) if mb > 0 else 0,
    }