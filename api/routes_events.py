from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

router = APIRouter(prefix="/events", tags=["Eventos"])


class BulkDeleteEventsRequest(BaseModel):
    event_ids: List[str]


def _unlink_event_files(ev: dict) -> None:
    for field in ("snapshot_path", "clip_path"):
        rel = ev.get(field)
        if rel:
            p = Path("storage") / rel
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


@router.get("")
def get_events(
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    min_duration_sec: Optional[float] = Query(None, ge=0),
):
    repo = request.app.state.nvr.evt_repo
    return {"events": repo.get_recent_events(limit=limit, min_duration_sec=min_duration_sec)}


@router.get("/storage")
def get_storage_status(request: Request):
    nvr = request.app.state.nvr
    used_bytes = nvr.evt_repo.get_storage_usage_bytes()
    max_gb = float(nvr.settings.storage.get("max_storage_gb", 30))
    used_gb = round(used_bytes / (1024**3), 2)
    pct = round((used_gb / max_gb) * 100, 1) if max_gb > 0 else 0.0
    return {"used_gb": used_gb, "max_gb": max_gb, "percent": pct}


@router.post("/bulk-delete")
def bulk_delete_events(body: BulkDeleteEventsRequest, request: Request):
    repo = request.app.state.nvr.evt_repo
    deleted_items = repo.delete_events_bulk(body.event_ids)
    for ev in deleted_items:
        _unlink_event_files(ev)
    return {"ok": True, "deleted_count": len(deleted_items)}


@router.delete("/{event_id}")
def delete_event(event_id: str, request: Request):
    repo = request.app.state.nvr.evt_repo
    ev = repo.delete_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Evento no encontrado")
    _unlink_event_files(ev)
    return {"ok": True}