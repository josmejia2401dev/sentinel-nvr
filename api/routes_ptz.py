from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/ptz", tags=["PTZ"])


class MoveRequest(BaseModel):
    pan: float = Field(..., ge=-1.0, le=1.0)
    tilt: float = Field(..., ge=-1.0, le=1.0)
    duration: float = Field(0.35, ge=0.05, le=2.0)


@router.post("/{cam_id}/move")
def move(cam_id: str, b: MoveRequest, r: Request):
    nvr = r.app.state.nvr
    p = nvr.ptz_controllers.get(cam_id)
    ok = p.move(b.pan, b.tilt, b.duration) if p and p.is_ready else False
    if ok:
        nvr.auto_tracker.notify_manual_move(cam_id)
    return {"ok": ok}


@router.post("/{cam_id}/preset/{preset_id}")
def preset(cam_id: str, preset_id: str, r: Request):
    nvr = r.app.state.nvr
    ok = nvr.auto_tracker.trigger_return_home(cam_id, preset_id)
    return {"ok": ok}


@router.post("/{cam_id}/preset/{preset_id}/set")
def set_home_preset(cam_id: str, preset_id: str, r: Request):
    nvr = r.app.state.nvr
    p = nvr.ptz_controllers.get(cam_id)
    if not p or not p.is_ready:
        raise HTTPException(status_code=503, detail="Control PTZ ONVIF no disponible en esta cámara")

    worker = nvr.workers.get(cam_id)
    ref_frame = worker.get_frame() if worker else None

    saved_token = p.set_preset(preset_id, preset_name="Home", reference_frame=ref_frame)
    if not saved_token:
        raise HTTPException(
            status_code=502,
            detail="El firmware de la cámara rechazó el guardado del Preset ONVIF",
        )

    cam = next((c for c in nvr.cam_repo.get_all() if c.id == cam_id), None)
    if cam:
        cam.ptz.home_preset = saved_token
        nvr.cam_repo.save(cam)
        nvr.reload_cameras()

    nvr.auto_tracker.mark_at_home(cam_id)
    return {"ok": True, "preset_token": saved_token}