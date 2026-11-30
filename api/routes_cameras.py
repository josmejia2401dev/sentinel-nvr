import asyncio
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from core.config import STREAM_QUALITY_PROFILES, resolve_stream_profile
from core.network_configurator import ONVIFNetworkConfigurator
from core.stream_encoder import stream_frame_cache
from domain.models import CameraConfig

router = APIRouter(prefix="/cameras", tags=["Cámaras"])


class StaticIPRequest(BaseModel):
    interface_token: str
    ip_address: str
    prefix_length: int = Field(24, ge=8, le=30)
    gateway: str = ""


@router.get("")
def list_cameras(request: Request):
    nvr = request.app.state.nvr
    items = []
    for k, v in nvr.configs.items():
        w = nvr.workers.get(k)
        p = nvr.ptz_controllers.get(k)
        items.append(
            {
                "id": k,
                "name": v.name,
                "connected": w.is_connected if w else False,
                "ptz_enabled": v.ptz.enabled,
                "ptz_ready": p.is_ready if p else False,
                "auto_tracking": v.ptz.auto_tracking,
            }
        )
    return {"cameras": items}


@router.get("/stream-profiles")
def list_stream_profiles():
    return {
        "profiles": [
            {
                "key": p.key,
                "label": p.label,
                "max_width": p.max_width,
                "max_height": p.max_height,
                "jpeg_quality": p.jpeg_quality,
            }
            for p in STREAM_QUALITY_PROFILES.values()
        ]
    }


@router.get("/config")
def get_all_camera_configs(request: Request):
    return {"cameras": [c.model_dump() for c in request.app.state.nvr.cam_repo.get_all()]}


@router.post("/config")
def create_camera_config(cam: CameraConfig, request: Request):
    repo = request.app.state.nvr.cam_repo
    if any(c.id == cam.id for c in repo.get_all()):
        raise HTTPException(status_code=400, detail="Ya existe una cámara con ese ID")
    repo.save(cam)
    request.app.state.nvr.reload_cameras()
    return {"ok": True, "camera": cam.model_dump()}


@router.put("/{cam_id}/config")
def update_camera_config(cam_id: str, updated: CameraConfig, request: Request):
    repo = request.app.state.nvr.cam_repo
    existing = next((c for c in repo.get_all() if c.id == cam_id), None)
    if not existing:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")

    updated.id = cam_id
    repo.save(updated)
    request.app.state.nvr.reload_cameras()
    return {"ok": True, "camera": updated.model_dump()}


@router.delete("/{cam_id}/config")
def delete_camera_config(cam_id: str, request: Request):
    repo = request.app.state.nvr.cam_repo
    existing = next((c for c in repo.get_all() if c.id == cam_id), None)
    if not existing:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")

    repo.delete(cam_id)
    stream_frame_cache.clear_camera(cam_id)
    request.app.state.nvr.reload_cameras()
    return {"ok": True}


@router.post("/{cam_id}/reconnect")
def reconnect_camera(cam_id: str, request: Request):
    nvr = request.app.state.nvr
    stream_frame_cache.clear_camera(cam_id)
    ok = nvr.reconnect_camera(cam_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Cámara no encontrada o deshabilitada")
    return {"ok": True, "camera_id": cam_id}


@router.get("/{cam_id}/metrics")
def get_camera_metrics(
    cam_id: str,
    request: Request,
    quality: Optional[str] = Query(None, description="Perfil de calidad consultado"),
):
    nvr = request.app.state.nvr
    worker = nvr.workers.get(cam_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")

    w_stats = (
        worker.get_stats()
        if hasattr(worker, "get_stats")
        else {
            "connected": worker.is_connected,
            "rtsp_fps": 0.0,
            "width": 0,
            "height": 0,
            "last_frame_age_sec": -1.0,
        }
    )
    profile_key = resolve_stream_profile(quality).key if quality else None
    tx_stats = stream_frame_cache.get_transfer_stats(cam_id, profile_key=profile_key)

    src_w = int(w_stats.get("width") or 0)
    src_h = int(w_stats.get("height") or 0)
    source_resolution = f"{src_w}x{src_h}" if src_w > 0 and src_h > 0 else "--"

    eff_w = tx_stats["stream_width"] or src_w
    eff_h = tx_stats["stream_height"] or src_h
    resolution = f"{eff_w}x{eff_h}" if eff_w > 0 and eff_h > 0 else "--"

    return {
        "camera_id": cam_id,
        "quality": tx_stats["quality"],
        "connected": w_stats["connected"],
        "rtsp_fps": w_stats["rtsp_fps"],
        "stream_fps": tx_stats["stream_fps"],
        "source_width": src_w,
        "source_height": src_h,
        "source_resolution": source_resolution,
        "width": eff_w,
        "height": eff_h,
        "resolution": resolution,
        "transfer_kb_s": tx_stats["transfer_kb_s"],
        "bitrate_mbps": tx_stats["bitrate_mbps"],
        "last_frame_age_sec": w_stats["last_frame_age_sec"],
        "active_viewers": tx_stats["active_viewers"],
    }


@router.get("/{cam_id}/network")
def get_camera_network(cam_id: str, request: Request):
    repo = request.app.state.nvr.cam_repo
    cam = next((c for c in repo.get_all() if c.id == cam_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")
    try:
        return ONVIFNetworkConfigurator.get_network_info(cam)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"La cámara no respondió consulta de red ONVIF: {exc}",
        )


@router.post("/{cam_id}/network/static-ip")
def set_camera_static_ip(cam_id: str, body: StaticIPRequest, request: Request):
    repo = request.app.state.nvr.cam_repo
    cam = next((c for c in repo.get_all() if c.id == cam_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")

    old_ip = cam.ptz.host
    try:
        ONVIFNetworkConfigurator.set_static_ip(
            cam, body.interface_token, body.ip_address, body.prefix_length, body.gateway
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"El firmware bloqueó el cambio de IP por ONVIF ({exc}). "
                "Usa la dirección MAC mostrada para reservar la IP en tu router."
            ),
        )

    if old_ip and old_ip != body.ip_address:
        cam.ptz.host = body.ip_address
        cam.rtsp_url = cam.rtsp_url.replace(old_ip, body.ip_address)
        repo.save(cam)
        request.app.state.nvr.reload_cameras()

    return {"ok": True, "camera": cam.model_dump()}


@router.get("/{cam_id}/stream")
def stream_mjpeg(
    cam_id: str,
    request: Request,
    quality: str = Query("auto", description="Perfil de calidad: auto, low, sd, hd, fhd"),
):
    nvr = request.app.state.nvr
    worker = nvr.workers.get(cam_id)
    if not worker:
        raise HTTPException(status_code=404, detail="Cámara no encontrada")

    profile = resolve_stream_profile(quality)

    async def gen():
        last_sent_seq = -1
        stream_frame_cache.register_viewer(cam_id, profile.key)
        try:
            while not getattr(nvr, "is_stopping", False):
                if await request.is_disconnected():
                    break

                if hasattr(worker, "get_annotated_with_seq"):
                    frame, seq = worker.get_annotated_with_seq()
                else:
                    frame = worker.get_annotated_frame()
                    seq = last_sent_seq + 1 if frame is not None else -1

                if frame is not None and seq != last_sent_seq:
                    jpeg_bytes = stream_frame_cache.get_encoded_jpeg(cam_id, frame, seq, profile)
                    if jpeg_bytes:
                        last_sent_seq = seq
                        stream_frame_cache.record_sent(cam_id, len(jpeg_bytes), profile.key)
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg_bytes)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpeg_bytes
                            + b"\r\n"
                        )
                await asyncio.sleep(profile.frame_interval_sec)
        finally:
            stream_frame_cache.unregister_viewer(cam_id, profile.key)

    headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Stream-Quality": profile.key,
    }
    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers=headers,
    )