import time
import uuid
from typing import List, Optional
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

router = APIRouter(prefix="/profiles", tags=["Perfiles"])


class ProfileUpdate(BaseModel):
    name: Optional[str] = None
    category: Optional[str] = None
    notes: Optional[str] = None
    lives_in_house: Optional[bool] = None
    relation_tag: Optional[str] = None
    auto_learn: Optional[bool] = None


class ProfileMergeRequest(BaseModel):
    target_id: str
    source_ids: List[str]
    name: Optional[str] = None
    category: Optional[str] = None
    lives_in_house: Optional[bool] = None
    relation_tag: Optional[str] = None
    notes: Optional[str] = None


@router.get("")
def get_profiles(request: Request):
    return {"profiles": request.app.state.nvr.fac_repo.get_all_profiles()}


@router.post("")
async def create_profile_with_photos(
    request: Request,
    name: str = Form(...),
    category: str = Form("household"),
    lives_in_house: bool = Form(True),
    relation_tag: str = Form("Residente"),
    notes: str = Form(""),
    auto_learn: bool = Form(True),
    files: List[UploadFile] = File(...),
):
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="El nombre es obligatorio")
    if not files:
        raise HTTPException(status_code=400, detail="Debes adjuntar al menos una foto")

    image_items = []
    for f in files:
        raw = await f.read()
        if raw:
            image_items.append((f.filename or "foto.jpg", raw))

    if not image_items:
        raise HTTPException(status_code=400, detail="Las imágenes enviadas están vacías")

    nvr = request.app.state.nvr
    now = time.time()
    profile_id = f"prof_{uuid.uuid4().hex[:8]}"

    nvr.fac_repo.save_profile(
        {
            "id": profile_id,
            "name": clean_name,
            "category": category,
            "notes": notes,
            "lives_in_house": lives_in_house,
            "relation_tag": relation_tag,
            "auto_learn": auto_learn,
            "created_at": now,
            "last_seen": now,
            "seen_count": 0,
        }
    )

    result = nvr.face_identifier.extract_and_enroll_images(profile_id, image_items)
    if result["added"] == 0:
        nvr.fac_repo.delete_profile(profile_id)
        raise HTTPException(
            status_code=400,
            detail="No se pudo detectar ningún rostro claro en las fotos subidas. "
            + "; ".join(result["errors"]),
        )

    profile = nvr.fac_repo.get_profile_by_id(profile_id)
    return {
        "ok": True,
        "profile": profile,
        "added": result["added"],
        "errors": result["errors"],
    }


@router.post("/{profile_id}/photos")
async def add_photos_to_profile(
    profile_id: str,
    request: Request,
    files: List[UploadFile] = File(...),
):
    nvr = request.app.state.nvr
    existing = nvr.fac_repo.get_profile_by_id(profile_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Perfil no encontrado")

    image_items = []
    for f in files:
        raw = await f.read()
        if raw:
            image_items.append((f.filename or "foto.jpg", raw))

    result = nvr.face_identifier.extract_and_enroll_images(profile_id, image_items)
    if result["added"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No se detectó ningún rostro claro en las imágenes. "
            + "; ".join(result["errors"]),
        )

    profile = nvr.fac_repo.get_profile_by_id(profile_id)
    return {
        "ok": True,
        "profile": profile,
        "added": result["added"],
        "errors": result["errors"],
    }


@router.delete("/{profile_id}/embeddings/{embedding_id}")
def delete_profile_embedding(profile_id: str, embedding_id: str, request: Request):
    nvr = request.app.state.nvr
    nvr.fac_repo.delete_embedding(profile_id, embedding_id)
    nvr.face_identifier.reload_known_faces()
    profile = nvr.fac_repo.get_profile_by_id(profile_id)
    return {"ok": True, "profile": profile}


@router.put("/{profile_id}")
def update_profile(profile_id: str, updates: ProfileUpdate, request: Request):
    nvr = request.app.state.nvr
    d = {k: v for k, v in updates.model_dump().items() if v is not None}
    nvr.fac_repo.update_profile(profile_id, d)
    nvr.face_identifier.reload_known_faces()
    return {"ok": True}


@router.post("/merge")
def merge_profiles(body: ProfileMergeRequest, request: Request):
    if not body.target_id or not body.source_ids:
        raise HTTPException(status_code=400, detail="Debes indicar perfil destino y perfiles origen")
    nvr = request.app.state.nvr
    meta = {
        k: v
        for k, v in {
            "name": body.name,
            "category": body.category,
            "lives_in_house": body.lives_in_house,
            "relation_tag": body.relation_tag,
            "notes": body.notes,
        }.items()
        if v is not None
    }
    nvr.fac_repo.merge_profiles(body.target_id, body.source_ids, meta)
    nvr.face_identifier.reload_known_faces()
    return {"ok": True}


@router.delete("/{profile_id}")
def delete_profile(profile_id: str, request: Request):
    nvr = request.app.state.nvr
    nvr.fac_repo.delete_profile(profile_id)
    nvr.face_identifier.reload_known_faces()
    return {"ok": True}