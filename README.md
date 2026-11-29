# Sentinel NVR Fullstack + SQLite Auto-Conocimiento Facial

## Arquitectura de Datos (`storage/`)
* **`sentinel.db`:** Base de datos SQLite (Modo WAL) con toda la configuración, usuarios, cámaras, eventos y perfiles faciales (cero archivos YAML/JSON sueltos).
* **`models/`:** Modelos descargados automáticamente (YOLO11n, YuNet, SFace).
* **`faces/thumbs/`:** Miniaturas de rostros recortadas automáticamente para perfilamiento.
* **`snapshots/` y `clips/`:** Capturas y grabaciones MP4 administradas por la cuota de disco.

## Arrancar
1. Backend: `cd sentinel-nvr`, instala requirements y ejecuta `python main.py`. (Se inicializará `sentinel.db` con usuario `admin` y pass `TuPasswordLocal2026`).
2. Frontend: `cd sentinel-ui`, instala dependencias con `npm install` y usa `npm start`.
3. Abre http://localhost:4200 y ve a la pestaña **Perfiles Faciales** para gestionar los rostros detectados.


# Sentinel NVR Fullstack (Python FastAPI + Angular 19 + TailwindCSS + PrimeNG)

## 1. Arrancar el Backend (`sentinel-nvr`)
```bash
cd sentinel-nvr
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate


py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

## 2. Arrancar el Frontend (`sentinel-ui`)
En otra terminal (requiere Node.js 18+ / 20+):
```bash
cd sentinel-ui
npm install
npm start
```
Abre `http://localhost:4200` (el proxy redirige automáticamente `/api` y `/media` al backend en el puerto `8000`).

### Modo Producción (Todo servido desde Python en puerto 8000)
Si deseas compilar el frontend para no tener que abrir Node.js cada vez:
```bash
cd sentinel-ui
npm run build
```
Esto genera los archivos estáticos en `sentinel-nvr/web/dist/sentinel-ui/browser`, y FastAPI los servirá directamente en `http://localhost:8000`.



Comprimi codig: python -c "import os, zipfile, pathlib; excl_dirs={'__pycache__','node_modules','.angular','.git','.venv','venv','.idea','.vscode','dist','storage'}; excl_exts={'.pyc','.pyo','.pyd','.db','.sqlite','.sqlite3','.mp4','.jpg','.jpeg','.png','.onnx','.pt','.log'}; out=pathlib.Path('sentinel-source.zip'); f=zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED); [f.write(os.path.join(root,fn),pathlib.Path(os.path.join(root,fn)).as_posix()) for base in ('sentinel-nvr','sentinel-ui') if os.path.exists(base) for root,dirs,files in os.walk(base) for _ in [dirs.__setitem__(slice(None),[d for d in dirs if d not in excl_dirs])] for fn in files if pathlib.Path(fn).suffix.lower() not in excl_exts]; f.close(); print('ZIP generado:', out.resolve())"



Get-ChildItem -Recurse -Force -Directory -Include "__pycache__",".pytest_cache",".mypy_cache",".ruff_cache","*.egg-info" | Where-Object { $_.FullName -notmatch '\\(\.venv|venv|node_modules)\\' } | Remove-Item -Recurse -Force; Get-ChildItem -Recurse -Force -File -Include "*.pyc","*.pyo","*.pyd" | Where-Object { $_.FullName -notmatch '\\(\.venv|venv|node_modules)\\' } | Remove-Item -Force