"""API + веб-морда. Задачи выполняются по одной (GPU одна): этапы — отдельные скрипты,
запускаются последовательно как подпроцессы, лог каждого — в jobs/<id>/logs/."""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DATA = Path(os.environ.get("DATA_DIR", "/data"))
JOBS = DATA / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
APP_DIR = Path(__file__).parent
PRESETS = {path.stem: json.loads(path.read_text(encoding="utf-8"))
           for path in sorted((APP_DIR / "presets").glob("*.json"))}

STAGES = [
    ("s1_prepare", "Фото: фон, ориентиры, кропы"),
    ("s2_shapes", "Генерация формы (GPU)"),
    ("s3_head", "Голова: силуэты и цвет"),
    ("s3b_detail", "3DDFA / Portrait"),
    ("s4_body", "Тело: цвет и положение головы"),
    ("s4t_texture", "Текстура (Hunyuan3D-Paint, GPU)"),
    ("s5_assemble", "Сборка, масштаб, подставка"),
    ("s6_export", "Палитра и 3MF"),
]

app = FastAPI(title="figurine3d")
q: "queue.Queue[str]" = queue.Queue()


def read_state(jd: Path) -> dict:
    return json.loads((jd / "state.json").read_text(encoding="utf-8"))


def write_state(jd: Path, **kw):
    st = read_state(jd) if (jd / "state.json").exists() else {}
    st.update(kw)
    tmp = jd / "state.json.tmp"
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(jd / "state.json")


def run_job(job_id: str, start_from: Optional[str] = None):
    jd = JOBS / job_id
    (jd / "logs").mkdir(exist_ok=True)
    names = [s for s, _ in STAGES]
    i0 = names.index(start_from) if start_from else 0
    t0 = time.time()
    write_state(jd, status="running", started=t0, error=None, error_log=None)
    for i, (stage, title) in enumerate(STAGES):
        if i < i0:
            continue
        write_state(jd, stage=stage, stage_title=title, stage_index=i, stage_count=len(STAGES))
        ts = time.time()
        with open(jd / "logs" / f"{stage}.log", "w", encoding="utf-8") as lf:
            rc = subprocess.call([sys.executable, "-u", "-m", f"stages.{stage}", str(jd)],
                                 cwd=APP_DIR, stdout=lf, stderr=subprocess.STDOUT)
        times = read_state(jd).get("times", {})
        times[stage] = round(time.time() - ts, 1)
        write_state(jd, times=times)
        if rc != 0:
            tail = (jd / "logs" / f"{stage}.log").read_text(encoding="utf-8", errors="replace")[-3000:]
            write_state(jd, status="error", error=f"{title}: ошибка (код {rc})", error_log=tail)
            return
    write_state(jd, status="done", stage=None, finished=time.time(), total_sec=round(time.time() - t0))


def worker():
    while True:
        item = q.get()
        job_id, start = item if isinstance(item, tuple) else (item, None)
        try:
            run_job(job_id, start)
        except Exception as e:  # noqa
            write_state(JOBS / job_id, status="error", error=str(e))
        q.task_done()


threading.Thread(target=worker, daemon=True).start()

# незавершённые задачи после рестарта контейнера — в ошибку
for jd in (() if os.getenv("FIGURINE_REPLAY") else JOBS.iterdir()):
    if (jd / "state.json").exists() and read_state(jd).get("status") in ("queued", "running"):
        write_state(jd, status="error", error="прервано перезапуском сервера")


def save_upload(jd: Path, name: str, f: Optional[UploadFile]):
    if f is None or not f.filename:
        return
    ext = Path(f.filename).suffix.lower() or ".jpg"
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"):
        raise HTTPException(400, f"{name}: неподдерживаемый формат {ext}")
    with open(jd / "input" / f"{name}{ext}", "wb") as out:
        shutil.copyfileobj(f.file, out)


@app.get("/api/presets")
def list_presets():
    return PRESETS


@app.post("/api/jobs")
async def create_job(request: Request, front: UploadFile = File(...), profile1: Optional[UploadFile] = File(None),
                     profile2: Optional[UploadFile] = File(None), body: Optional[UploadFile] = File(None),
                     height_mm: float = Form(150), colors: int = Form(1), base: bool = Form(True),
                     refine: bool = Form(False), quality: str = Form("portrait"), seed: int = Form(12345), head_scale: float = Form(1.12, ge=.95, le=1.25),
                     profile1_side: str = Form("auto"), body_mirror: bool = Form(False),
                     preset: str = Form("")):
    if preset and preset not in PRESETS:
        raise HTTPException(422, "Unknown preset")
    if preset == "jersey20" and not (body and body.filename):
        raise HTTPException(422, "Для формы №9 нужно фото в полный рост")
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    jd = JOBS / job_id
    (jd / "input").mkdir(parents=True)
    save_upload(jd, "front", front)
    save_upload(jd, "profile1", profile1)
    save_upload(jd, "profile2", profile2)
    save_upload(jd, "body", body)
    params = dict(height_mm=height_mm, colors=max(1, min(16, colors)), base=base, refine=refine,
                  quality=quality, seed=seed, head_scale=head_scale, mode="graft", texture=colors > 1,
                  profile1_side=profile1_side if profile1_side in ("left", "right") else "auto",
                  body_mirror=body_mirror)
    if preset:
        submitted = await request.form()
        params.update({k: v for k, v in PRESETS[preset].items()
                       if k not in params or k not in submitted})
        params.update(preset=preset, texture=params["colors"] > 1)
    (jd / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    write_state(jd, id=job_id, status="queued", created=time.time(), params=params)
    q.put(job_id)
    return {"id": job_id}


@app.post("/api/jobs/{job_id}/rerun")
async def rerun(job_id: str, from_stage: str = Form("s3_head"), colors: Optional[int] = Form(None),
                height_mm: Optional[float] = Form(None), base: Optional[bool] = Form(None),
                refine: Optional[bool] = Form(None), profile1_side: Optional[str] = Form(None),
                body_mirror: Optional[bool] = Form(None), head_scale: Optional[float] = Form(None, ge=.95, le=1.25)):
    """Перезапуск с этапа (без повторной генерации на GPU, если from_stage >= s3)."""
    jd = JOBS / job_id
    if not jd.exists():
        raise HTTPException(404)
    if from_stage not in [s for s, _ in STAGES]:
        raise HTTPException(400, "нет такого этапа")
    p = json.loads((jd / "params.json").read_text(encoding="utf-8"))
    for k, v in dict(colors=colors, height_mm=height_mm, base=base, refine=refine,
                     profile1_side=profile1_side, body_mirror=body_mirror, head_scale=head_scale).items():
        if v is not None:
            p[k] = v
    (jd / "params.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
    (jd / "warnings.json").unlink(missing_ok=True)
    write_state(jd, status="queued", params=p, error=None, error_log=None)
    q.put((job_id, from_stage))
    return {"id": job_id}


def job_view(jd: Path) -> dict:
    st = read_state(jd)
    for name in ("palette.json",):
        f = jd / "out" / name
        if f.exists():
            st["palette"] = json.loads(f.read_text(encoding="utf-8"))
    for f, key in ((jd / "figure" / "figure.json", "figure"), (jd / "warnings.json", "warnings")):
        if f.exists():
            st[key] = json.loads(f.read_text(encoding="utf-8"))
    prep = jd / "prep.json"
    if prep.exists():
        views = json.loads(prep.read_text(encoding="utf-8")).get("views", {})
        st["p1_detected"] = next((v for v, d in views.items() if d.get("source") == "profile1"), None)
    st["files"] = sorted(str(p.relative_to(jd)).replace("\\", "/") for p in jd.rglob("*")
                         if p.is_file() and p.suffix in (".png", ".glb", ".3mf", ".log", ".ply"))
    st["queue_len"] = q.qsize()
    return st


@app.get("/api/jobs")
def list_jobs():
    out = []
    for jd in sorted(JOBS.iterdir(), reverse=True):
        if (jd / "state.json").exists():
            st = read_state(jd)
            out.append({k: st.get(k) for k in ("id", "status", "created", "stage_title", "total_sec")})
    return out


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    jd = JOBS / job_id
    if not (jd / "state.json").exists():
        raise HTTPException(404)
    return JSONResponse(job_view(jd))


@app.get("/api/jobs/{job_id}/files/{path:path}")
def get_file(job_id: str, path: str):
    jd = (JOBS / job_id).resolve()
    f = (jd / path).resolve()
    if jd not in f.parents or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, filename=f.name if f.suffix == ".3mf" else None)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    jd = (JOBS / job_id).resolve()
    if JOBS.resolve() not in jd.parents or not jd.exists():
        raise HTTPException(404)
    shutil.rmtree(jd)
    return {"ok": True}


app.mount("/", StaticFiles(directory=APP_DIR / "web", html=True), name="web")
