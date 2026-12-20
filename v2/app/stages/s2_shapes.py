"""Этап 2. Генерация геометрии Hunyuan3D-2mv (одна загрузка модели на голову и тело).

Голова: front + left + right кропы головы.  Тело: только front (фото в рост).
Выход: shapes/head_raw.ply, [shapes/body_raw.ply]
"""
import gc
import os
import time

import torch
from PIL import Image

from .common import job_dir, params, load_json, log

QUALITY = {
    "portrait": ("hunyuan3d-dit-v2-mv", 50, 512),
    #          subfolder                       steps  octree
    "fast":   ("hunyuan3d-dit-v2-mv-turbo",     8,    256),
    "normal": ("hunyuan3d-dit-v2-mv",           30,   320),
    "high":   ("hunyuan3d-dit-v2-mv",           50,   384),
}


def ensure_weights(repo, subfolder):
    """Качаем только config + safetensors (штатный загрузчик тянет ещё и .ckpt — вдвое больше).
    Кладём туда, где hy3dgen ищет локальные веса: $HY3DGEN_MODELS/<repo>/<subfolder>."""
    from huggingface_hub import snapshot_download
    root = os.path.expanduser(os.environ.get("HY3DGEN_MODELS", "~/.cache/hy3dgen"))
    target = os.path.join(root, repo, subfolder)
    if os.path.exists(os.path.join(target, "config.yaml")) and any(
            f.endswith(".safetensors") for f in os.listdir(target)):
        return
    log(f"скачиваю веса {repo}/{subfolder} (один раз)...")
    t = time.time()
    snapshot_download(repo_id=repo, allow_patterns=[f"{subfolder}/config.yaml", f"{subfolder}/*.safetensors"],
                      local_dir=os.path.join(root, repo))
    log(f"веса {subfolder} скачаны за {time.time() - t:.0f}s")


def load_pipeline(subfolder, repo="tencent/Hunyuan3D-2mv", flash=True):
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    ensure_weights(repo, subfolder)
    ensure_weights("tencent/Hunyuan3D-2", "hunyuan3d-vae-v2-0-turbo")   # для FlashVDM
    # Модули создаются сразу в fp16: иначе пик RAM = веса fp16 + модель fp32 (> 7 ГБ),
    # и OOM-killer убивает процесс в VM Docker. Итог тот же — пайплайн всё равно работает в fp16.
    torch.set_default_dtype(torch.float16)
    try:
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            repo, subfolder=subfolder, variant="fp16")
        gc.collect()
        if flash:
            pipe.enable_flashvdm()
    finally:
        torch.set_default_dtype(torch.float32)
    gc.collect()
    return pipe


def cleanup(mesh, max_faces):
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    if max_faces is None:
        return mesh
    mesh = FaceReducer()(mesh, max_facenum=max_faces)
    return mesh


def main():
    jd = job_dir()
    p = params(jd)
    prep = load_json(jd / "prep.json")
    sub, steps, octree = QUALITY.get(p["quality"], QUALITY["normal"])
    out = jd / "shapes"
    out.mkdir(exist_ok=True)

    whole = p.get("mode") == "whole" and "body" in prep
    # голова — multiview-модель по 3 кропам; тело — одно-видовая Hunyuan3D-2 (детальнее по одному фото)
    jobs = []
    if not whole:
        jobs.append(("head", (sub, "tencent/Hunyuan3D-2mv"),
                     {v: Image.open(jd / "prep" / d["file"]).convert("RGBA") for v, d in prep["views"].items()},
                     octree, None if p["quality"] == "portrait" else 200_000))
    if "body" in prep and not whole and os.getenv("REUSE_BODY_SHAPE") == "1":
        if not (out / "body_raw.ply").is_file():
            raise FileNotFoundError(out / "body_raw.ply")
        log("Повторное использование подготовленной геометрии тела")
    elif "body" in prep:
        jobs.append(("body", ("hunyuan3d-dit-v2-0", "tencent/Hunyuan3D-2"),
                     Image.open(jd / "prep" / prep["body"]["file"]).convert("RGBA"),
                     max(octree, 512), 1_000_000))
    # Keep the multiview model when there are real profile images.
    choice = p.get("head_model", "auto")
    if choice == "auto":
        choice = "single" if p["quality"] == "portrait" and len(prep["views"]) == 1 else "mv"
    if not whole and choice == "single":
        jobs[0] = ("head", ("hunyuan3d-dit-v2-0", "tencent/Hunyuan3D-2"),
                   jobs[0][2]["front"], octree, jobs[0][4])
    elif not whole and choice == "turbo":
        jobs[0] = ("head", (QUALITY["fast"][0], "tencent/Hunyuan3D-2mv"), *jobs[0][2:])

    pipe, loaded = None, None
    for name, model, img_in, oct_, max_faces in jobs:
        if loaded != model:
            pipe = None
            gc.collect()
            torch.cuda.empty_cache()
            t = time.time()
            pipe = load_pipeline(model[0], repo=model[1], flash=p.get("flash", True))
            loaded = model
            log(f"модель {model[0]} загружена за {time.time() - t:.0f}s")
        log(f"{name}: {model[0]}, seed={p['seed']}, resolution={oct_}")
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with torch.inference_mode():
            mesh = pipe(image=img_in, num_inference_steps=8 if model[0].endswith("turbo") else steps, octree_resolution=oct_,
                        num_chunks=int(os.environ.get("NUM_CHUNKS", 8000)), generator=torch.manual_seed(int(p["seed"])),
                        output_type="trimesh")[0]
        log(f"{name} raw={len(mesh.faces)} peak_MiB={torch.cuda.max_memory_allocated()//1048576}")
        mesh = cleanup(mesh, max_faces)
        mesh.export(out / f"{name}_raw.ply")
        log(f"{name}: {len(mesh.faces)} граней, {time.time() - t:.0f}s")
        gc.collect()
        torch.cuda.empty_cache()

    log("shapes OK")


if __name__ == "__main__":
    main()
