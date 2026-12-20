"""Этап 4t. Фотореалистичная текстура тела (Hunyuan3D-Paint) + фото поверх там, где оно видно.

1) Hunyuan3D-Paint по фото в рост рисует текстуру всей модели (спина, бока, низ) — без бликов/теней.
   Paint работает с упрощённой копией меша (xatlas на 500k граней — очень долго).
2) Цвет переносится на плотный меш (ближайшая точка упрощённой копии -> UV -> пиксель текстуры).
3) Где модель видна на фото спереди — берём само фото (лицо, номер на футболке, клетка):
   это и есть фотореализм. Paint подгоняется по тону к фото, переход — плавный по нормали.
Выход: body/body.ply (цвет вершин заменён), body/textured_low.glb
"""
import gc
import os
import time

import numpy as np
import trimesh
from PIL import Image

from .common import job_dir, params, load_json, log, warn

PAINT_REPO = "tencent/Hunyuan3D-2"
PAINT_SUB = "hunyuan3d-paint-v2-0-turbo"


def _no_to(fn):
    """Загрузка diffusers-пайплайна без переноса на GPU (8 ГБ VRAM) — дальше выгрузка в RAM."""
    import diffusers
    orig = diffusers.DiffusionPipeline.to
    diffusers.DiffusionPipeline.to = lambda self, *a, **k: self
    try:
        return fn()
    finally:
        diffusers.DiffusionPipeline.to = orig


PATCH_MARK = "# figurine3d: low-RAM loader"
LOWRAM_LOADER = PATCH_MARK + '''
        st_path = os.path.join(pretrained_model_name_or_path, 'diffusion_pytorch_model.safetensors')
        if os.path.exists(st_path):
            from accelerate import init_empty_weights
            from safetensors.torch import load_file
            with init_empty_weights():
                unet = UNet2p5DConditionModel(UNet2DConditionModel(**config))
            sd = {k: v.to(torch_dtype) for k, v in load_file(st_path).items()}
            unet.load_state_dict(sd, strict=False, assign=True)
            return unet
'''


def patch_unet_loader():
    """Штатный загрузчик UNet Paint читает .bin на 7.3 ГБ целиком (+ fp32-модель) — в VM Docker OOM.
    Подменяем: пустая модель + fp16 safetensors (3.7 ГБ) с assign=True."""
    import glob
    root = os.path.join(os.environ.get("HF_HOME", "/models/hf"), "hub", "models--tencent--Hunyuan3D-2")
    for f in glob.glob(os.path.join(root, "snapshots", "*", PAINT_SUB, "unet", "modules.py")):
        src = open(f, encoding="utf-8").read()
        if PATCH_MARK in src:
            continue
        anchor = "            config = json.load(file)\n"
        assert anchor in src, "формат modules.py изменился"
        src = src.replace(anchor, anchor + LOWRAM_LOADER, 1)
        real = os.path.realpath(f)
        os.remove(f)                       # снапшот — симлинк на blob: пишем свой файл
        open(f, "w", encoding="utf-8").write(src)
        log(f"загрузчик UNet Paint пропатчен ({real})")


def run_paint(mesh, image):
    """Hunyuan3DPaintPipeline.__call__, но модели грузятся по очереди и выгружаются:
    в VM Docker ~7.6 ГБ RAM, две модели сразу не помещаются."""
    import torch
    from hy3dgen.texgen import pipelines as P
    from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover
    from hy3dgen.texgen.utils.multiview_utils import Multiview_Diffusion_Net
    from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

    P.Hunyuan3DPaintPipeline.load_models = lambda self: None
    pipe = P.Hunyuan3DPaintPipeline.from_pretrained(PAINT_REPO, subfolder=PAINT_SUB)
    patch_unet_loader()
    cfg = pipe.config

    t = time.time()
    delight = _no_to(lambda: Light_Shadow_Remover(cfg))
    delight.pipeline.enable_model_cpu_offload()
    prompt = delight(pipe.recenter_image(image))
    del delight
    gc.collect(); torch.cuda.empty_cache()
    log(f"Paint: блики/тени сняты за {time.time() - t:.0f}s")

    mesh = mesh_uv_wrap(mesh)
    pipe.render.load_mesh(mesh)
    elevs, azims, wts = cfg.candidate_camera_elevs, cfg.candidate_camera_azims, cfg.candidate_view_weights
    normal_maps = pipe.render_normal_multiview(elevs, azims, use_abs_coor=True)
    position_maps = pipe.render_position_multiview(elevs, azims)
    camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[elev] +
                   {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in zip(azims, elevs)]

    t = time.time()
    mv = _no_to(lambda: Multiview_Diffusion_Net(cfg))
    mv.pipeline.enable_model_cpu_offload()
    views = mv([prompt], normal_maps + position_maps, camera_info)
    del mv
    gc.collect(); torch.cuda.empty_cache()
    log(f"Paint: {len(views)} видов за {time.time() - t:.0f}s")

    views = [v.resize((cfg.render_size, cfg.render_size)) for v in views]
    texture, mask = pipe.bake_from_multiview(views, elevs, azims, wts, method=cfg.merge_method)
    mask_np = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    texture = pipe.texture_inpaint(texture, mask_np)
    pipe.render.set_texture(texture)
    return pipe.render.save_mesh()


def lab_match(src, ref):
    """Подгонка src к ref по среднему и разбросу в Lab (тон Paint -> тон фото)."""
    import cv2
    to = lambda c: cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_RGB2LAB)[:, 0].astype(float)
    s, r = to(src), to(ref)
    ms, ss, mr, sr = s.mean(0), s.std(0) + 1e-3, r.mean(0), r.std(0) + 1e-3
    return ms, ss, mr, sr


def apply_match(c, stats):
    import cv2
    ms, ss, mr, sr = stats
    lab = cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_RGB2LAB)[:, 0].astype(float)
    k = np.clip(sr / ss, 0.7, 1.4)
    lab = (lab - ms) * k + mr
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_LAB2RGB)[:, 0].astype(float)


def sample_texture(low, pts):
    """Цвет текстуры low в точках pts: ближайшая грань (KD-дерево по центрам) -> проекция на её
    плоскость -> барицентрики -> UV -> пиксель. Генератор/Paint могли сдвинуть-отмасштабировать меш —
    выравниваем по габаритам."""
    from scipy.spatial import cKDTree
    lo_b, hi_b = low.bounds
    lo_p, hi_p = pts.min(0), pts.max(0)
    s = (hi_b - lo_b).max() / max((hi_p - lo_p).max(), 1e-9)
    q = (pts - (lo_p + hi_p) / 2) * s + (lo_b + hi_b) / 2
    tri = low.triangles
    _, cand = cKDTree(tri.mean(1)).query(q, k=6)
    best_d = np.full(len(q), np.inf)
    best_f = np.zeros(len(q), int)
    best_b = np.zeros((len(q), 3))
    for j in range(cand.shape[1]):
        f = cand[:, j]
        T = tri[f]
        bary = trimesh.triangles.points_to_barycentric(T, q)
        bary = np.clip(bary, 0, None)
        bary /= bary.sum(1, keepdims=True) + 1e-12
        p = (T * bary[:, :, None]).sum(1)
        d = np.linalg.norm(p - q, axis=1)
        m = d < best_d
        best_d[m], best_f[m], best_b[m] = d[m], f[m], bary[m]
    uv = (low.visual.uv[low.faces[best_f]] * best_b[:, :, None]).sum(1)
    mat = low.visual.material
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    img = np.asarray(img.convert("RGB"))
    H, W = img.shape[:2]
    u = np.clip((uv[:, 0] % 1) * (W - 1), 0, W - 1).astype(int)
    v = np.clip((1 - uv[:, 1] % 1) * (H - 1), 0, H - 1).astype(int)
    log(f"перенос текстуры: средн. расстояние до упрощённой копии {np.median(best_d) / s:.5f}")
    return img[v, u].astype(float)


def main():
    jd = job_dir()
    p = params(jd)
    prep = load_json(jd / "prep.json")
    if "body" not in prep or not (jd / "body" / "body.ply").exists():
        log("нет фото в рост — текстура не нужна")
        return
    if not p.get("texture", True):
        log("текстура выключена")
        return
    body = trimesh.load(jd / "body" / "body.ply", process=False, force="mesh")
    photo_w = np.load(jd / "body" / "photo_weight.npy") if (jd / "body" / "photo_weight.npy").exists() \
        else np.zeros(len(body.vertices))
    photo_rgb = body.visual.vertex_colors[:, :3].astype(float)

    from hy3dgen.shapegen import FaceReducer
    low = FaceReducer()(body.copy(), max_facenum=int(p.get("paint_faces", 60000)))
    low = trimesh.Trimesh(low.vertices, low.faces, process=True)
    log(f"упрощённая копия для Paint: {len(low.faces)} граней")

    img = Image.open(jd / "prep" / prep["body"]["file"]).convert("RGBA")
    t = time.time()
    textured = run_paint(low, img)
    log(f"текстура готова за {time.time() - t:.0f}s")
    textured.export(jd / "body" / "textured_low.glb")

    paint = sample_texture(textured, body.vertices)
    w = np.clip(photo_w, 0, 1)
    ok = w > 0.6
    if ok.sum() > 1000:
        stats = lab_match(paint[ok], photo_rgb[ok])
        paint = apply_match(paint, stats)
        log("Paint подогнан по тону к фото")
    # фото там, где оно видно прямо; плавный переход к Paint на боках
    ww = np.clip((w - 0.25) / 0.5, 0, 1)
    # штаны/обувь: узор (клетка) сзади правдоподобно продолжить сквозной проекцией фото;
    # футболку — нет (зеркальный номер на спине)
    wb_f = jd / "body" / "photo_weight_back.npy"
    pf = jd / "body" / "body_parts.npy"
    if wb_f.exists() and pf.exists():
        from .parts import BOTTOM, SHOES
        parts = np.load(pf)
        wb = np.clip((np.load(wb_f) - 0.15) / 0.4, 0, 1) * np.isin(parts, [BOTTOM, SHOES])
        ww = np.maximum(ww, wb)
        log(f"сзади фото на штанах/обуви: {(wb > 0.5).mean() * 100:.0f}% вершин")
    ww = ww[:, None]
    colors = ww * photo_rgb + (1 - ww) * paint
    body.visual.vertex_colors = np.c_[np.clip(colors, 0, 255), np.full(len(colors), 255)].astype(np.uint8)
    body.export(jd / "body" / "body_tex.ply")             # body.ply (цвет с фото) не трогаем — повторный запуск
    log(f"фото использовано у {(ww[:, 0] > 0.5).mean() * 100:.0f}% вершин, остальное — Paint")
    log("texture OK")


if __name__ == "__main__":
    main()
