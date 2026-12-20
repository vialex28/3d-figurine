"""Этап 4. Тело: ориентация как у головы, цвет из фото в рост, ориентиры головы на теле.

Спина красится тем же снимком (ортопроекция насквозь) — для одежды это обычно верно,
голова всё равно заменяется.
Выход: body/body.ply, body/body.json  (пропускается, если фото в рост нет)
"""
import numpy as np
import trimesh
from PIL import Image

from .common import (erode_alpha, job_dir, load_json, save_json, log, project, fit_ortho, zbuffer_visible,
                     sample_image, propagate_colors)


def main():
    jd = job_dir()
    prep = load_json(jd / "prep.json")
    if "body" not in prep:
        log("тела нет — пропуск")
        return
    out = jd / "body"
    out.mkdir(exist_ok=True)
    (out / "body_tex.ply").unlink(missing_ok=True)           # текстура от прошлого прогона устарела
    head = load_json(jd / "head" / "head.json", {"rotation": np.eye(4).tolist()})
    b = prep["body"]

    mesh = trimesh.load(jd / "shapes" / "body_raw.ply", process=True, force="mesh")
    mesh.apply_transform(np.array(head["rotation"]))   # канон генератора тот же, что у головы

    rgba = np.array(Image.open(jd / "prep" / b["file"]).convert("RGBA"))
    mask = rgba[..., 3] > 127
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    top, bottom, cu = rows[0], rows[-1], 0.5 * (cols[0] + cols[-1])

    v = mesh.vertices
    n = mesh.vertex_normals
    uv, depth = project(v, "front")
    f, s = fit_ortho(uv, top, bottom, cu)
    px = f(uv)
    smp = sample_image(erode_alpha(rgba), px).astype(float)
    inside = smp[:, 3] > 200
    vis_f = zbuffer_visible(px, depth, mask.shape)
    vis_b = zbuffer_visible(px, -depth, mask.shape)
    # спина красится «насквозь» тем же пикселем; но если перед телом рука (селфи с телефоном),
    # там на снимке рука — такие точки спины не красим, достраиваем от соседей
    back_ok = np.ones(len(v), bool)
    if b.get("arms"):
        import cv2
        arm = np.zeros(mask.shape, np.uint8)
        th = max(3, int(0.45 * b.get("shoulder_w", 0.25 * mask.shape[1])))
        for chain in b["arms"]:
            pts = np.round(np.array(chain)).astype(int)
            cv2.polylines(arm, [pts.reshape(-1, 1, 2)], False, 1, th)
            cv2.circle(arm, tuple(pts[-1]), int(1.2 * th), 1, -1)   # кисть с телефоном
        ui = np.clip(np.round(px[:, 0]).astype(int), 0, mask.shape[1] - 1)
        vi = np.clip(np.round(px[:, 1]).astype(int), 0, mask.shape[0] - 1)
        in_arm = arm[vi, ui] > 0
        # видимая глубина спереди в этом пикселе
        H_, W_ = mask.shape
        zf = np.full(H_ * W_, -np.inf)
        np.maximum.at(zf, vi * W_ + ui, depth)
        from scipy.ndimage import maximum_filter
        zf = maximum_filter(zf.reshape(H_, W_), size=9).ravel()   # вершин меньше, чем пикселей
        gap = zf[vi * W_ + ui] - depth
        arm_thick = 0.6 * th / s                                       # толщина руки в единицах меша
        back_ok = ~(in_arm & (gap > 0.8 * arm_thick))
        log(f"тело: под руками на спине не красим {(~back_ok & (n[:, 2] < 0)).sum()} вершин")
    w = (np.clip(n[:, 2], 0, 1) ** 2 * vis_f
         + 0.9 * np.clip(-n[:, 2], 0, 1) ** 2 * vis_b * back_ok) * inside
    known = w > 0.05
    # вес «фото видно прямо» (для этапа текстуры: тут берём фото, а не Paint)
    np.save(out / "photo_weight.npy", (np.clip(n[:, 2], 0, 1) * vis_f * inside).astype(np.float32))
    np.save(out / "photo_weight_back.npy",
            (np.clip(-n[:, 2], 0, 1) * vis_b * back_ok * inside).astype(np.float32))
    colors = np.zeros((len(v), 3))
    colors[known] = smp[known, :3]
    log(f"тело: цвет из фото у {known.mean() * 100:.0f}% вершин")
    colors = propagate_colors(mesh, colors, known)
    mesh.visual.vertex_colors = np.c_[np.clip(colors, 0, 255), np.full(len(v), 255)].astype(np.uint8)
    pf = jd / "prep" / "parts_body.png"
    if pf.exists():
        from .parts import sample_labels, propagate_labels, smooth_labels_vertices
        lab = sample_labels(np.array(Image.open(pf)), px)
        from .parts import NPARTS, SKIN
        # кожу «насквозь» на спину не переносим: там, где спереди рука, сзади почти всегда одежда;
        # тыльная сторона рук получит кожу от соседей (рука тонкая)
        kn = known & (lab > 0) & ~((lab == SKIN) & (n[:, 2] < 0.15))
        wts = np.ones(NPARTS)
        wts[SKIN] = 0.25                      # спина/бока под руками — скорее одежда, чем кожа
        parts = propagate_labels(mesh, np.where(kn, lab, 0), kn, weights=wts)
        parts = smooth_labels_vertices(mesh, parts, iters=3)
        np.save(out / "body_parts.npy", parts.astype(np.uint8))
        log("части тела: " + ", ".join(f"{k}:{(parts == k).mean() * 100:.0f}%" for k in np.unique(parts)))

    mt, mc = uv[:, 1].min(), 0.5 * (uv[:, 0].min() + uv[:, 0].max())
    to_y = lambda vpx: float(-((vpx - top) / s + mt))
    to_x = lambda upx: float((upx - cu) / s + mc)
    nose_x = to_x(b["nose"][0])
    head_top = to_y(b["head_top"])
    chin_y = to_y(b["chin"][1])
    # центр головы по глубине: середина z-диапазона вершин в полосе головы
    band = (v[:, 1] > chin_y) & (np.abs(v[:, 0] - nose_x) < 0.6 * (head_top - chin_y))
    zc = float(0.5 * (v[band, 2].min() + v[band, 2].max())) if band.sum() > 20 else 0.0
    save_json(out / "body.json", dict(head_top=head_top, chin_y=chin_y, nose_x=nose_x, head_zc=zc,
                                      nose_y=to_y(b["nose"][1]),
                                      height=float(v[:, 1].max() - v[:, 1].min())))
    mesh.export(out / "body.ply")
    log("body OK")


if __name__ == "__main__":
    main()
