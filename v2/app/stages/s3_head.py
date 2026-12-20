"""Этап 3. Голова: ориентация, подгонка силуэтов к трём фото, цвет вершин из фото.

Подгонка силуэтов: для каждой горизонтальной полосы меша аффинно (масштаб+сдвиг)
переносим её крайние точки на края маски на фото. В профилях это ставит линию
лоб-нос-губы-подбородок и затылок ровно туда, где они на снимке; внутреннюю форму
полосы оставляем от генератора.

Выход: head/head.ply (цвет вершин), head/head.json
"""
import numpy as np
import trimesh
from PIL import Image

from .common import (erode_alpha, job_dir, params, load_json, save_json, log, warn, project, view_dir,
                     fit_ortho, zbuffer_visible, sample_image, propagate_colors, smooth_1d)

NBINS = 256


def load_view(jd, d):
    rgba = np.array(Image.open(jd / "prep" / d["file"]).convert("RGBA"))
    mask = rgba[..., 3] > 127
    cols = np.where(mask.any(0))[0]
    d = dict(d)
    d["center_u"] = 0.5 * (cols[0] + cols[-1])
    return rgba, mask, d


def rows_profile(vals, ys, y0, y1, fn):
    """Экстремум vals по полосам y."""
    bins = np.clip(((ys - y0) / (y1 - y0) * NBINS).astype(int), 0, NBINS - 1)
    out = np.full(NBINS, np.nan)
    order = np.argsort(bins)
    b, v = bins[order], vals[order]
    idx = np.r_[0, np.where(np.diff(b))[0] + 1]
    out[b[idx]] = fn.reduceat(v, idx)
    return out


def orient(mesh):
    """Канон генератора: лицо в +Z, Y вверх. Шероховатость сторон считаем для диагностики."""
    v = mesh.vertices
    y0, y1 = v[:, 1].min(), v[:, 1].max()
    h = y1 - y0
    band = (v[:, 1] > y0 + 0.25 * h) & (v[:, 1] < y1 - 0.15 * h)
    zmax = rows_profile(v[band, 2], v[band, 1], y0, y1, np.maximum)
    zmin = rows_profile(-v[band, 2], v[band, 1], y0, y1, np.maximum)
    xmax = rows_profile(v[band, 0], v[band, 1], y0, y1, np.maximum)
    xmin = rows_profile(-v[band, 0], v[band, 1], y0, y1, np.maximum)

    def rough(e):
        e = e[~np.isnan(e)]
        return float(np.abs(np.diff(smooth_1d(e, 1.5), 2)).sum())

    r = {"+z": rough(zmax), "-z": rough(zmin), "+x": rough(xmax), "-x": rough(xmin)}
    log("шероховатость сторон головы: " + ", ".join(f"{k}={v_:.3f}" for k, v_ in r.items()))
    # Hunyuan3D-2mv кладёт лицо в +Z, Y — вверх (проверено рендером); эвристика — только в лог
    return "+z", np.eye(4)


def silhouette_affine(mesh_u, ys, y0, y1, mask, fit_inv_row, to_mesh_u, clamp=(0.85, 1.18)):
    """a(y), b(y): u' = a*u + b, чтобы края полосы совпали с краями маски на фото."""
    lo = -rows_profile(-mesh_u, ys, y0, y1, np.maximum)
    hi = rows_profile(mesh_u, ys, y0, y1, np.maximum)
    yc = y0 + (np.arange(NBINS) + 0.5) / NBINS * (y1 - y0)
    vpx = fit_inv_row(yc)
    H, W = mask.shape
    tl = np.full(NBINS, np.nan)
    tr = np.full(NBINS, np.nan)
    for i, vp in enumerate(vpx):
        r = int(round(vp))
        if 0 <= r < H and mask[r].any():
            c = np.where(mask[r])[0]
            tl[i], tr[i] = to_mesh_u(c[0]), to_mesh_u(c[-1])
    # края маски шумят (отдельные волоски) — без этого полосы прыгают и на лице видны «ступеньки»
    from scipy.ndimage import median_filter

    def denoise(e):
        good = ~np.isnan(e)
        if good.sum() < 5:
            return e
        f = np.interp(np.arange(NBINS), np.where(good)[0], e[good])
        f = median_filter(f, size=9, mode="nearest")
        return np.where(good, f, np.nan)

    lo, hi, tl, tr = denoise(lo), denoise(hi), denoise(tl), denoise(tr)
    ok = ~np.isnan(lo) & ~np.isnan(tl) & ((hi - lo) > 1e-4)
    a = np.ones(NBINS)
    b = np.zeros(NBINS)
    a[ok] = np.clip((tr[ok] - tl[ok]) / (hi[ok] - lo[ok]), *clamp)
    b[ok] = 0.5 * (tl[ok] + tr[ok]) - a[ok] * 0.5 * (lo[ok] + hi[ok])
    lim = 0.08 * (hi[ok] - lo[ok])                       # сдвиг полосы — не больше 8% её ширины
    b[ok] = np.clip(b[ok], -lim, lim)
    # нижние 12% (срез шеи) и пустые полосы — без изменений, плавно
    t = (yc - y0) / (y1 - y0)
    w = np.clip((t - 0.06) / 0.08, 0, 1) * ok
    w = smooth_1d(w.astype(float), 6)
    a = 1 + smooth_1d((a - 1) * w, 6)
    b = smooth_1d(b * w, 6)
    return yc, a, b


def align_face(out, rgba, mesh, px, depth):
    """Пиксели вершин -> пиксели фото с поправкой по точкам лица (см. face_align)."""
    import cv2
    from . import face_align as fa
    H, W = rgba.shape[:2]
    render = fa.render_gray(mesh.vertices, mesh.vertex_normals, mesh.faces, px, depth, (H, W))
    render = cv2.medianBlur(render, 5)                     # крапинки z-буфера мешают детектору
    g = render.astype(float)
    lm_r = fa.landmarks(np.stack([g, g * 0.82, g * 0.7], -1).astype(np.uint8))   # «тон кожи» — детектор увереннее
    lm_p = fa.landmarks(rgba[..., :3])
    if lm_r is None or lm_p is None:
        log(f"совмещение лица: точки не найдены ({'рендер' if lm_r is None else 'фото'}) — без поправки")
        cv2.imwrite(str(out / "face_render.png"), render)
        return px
    warp, med = fa.fit_warp(lm_r, lm_p, max_shift=0.08 * W)
    log(f"совмещение лица: медианный сдвиг точек {med:.1f}px из {W}px")
    cv2.imwrite(str(out / "face_align.png"), fa.debug_image(render, rgba, lm_r, lm_p))
    return warp(px)


def main():
    jd = job_dir()
    p = params(jd)
    prep = load_json(jd / "prep.json")
    out = jd / "head"
    out.mkdir(exist_ok=True)
    if p.get("mode") == "whole" and "body" in prep:
        log("режим «цельная фигурка»: голова отдельно не собирается")
        return

    mesh = trimesh.load(jd / "shapes" / "head_raw.ply", process=True, force="mesh")
    if p["quality"] == "portrait" and len(mesh.faces) > 550000:
        # Keep the dense original on disk. Collapse short edges before fitting
        # to avoid moving slivers independently at nearly coincident vertices.
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=550000, qualitythr=1.,
            preservenormal=True, preservetopology=True, preserveboundary=True)
        reduced = ms.current_mesh()
        mesh = trimesh.Trimesh(reduced.vertex_matrix(), reduced.face_matrix(), process=False)
        del reduced, ms
    face, R = orient(mesh)
    mesh.apply_transform(R)
    log(f"лицо генератора смотрело в {face}")

    views = {}
    for name in ("front", "left", "right"):
        if name in prep["views"]:
            views[name] = load_view(jd, prep["views"][name])

    def fitter(name, verts):
        rgba, mask, d = views[name]
        uv, depth = project(verts, name)
        f, s = fit_ortho(uv, d["top"], d["cut"], d["center_u"])
        return uv, depth, f, s

    # ---------- подгонка силуэтов ----------
    if p["refine"]:
        v = mesh.vertices.copy()
        y0, y1 = v[:, 1].min(), v[:, 1].max()
        new = v.copy()
        maps = {}
        for name in views:
            rgba, mask, d = views[name]
            uv, _, f, s = fitter(name, v)
            mt = uv[:, 1].min()
            mc = 0.5 * (uv[:, 0].min() + uv[:, 0].max())
            yc, a, b = silhouette_affine(
                uv[:, 0], v[:, 1], y0, y1, mask,
                fit_inv_row=lambda y: (-y - mt) * s + d["top"],
                to_mesh_u=lambda px: (px - d["center_u"]) / s + mc)
            maps[name] = (yc, a, b)
            log(f"{name}: масштаб полос {a.min():.3f}..{a.max():.3f}")
        yc, a, b = maps["front"]
        new[:, 0] = np.interp(v[:, 1], yc, a) * v[:, 0] + np.interp(v[:, 1], yc, b)
        # left: u = -z  ->  z' = a z - b ;  right: u = z  ->  z' = a z + b
        zl = zr = None
        if "left" in maps:
            yc, a, b = maps["left"]
            zl = np.interp(v[:, 1], yc, a) * v[:, 2] - np.interp(v[:, 1], yc, b)
        if "right" in maps:
            yc, a, b = maps["right"]
            zr = np.interp(v[:, 1], yc, a) * v[:, 2] + np.interp(v[:, 1], yc, b)
        if zl is not None and zr is not None:
            half = 0.5 * (v[:, 0].max() - v[:, 0].min())
            wl = np.clip(0.5 + v[:, 0] / (0.6 * half), 0, 1)     # +x — левая сторона человека
            new[:, 2] = wl * zl + (1 - wl) * zr
        elif zl is not None or zr is not None:
            new[:, 2] = zl if zl is not None else zr
        mesh.vertices = new

    if p["quality"] == "portrait" and p.get("fit_face", True):
        from .portrait import fit
        rgba, mask, d = views["front"]
        uv, depth, f, s = fitter("front", mesh.vertices)
        report = fit(mesh, rgba, f(uv), depth.copy(), s)
        save_json(out / "portrait.json", report)
        log(str(report))
        if not report["applied"]:
            warn(jd, "Коррекция лица пропущена. " + report["reason"])

    # ---------- отладка: силуэт меша поверх фото ----------
    import cv2
    for name in views:
        rgba, mask, d = views[name]
        uv, depth, f, s_ = fitter(name, mesh.vertices)
        px = np.round(f(uv)).astype(int)
        img = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR) // 2
        m = np.zeros(mask.shape, np.uint8)
        ok = (px[:, 0] >= 0) & (px[:, 0] < mask.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < mask.shape[0])
        m[px[ok, 1], px[ok, 0]] = 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        cnt_mesh, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt_ph, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnt_ph, -1, (80, 220, 80), 2)       # зелёный — фото
        cv2.drawContours(img, cnt_mesh, -1, (60, 60, 255), 1)     # красный — модель
        cv2.imwrite(str(out / f"fit_{name}.png"), img)

    # ---------- цвет ----------
    verts = mesh.vertices
    normals = mesh.vertex_normals
    from .parts import NPARTS, sample_labels, propagate_labels, smooth_labels_vertices
    acc = np.zeros((len(verts), 3))
    wsum = np.zeros(len(verts))
    votes = np.zeros((len(verts), NPARTS))
    for name in views:
        rgba, mask, d = views[name]
        uv, depth, f, s = fitter(name, verts)
        px = f(uv)
        vis = zbuffer_visible(px, depth, mask.shape)
        spx = px
        if name == "front":
            spx = align_face(out, rgba, mesh, px, depth) if p.get("face_align", True) else px
        smp = sample_image(erode_alpha(rgba), spx).astype(float)
        cosn = np.clip(normals @ view_dir(name), 0, 1)
        w = cosn ** 2 * vis * (smp[:, 3] > 200) * (1.5 if name == "front" else 1.0)
        if name == "front":
            front_rgb, front_w = smp[:, :3].copy(), w.copy()
        acc += smp[:, :3] * w[:, None]
        wsum += w
        pf = jd / "prep" / f"parts_{name}.png"
        if pf.exists():
            lab = sample_labels(np.array(Image.open(pf)), px)
            wl = cosn ** 1.5 * vis * (lab > 0)
            votes[np.arange(len(verts)), lab] += wl
    known = wsum > 0.05
    colors = np.zeros((len(verts), 3))
    colors[known] = acc[known] / wsum[known, None]
    log(f"цвет из фото у {known.mean() * 100:.0f}% вершин, остальное — достраивается")
    if "front" in views:
        # где лицо хоть немного видно спереди — цвет только с анфаса (профили сняты при другом
        # свете: давали светлые полосы под бровями)
        a = np.clip(front_w / 0.12, 0, 1)[:, None]
        colors[known] = (a * front_rgb + (1 - a) * colors)[known]
        # наушники/серьги: почти чёрное у ушей -> достраиваем кожей от соседей
        import cv2
        Lc = cv2.cvtColor(np.clip(colors, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_RGB2LAB)[:, 0, 0]
        rgba_f, _, d_f = views["front"]
        uv_f, _, f_f, s_f = fitter("front", verts)
        mt_f = uv_f[:, 1].min()
        nose_y = -((d_f["nose"][1] - d_f["top"]) / s_f + mt_f)
        chin_y = -((d_f["chin"][1] - d_f["top"]) / s_f + mt_f)
        half = 0.5 * (verts[:, 0].max() - verts[:, 0].min())
        xc = 0.5 * (verts[:, 0].max() + verts[:, 0].min())
        ear = (np.abs(verts[:, 0] - xc) > 0.55 * half) & (verts[:, 1] > chin_y) &               (verts[:, 1] < nose_y + 0.6 * (nose_y - chin_y))
        bud = ear & known & (Lc < 45)
        if bud.any():
            known = known & ~bud
            log(f"тёмное у ушей (наушники) заменено кожей: {bud.sum()} вершин")
    colors = propagate_colors(mesh, colors, known)
    mesh.visual.vertex_colors = np.c_[np.clip(colors, 0, 255), np.full(len(verts), 255)].astype(np.uint8)
    kn = votes[:, 1:].sum(1) > 0.05
    parts = np.where(kn, votes.argmax(1), 0)
    parts = smooth_labels_vertices(mesh, propagate_labels(mesh, parts, kn), iters=2)
    np.save(out / "head_parts.npy", parts.astype(np.uint8))
    log("части головы: " + ", ".join(f"{k}:{(parts == k).mean() * 100:.0f}%" for k in np.unique(parts)))

    # ---------- ориентиры в координатах меша ----------
    rgba, mask, d = views["front"]
    uv, _, f, s = fitter("front", verts)
    mt, mc = uv[:, 1].min(), 0.5 * (uv[:, 0].min() + uv[:, 0].max())
    to_y = lambda vpx: -((vpx - d["top"]) / s + mt)
    to_x = lambda upx: (upx - d["center_u"]) / s + mc
    info = dict(face=face, rotation=R.tolist(),
                top_y=float(verts[:, 1].max()), bottom_y=float(verts[:, 1].min()),
                chin_y=float(to_y(d["chin"][1])), nose_y=float(to_y(d["nose"][1])),
                nose_x=float(to_x(d["nose"][0])))
    if not (info["bottom_y"] < info["chin_y"] < info["nose_y"] < info["top_y"]):
        warn(jd, "Ориентиры головы выглядят странно (подбородок/нос вне меша) — проверь фото анфас")
    save_json(out / "head.json", info)
    mesh.export(out / "head.ply")
    log("head OK")


if __name__ == "__main__":
    main()
