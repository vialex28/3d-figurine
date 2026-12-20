"""Этап 5. Сборка: пересадка головы на тело, масштаб в мм, плоский низ, подставка.

Булевы операции — manifold3d (цвет вершин едет как свойства и интерполируется на швах).
Без фото в рост — бюст.
Выход: figure/figure.ply (Y-вверх, мм, цвет вершин), figure/figure.json
"""
import numpy as np
import trimesh

from .common import job_dir, params, load_json, save_json, log, warn
from .parts import NONE, SKIN, BASE, TOP, BOTTOM, SHOES, OTHER


def _props(mesh: trimesh.Trimesh, color=None, part=None):
    n = len(mesh.vertices)
    rgb = (mesh.visual.vertex_colors[:, :3].astype(np.float32) / 255.0 if color is None
           else np.tile(np.asarray(color, np.float32) / 255.0, (n, 1)))
    parts = mesh.metadata.get("parts") if part is None else None
    parts = (np.asarray(parts, np.float32) if parts is not None
             else np.full(n, NONE if part is None else part, np.float32))
    return np.c_[mesh.vertices.astype(np.float32), rgb, parts].astype(np.float32)


def to_manifold(mesh: trimesh.Trimesh, color=None, part=None):
    """Меш -> Manifold со свойствами вершин: xyz, rgb, часть тела (для раскраски)."""
    import manifold3d as m3
    mm = m3.Manifold(m3.Mesh(vert_properties=_props(mesh, color, part),
                             tri_verts=mesh.faces.astype(np.uint32)))
    if str(mm.status()).endswith("NoError"):
        return mm
    log(f"меш не манифолдный ({mm.status()}), чиню")
    mesh = repair(mesh)
    mm = m3.Manifold(m3.Mesh(vert_properties=_props(mesh, color, part),
                             tri_verts=mesh.faces.astype(np.uint32)))
    if not str(mm.status()).endswith("NoError"):
        raise RuntimeError(f"не удалось сделать меш замкнутым: {mm.status()}")
    return mm


def repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    import pymeshlab
    from scipy.spatial import cKDTree
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    for f in ("meshing_remove_duplicate_vertices", "meshing_remove_duplicate_faces",
              "meshing_repair_non_manifold_edges", "meshing_repair_non_manifold_vertices",
              "meshing_remove_unreferenced_vertices"):
        getattr(ms, f)()
    ms.meshing_close_holes(maxholesize=1000)
    m = ms.current_mesh()
    fixed = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
    _, idx = cKDTree(mesh.vertices).query(fixed.vertices)
    fixed.visual.vertex_colors = mesh.visual.vertex_colors[idx]
    if mesh.metadata.get("parts") is not None:
        fixed.metadata["parts"] = np.asarray(mesh.metadata["parts"])[idx]
    return fixed


def from_manifold(mm) -> trimesh.Trimesh:
    msh = mm.to_mesh()
    p = np.asarray(msh.vert_properties)
    f = np.asarray(msh.tri_verts).astype(np.int64)
    # склеиваем вершины-дубли на цветовых швах (manifold хранит их раздельно)
    remap = np.arange(len(p))
    mf, mt = np.asarray(msh.merge_from_vert), np.asarray(msh.merge_to_vert)
    if len(mf):
        remap[mf] = mt
    f = remap[f]
    used, inv = np.unique(f, return_inverse=True)
    p, f = p[used], inv.reshape(-1, 3)
    t = trimesh.Trimesh(p[:, :3], f, process=False)
    rgb = np.clip(p[:, 3:6] * 255, 0, 255).astype(np.uint8)
    t.visual.vertex_colors = np.c_[rgb, np.full(len(p), 255, np.uint8)]
    if p.shape[1] >= 7:
        # на швах булевых операций метка интерполируется (1.7, 3.5…) — берём метку ближайшей «целой»
        raw = p[:, 6]
        whole = np.abs(raw - np.round(raw)) < 1e-3
        parts = np.round(raw).astype(int)
        if (~whole).any() and whole.any():
            from scipy.spatial import cKDTree
            _, idx = cKDTree(p[whole, :3]).query(p[~whole, :3])
            parts[~whole] = parts[whole][idx]
        t.metadata["parts"] = np.clip(parts, 0, BASE)
    return t


def smooth_band(t, y_c, half_h, ctr, ax, radius=None, rounds=6, zmax=None):
    """Сглаживание стыка по расстоянию (не по соседям сетки — она очень плотная):
    каждая вершина полосы тянется к гауссову среднему точек поверхности в радиусе radius.
    λ/μ (Taubin) — чтобы шея не «худела». Вес спадает к краям полосы."""
    from scipy.spatial import cKDTree
    v = t.vertices.copy()
    if radius is None:
        radius = 0.35 * half_h
    dy = np.abs(v[:, 1] - y_c) / half_h
    rr = np.hypot((v[:, 0] - ctr[0]) / ax[0], (v[:, 2] - ctr[1]) / ax[1])
    w = np.clip(1 - dy, 0, 1) * np.clip((1.3 - rr) / 0.3, 0, 1)
    if zmax is not None:                                     # только сзади (затылок)
        w = w * np.clip((zmax - v[:, 2]) / (0.3 * ax[1]), 0, 1)
    sel = np.where(w > 0)[0]
    if len(sel) < 10:
        return
    near = np.where((np.abs(v[:, 1] - y_c) < half_h + 2 * radius) & (rr < 1.6))[0]
    for i in range(rounds):
        # Compress densely sampled patches into weighted centroids. Keep the
        # physical radius of the filter, cap memory per batch, preserve density.
        cell = np.floor(v[near] / (radius/5)).astype(int)
        _, inv, counts = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        centers = np.column_stack([np.bincount(inv, weights=x) for x in v[near].T])/counts[:,None]
        tree = cKDTree(centers)
        avg = np.empty((len(sel),3))
        for start in range(0,len(sel),2048):
            batch = sel[start:start+2048]
            mat = cKDTree(v[batch]).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
            mat.data = np.exp(-2*(mat.data/radius)**2) * counts[mat.col]
            mat = mat.tocsr()
            total = np.asarray(mat.sum(axis=1))
            avg[start:start+len(batch)] = np.where(total>0, (mat @ centers)/np.maximum(total,1.e-12), v[batch])
        k = 0.6 if i % 2 == 0 else -0.62
        v[sel] += k * w[sel, None] * (avg - v[sel])
    t.vertices = v
    log(f"стык шеи сглажен: {len(sel)} вершин, радиус {radius:.4f}")


def flatten_flaps(head, Hh, rounds=6):
    """Hunyuan оставляет на волосах тонкие «козырьки» — лоскуты, торчащие из причёски.
    Волосы (и кожу у линии роста волос) сравниваем с усреднённой по большому радиусу поверхностью:
    что торчит сильно дальше обычной кривизны — прижимаем. Уши, нос, лицо не трогаем."""
    from scipy.spatial import cKDTree
    from .parts import HAIR
    parts = head.metadata.get("parts")
    v = head.vertices.copy()
    top = v[:, 1].max()
    sel = v[:, 1] > top - 0.45 * Hh                          # верх головы: волосы и лоб
    if parts is not None:
        sel &= (np.asarray(parts) == HAIR) | (v[:, 1] > top - 0.28 * Hh)   # «козырёк» бывает размечен лбом
    idx = np.where(sel)[0]
    if len(idx) < 100:
        return
    rng = np.random.default_rng(0)
    r = 0.10 * Hh
    t0 = 0.018 * Hh                                          # обычная выпуклость черепа на радиусе r
    moved = 0
    for _ in range(rounds):
        # опорные точки — вся голова (у края волос иначе среднее съезжает в сторону)
        sub = v[rng.choice(len(v), min(len(v), 40000), replace=False)]
        tree = cKDTree(sub)
        nb = tree.query_ball_point(v[idx], r)
        avg = np.array([sub[l].mean(0) if len(l) else v[i] for l, i in zip(nb, idx)])
        d = np.linalg.norm(v[idx] - avg, axis=1)
        w = np.clip((d - t0) / t0, 0, 1)[:, None]
        v[idx] += 0.7 * w * (avg + (v[idx] - avg) * (t0 / np.maximum(d, 1e-9))[:, None] - v[idx])
        moved = max(moved, int((w[:, 0] > 0).sum()))
    head.vertices = v
    log(f"лоскуты волос прижаты: до {moved} вершин")


def densify(t, k=2.0):
    """Булев срез цилиндром оставляет длинные треугольники (стенка до 10x длиннее обычного ребра):
    сглаживанию там нечего двигать — край остаётся ребристым. Дробим их до обычного размера,
    цвет и часть новых вершин — от ближайшей старой."""
    from scipy.spatial import cKDTree
    max_e = k * np.median(t.edges_unique_length)
    if t.edges_unique_length.max() <= max_e:
        return t
    v, f = trimesh.remesh.subdivide_to_size(t.vertices, t.faces, max_edge=max_e, max_iter=8)
    _, idx = cKDTree(t.vertices).query(v)
    out = trimesh.Trimesh(v, f, process=False)
    out.visual.vertex_colors = t.visual.vertex_colors[idx]
    if t.metadata.get("parts") is not None:
        out.metadata["parts"] = np.asarray(t.metadata["parts"])[idx]
    log(f"длинные рёбра раздроблены: {len(t.faces)} -> {len(f)} граней")
    return out


def box(lo, hi):
    b = trimesh.creation.box(extents=np.asarray(hi) - np.asarray(lo))
    b.apply_translation((np.asarray(hi) + np.asarray(lo)) / 2)
    return b


def main():
    jd = job_dir()
    p = params(jd)
    out = jd / "figure"
    out.mkdir(exist_ok=True)
    if p.get("mode") == "whole" and (jd / "body" / "body.ply").exists():
        assemble_whole(jd, p, out)
        return
    key = "detail" if p.get("detail",True) and (jd / "head/detail.ply").exists() else "head"
    head = trimesh.load(jd / "head" / (key+".ply"), process=False, force="mesh")
    hi = load_json(jd / "head" / "head.json")
    if p.get("smooth", True):
        trimesh.smoothing.filter_taubin(head, lamb=0.5, nu=-0.53, iterations=12)
    if (jd / "head" / (key+"_parts.npy")).exists():
        hp = np.load(jd / "head" / (key+"_parts.npy"))
        # у головы после обрезки остаются только голова и шея — одежды там нет
        hp = np.where(np.isin(hp, [TOP, BOTTOM, SHOES, OTHER]), SKIN, hp)
        head.metadata["parts"] = hp
    # flatten_flaps(head, hi["top_y"] - hi["chin_y"])   # отключено: давит лоб вмятиной, козырёк не убирает

    if (jd / "body" / "body.ply").exists():
        bf = jd / "body" / ("body_tex.ply" if (jd / "body" / "body_tex.ply").exists() and p.get("texture", True)
                            else "body.ply")
        body = trimesh.load(bf, process=False, force="mesh")
        bi = load_json(jd / "body" / "body.json")
        if p.get("shoulder_factor",1.) != 1.:
            v=body.vertices.copy()
            u=(bi["head_top"]-v[:,1])/bi["height"]
            weight=np.clip((u-.12)/.09,0,1)*np.clip((.52-u)/.22,0,1)
            v[:,0]+= (v[:,0]-bi["nose_x"])*(p["shoulder_factor"]-1)*weight*weight*(3-2*weight)
            body.vertices=v
        if p.get("smooth", True):
            trimesh.smoothing.filter_taubin(body, lamb=0.5, nu=-0.53, iterations=6)
        if (jd / "body" / "body_parts.npy").exists():
            body.metadata["parts"] = np.load(jd / "body" / "body_parts.npy")
        # масштаб — по «макушка → нос»: нос надёжно находится на обоих фото, подбородок на фото
        # в рост только оценивается
        k_nose = (bi["head_top"] - bi["nose_y"]) / (hi["top_y"] - hi["nose_y"])
        k_chin = (bi["head_top"] - bi["chin_y"]) / (hi["top_y"] - hi["chin_y"])
        k = 0.5 * (k_nose + k_chin)
        anchor = bi["head_top"] - k*(hi["top_y"]-hi["chin_y"])
        if p.get("reference_head_ratio"):
            # Reuse a calibrated crown-to-chin fraction across photo sessions.
            k = bi["height"] * float(p["reference_head_ratio"]) / (hi["top_y"]-hi["chin_y"])
        k *= float(p.get("head_scale", 1.0))
        crown = anchor + k*(hi["top_y"]-hi["chin_y"])
        hv = head.vertices
        band = hv[:, 1] > hi["chin_y"]
        zc_h = 0.5 * (hv[band, 2].min() + hv[band, 2].max())
        T = np.eye(4)
        T[:3, :3] *= k
        T[:3, 3] = np.array([bi["nose_x"], crown, bi["head_zc"]]) - k * np.array(
            [hi["nose_x"], hi["top_y"], zc_h])
        head.apply_transform(T)
        Hb = k * (hi["top_y"] - hi["chin_y"])                 # высота головы на теле
        chin = anchor                            # подбородок пересаженной головы
        log(f"голова: масштаб {k:.3f}, высота головы {Hb:.3f} (оценка по фото в рост была "
            f"{bi['head_top'] - bi['chin_y']:.3f})")

        # ---------- стык по шее ----------
        # 1) у тела срезаем голову и верх шеи: узкий эллиптический цилиндр по сечению шеи тела
        #    (плечи не задеваем) + широкий выше подбородка;
        # 2) у головы оставляем только голову и шею: всё, что ниже подбородка вне сечения шеи
        #    (манишка бюста, «козырёк» на затылке), срезаем;
        # 3) между толстой шеей тела и шеей головы — выпуклая «муфта» (плавное сужение без ступеньки)
        if p.get("neck", "loft") == "loft":
            from .neck import join
            try:
                stitched = join(body, head, bi, chin, Hb)
            except ValueError as exc:
                warn(jd, f"Neck fallback: {exc}")
            else:
                log("Neck loft OK")
                finish(to_manifold(stitched), p, out, jd)
                return
        Hbody = bi["head_top"] - bi["chin_y"]
        bc = bi["chin_y"]
        cx, cz = bi["nose_x"], bi["head_zc"]
        bv, hv2 = body.vertices, head.vertices

        def neck_slice(v, y0, y1, ccx, ccz, r):
            sel = v[(v[:, 1] > y0) & (v[:, 1] < y1)]
            sel = sel[np.hypot(sel[:, 0] - ccx, (sel[:, 2] - ccz) / 1.3) < r]
            if len(sel) < 20:
                return None
            lo, hi_ = np.percentile(sel[:, [0, 2]], 2, 0), np.percentile(sel[:, [0, 2]], 98, 0)
            return sel, (lo + hi_) / 2, (hi_ - lo) / 2

        def ell_cyl(c, ax, y0, y1):
            cy = trimesh.creation.cylinder(radius=1.0, height=y1 - y0, sections=64)
            cy.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            cy.apply_scale([ax[0], 1.0, ax[1]])
            cy.apply_translation([c[0], 0.5 * (y0 + y1), c[1]])
            return to_manifold(cy, color=cap_color, part=SKIN)

        # Шея тела от генератора короткая и толстая (до ~1.5x шеи головы). Не режем её «пеньком»
        # и не ставим муфту, а плавно сужаем: от плеч (вес 0) к линии стыка (вес 1) сечение шеи тела
        # приводится к сечению шеи головы. Плечи не трогаем (радиальное затухание).
        hs0 = chin - 0.11 * Hb                                   # чистая шея головы, ниже бороды
        hn = neck_slice(hv2, hs0 - 0.03 * Hb, hs0 + 0.03 * Hb, cx, cz, 0.40 * Hb)
        cut_y = hs0                                              # стык там же, где мерили шею головы
        y_lo = bc - 0.40 * Hbody                                 # отсюда начинается сужение
        bn = neck_slice(bv, cut_y - 0.03 * Hbody, cut_y + 0.03 * Hbody, cx, cz, 0.45 * Hbody)
        near = (bv[:, 1] < cut_y) & (bv[:, 1] > cut_y - 0.1 * Hb)
        cap_color = body.visual.vertex_colors[near, :3].mean(0) if near.any() else (200, 170, 150)
        if bn is None or hn is None:
            warn(jd, "Не нашёл сечение шеи — стык грубый")
            bn = (None, np.array([cx, cz]), np.array([0.3, 0.39]) * Hbody)
            hn = (None, np.array([cx, cz]), np.array([0.25, 0.3]) * Hb)
        _, bctr, bax = bn
        _, hctr, hax = hn
        # Ниже подбородка у головы Hunyuan — бюст, уходящий далеко назад. Оставляем только шею:
        # круглый цилиндр, прижатый к передней поверхности шеи (ширина и перед — с самой головы),
        # плюс всё, что перед его центром (подбородок, кадык). Сзади и по бокам — срез по цилиндру,
        # без прямоугольных остатков.
        nk = hv2[(hv2[:, 1] > cut_y - 0.03 * Hb) & (hv2[:, 1] < cut_y + 0.03 * Hb)]
        x_lo, x_hi = np.percentile(nk[:, 0], [2, 98])
        ncx, nax = 0.5 * (x_lo + x_hi), 0.5 * (x_hi - x_lo)
        midx = np.abs(nk[:, 0] - ncx) < 0.35 * nax
        z_front = np.percentile(nk[midx, 2], 98)
        if p["quality"] == "portrait":
            # Avoid treating the flared base of a generated bust as a neck.
            nax = min(nax, .235*Hb)
            z_front = min(z_front, cz+.185*Hb)
        nctr = np.array([ncx, z_front - 1.2 * nax])
        neck_ax = np.array([nax, 1.2 * nax]) * 1.04      # шея глубже, чем шире: сзади доходит до затылка
        log(f"шея головы: полуширина {nax:.3f}, перед z={z_front:.3f}")
        hctr, hax = nctr, neck_ax / 1.04          # сужение тела — к этой же шее
        log(f"шея: тело {bax.round(3)}, голова {hax.round(3)}")
        # Шов — по вороту футболки: там на настоящей фигурке и так линия (шея уходит в майку).
        # Шея тела выше ворота срезается целиком, шея головы доходит до ворота и входит в майку.
        collar_y = None
        bp = body.metadata.get("parts")
        if bp is not None:
            bp = np.asarray(bp)
            rho0 = np.hypot((bv[:, 0] - bctr[0]) / bax[0], (bv[:, 2] - bctr[1]) / bax[1])
            cm = (bp == TOP) & (rho0 < 2.0) & (bv[:, 1] < bc) & (bv[:, 1] > bc - 0.8 * Hbody)
            if cm.sum() > 50:
                collar_y = float(np.percentile(bv[cm, 1], 97))
        head_bot = float(hv2[:, 1].min())
        if collar_y is not None and head_bot < collar_y - 0.09 * Hb:
            log(f"шов по вороту: ворот на {(chin - collar_y) / Hb:.2f} головы ниже подбородка")
        else:
            log(f"ворот не годится (ворот {collar_y}, низ головы {head_bot:.3f}) — шов на шее")
            collar_y = None
        sc = np.clip(hax / bax, 0.5, 1.0)                        # во сколько сжать по x и z
        ty = np.clip((bv[:, 1] - y_lo) / (cut_y - y_lo), 0, 1)
        wy = ty * ty * (3 - 2 * ty)
        rho = np.hypot((bv[:, 0] - bctr[0]) / bax[0], (bv[:, 2] - bctr[1]) / bax[1])
        wr = np.clip((1.8 - rho) / 0.6, 0, 1)                    # внутри шеи 1, к плечам -> 0
        w = (wy * wr)[:, None]
        rel = bv[:, [0, 2]] - bctr
        new_xz = bctr + rel * (1 - w * (1 - sc)) + w * (hctr - bctr)
        if collar_y is None:
            bv2 = bv.copy()
            bv2[:, 0], bv2[:, 2] = new_xz[:, 0], new_xz[:, 1]
            body.vertices = bv2
            log(f"шея тела сужена до {sc.round(2)}")

        top = bi["head_top"] + 1.0 * Hb
        if collar_y is not None:
            cut_y = collar_y
            cutter = ell_cyl(bctr, bax * 1.35, cut_y, bc + 0.12 * Hbody) +                 ell_cyl([cx, cz], np.array([0.6, 0.78]) * Hbody, bc + 0.0 * Hbody, top)
        else:
          cutter = ell_cyl(hctr, hax * 1.6, cut_y, bc + 0.12 * Hbody) +             ell_cyl([cx, cz], np.array([0.6, 0.78]) * Hbody, bc + 0.0 * Hbody, top)
        mb = to_manifold(body) - cutter

        head_m = to_manifold(head).trim_by_plane([0, 1, 0], cut_y - 0.08 * Hb)
        ny0, ny1 = cut_y - 1.0 * Hb, chin + 0.04 * Hb
        # спереди от оси шеи оставляем всё (подбородок, кадык) — но только у подбородка,
        # ниже — грудь бюста головы, она уйдёт под майку
        neck_keep = ell_cyl(nctr, neck_ax, ny0, ny1 + 0.01 * Hb) + to_manifold(box(
            [nctr[0] - neck_ax[0], hs0 - 0.05 * Hb, nctr[1]], [nctr[0] + neck_ax[0], ny1 + 0.01 * Hb, nctr[1] + 2 * Hb]))
        if p["quality"] == "portrait":
            neck_keep = ell_cyl(nctr, neck_ax, ny0, ny1 + .01*Hb) + to_manifold(box(
                [nctr[0]-neck_ax[0],chin-.01*Hb,nctr[1]],
                [nctr[0]+neck_ax[0],ny1+.01*Hb,nctr[1]+2*Hb]))
        under = to_manifold(box([cx - 2 * Hb, ny0, cz - 2 * Hb], [cx + 2 * Hb, ny1, cz + 2 * Hb]))
        head_m = head_m - (under - neck_keep)
        mm = mb + head_m
        # сглаживаем полосу вокруг стыка: острая кромка и валик расплываются в обычную шею
        t_ = from_manifold(mm)
        empty_body = mb.is_empty()
        del mm, mb, head_m, head, body, hv, hv2, bv
        import gc
        gc.collect()
        if p["quality"] != "portrait":
            t_ = densify(t_)
        # 1) стык головы с телом: полоса чуть ниже линии среза (там кольцо-ступенька)
        if collar_y is not None:     # ворот: только скруглить кромку
            smooth_band(t_, cut_y, 0.08 * Hb, bctr, bax * 1.8, radius=0.015, rounds=4)
        else:
            smooth_band(t_, cut_y - 0.04 * Hb, 0.26 * Hb, hctr, hax * 2.2, radius=0.03, rounds=10)
        # 2) сзади: край среза бюста под затылком (вертикальная грань в профиле)
        smooth_band(t_, ny1, 0.18 * Hb, hctr, hax * 2.6, radius=0.03, rounds=8, zmax=hctr[1])
        mm = to_manifold(t_)
        del t_
        log("neck union complete")
        if empty_body or (p["quality"] != "portrait" and len(mm.decompose()) > 1):
            warn(jd, "Голова и тело после сборки не срослись в одно целое — проверь превью")
    else:
        mm = to_manifold(head)

    finish(mm, p, out, jd)


def finish(mm, p, out, jd):
    # ---------- масштаб в мм ----------
    bb = np.asarray(mm.bounding_box())          # (xmin, ymin, zmin, xmax, ymax, zmax)
    s = float(p["height_mm"]) / (bb[4] - bb[1])
    mm = mm.scale([s, s, s])
    bb = np.asarray(mm.bounding_box())
    mm = mm.translate([-(bb[0] + bb[3]) / 2, -bb[1], -(bb[2] + bb[5]) / 2])

    # плоский низ: срезаем 0.6 мм подошвы/среза шеи
    mm = mm.trim_by_plane([0, 1, 0], 0.6)
    mm = mm.translate([0, -0.6, 0])

    # отбрасываем мелкие оторванные кусочки
    parts = mm.decompose()
    if len(parts) > 1:
        parts = sorted(parts, key=lambda q: -q.volume())
        keep = [q for q in parts if q.volume() > 0.02 * parts[0].volume()]
        log(f"частей: {len(parts)}, оставлено {len(keep)}")
        mm = keep[0]
        for q in keep[1:]:
            mm = mm + q

    del parts
    if p["base"]:
        t = from_manifold(mm)
        foot = t.vertices[t.vertices[:, 1] < 3.0]
        c = foot[:, [0, 2]].mean(0) if len(foot) else np.zeros(2)
        r = (np.linalg.norm(foot[:, [0, 2]] - c, axis=1).max() if len(foot) else 10) * 1.15 + 3
        cyl = trimesh.creation.cylinder(radius=r, height=3.0, sections=128)
        cyl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        cyl.apply_translation([c[0], -3.0 / 2 + 0.8, c[1]])
        del t
        mm = mm + to_manifold(cyl, color=(45, 45, 45), part=BASE)
        bb = np.asarray(mm.bounding_box())
        mm = mm.translate([0, -bb[1], 0])

    fig = from_manifold(mm)
    if p.get("body_relief") == "dec20" and (jd/"body/body.ply").exists():
        from .jersey import kit
        fig=kit(fig,p["height_mm"])
        log("Рельеф формы и обуви нанесён")
    if p["colors"] > 1 and p.get("stylize", True) and fig.metadata.get("parts") is not None:
        from .stylize import stylize
        prep = load_json(jd / "prep.json")
        if "body" in prep:
            col, fparts = stylize(fig, np.asarray(fig.metadata["parts"]).astype(int), jd, prep, float(p["height_mm"]))
            fig.metadata["parts"] = fparts                   # уточнённая разметка (борода, щиколотки)
            fig.visual.vertex_colors = np.c_[np.clip(col, 0, 255), np.full(len(col), 255)].astype(np.uint8)
            log("цвета приведены к материалам (без теней)")
    if p.get("neck","loft") == "loft" and (jd / "body/body.ply").exists():
        from .neck import untangle
        untangle(fig)
    # PLY stores float32. Adjacent vertices can coincide after millimetre scaling.
    pts = np.asarray(fig.vertices,dtype=np.float32)
    if (fig.area_faces == 0).any() or not np.array_equal(pts,fig.vertices):
        _, keep, inv = np.unique(pts, axis=0, return_index=True, return_inverse=True)
        faces = inv.ravel()[fig.faces]
        valid = (np.diff(np.sort(faces,axis=1),axis=1)>0).all(1)
        fixed = trimesh.Trimesh(pts[keep],faces[valid],process=False)
        fixed.visual.vertex_colors = fig.visual.vertex_colors[keep]
        if "parts" in fig.metadata:
            fixed.metadata["parts"] = np.asarray(fig.metadata["parts"])[keep]
        if not fixed.is_volume or (fixed.area_faces==0).any():
            raise ValueError("Invalid mesh after float32 conversion")
        fig = fixed
    bb = fig.bounds
    info = dict(size_mm=(bb[1] - bb[0]).round(1).tolist(), faces=len(fig.faces),
                watertight=bool(fig.is_watertight), volume_cm3=round(fig.volume / 1000, 1))
    log(f"фигура: {info}")
    save_json(out / "figure.json", info)
    fig.export(out / "figure.ply")
    if fig.metadata.get("parts") is not None:
        np.save(out / "figure_parts.npy", np.asarray(fig.metadata["parts"], np.uint8))
    log("assemble OK")



def assemble_whole(jd, p, out):
    """Цельная фигурка: тело генератора как есть (своя голова), только сглаживание шума."""
    bf = jd / "body" / ("body_tex.ply" if (jd / "body" / "body_tex.ply").exists() and p.get("texture", True)
                        else "body.ply")
    body = trimesh.load(bf, process=False, force="mesh")
    if (jd / "body" / "body_parts.npy").exists():
        body.metadata["parts"] = np.load(jd / "body" / "body_parts.npy")   # для раскраски по частям
    if p.get("smooth", True):
        trimesh.smoothing.filter_taubin(body, lamb=0.5, nu=-0.53, iterations=4)
    bi = load_json(jd / "body" / "body.json")
    hs = float(p.get("head_scale", 1.0))
    if bi and hs != 1.0:
        # стилизация «коллекционной фигурки»: голова чуть крупнее, плавно от середины шеи к подбородку
        v = body.vertices.copy()
        Hh = bi["head_top"] - bi["chin_y"]
        y0, y1 = bi["chin_y"] - 0.25 * Hh, bi["chin_y"] + 0.05 * Hh
        t_ = np.clip((v[:, 1] - y0) / (y1 - y0), 0, 1)
        w = t_ * t_ * (3 - 2 * t_)
        r = np.hypot(v[:, 0] - bi["nose_x"], v[:, 2] - bi["head_zc"])
        w *= np.clip((0.9 * Hh - r) / (0.2 * Hh), 0, 1)          # руки/плечи вдали от оси не трогаем
        c = np.array([bi["nose_x"], y0, bi["head_zc"]])
        f = 1 + (hs - 1) * w
        body.vertices = c + (v - c) * f[:, None]
        log(f"голова ×{hs}")
    log("цельная фигурка по фото в рост")
    finish(to_manifold(body), p, out, jd)


if __name__ == "__main__":
    main()
