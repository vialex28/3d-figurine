"""Этап 6. Палитра под многоцветный FDM и экспорт.

- цвета граней -> k-means в Lab на N цветов -> сглаживание меток по соседям (меньше «крапа»)
- 3MF (Z-вверх, мм): basematerials (цвет видят любые просмотрщики) +
  paint_color (Bambu Studio / Orca) + slic3rpe:mmu_segmentation (PrusaSlicer)
- preview.glb для веб-просмотра, palette.json
Выход: out/figure.3mf, out/preview.glb, out/palette.json
"""
import zipfile

import cv2
import numpy as np
import trimesh

from .common import job_dir, params, save_json, log


def quantize(face_rgb, areas, k, seed=0):
    lab = cv2.cvtColor(face_rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    lab = lab.astype(np.float32)
    lab[:, 1:] = (lab[:, 1:] - 128) * 2.0      # оттенок важнее яркости: красная клетка ≠ тёмная ткань
    rng = np.random.default_rng(seed)
    n = min(len(lab), 60000)
    idx = rng.choice(len(lab), n, p=areas / areas.sum())
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, _, centers = cv2.kmeans(lab[idx], k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    d = ((lab[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1)
    centers = centers.copy()
    centers[:, 1:] = centers[:, 1:] / 2.0 + 128
    rgb = cv2.cvtColor(centers.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8),
                       cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return labels, rgb


def smooth_labels(mesh, labels, k, iters=3):
    """Мажоритарный фильтр по смежным граням: убирает одиночные пятна."""
    adj = mesh.face_adjacency
    for _ in range(iters):
        votes = np.zeros((len(labels), k))
        np.add.at(votes, (adj[:, 0], labels[adj[:, 1]]), 1)
        np.add.at(votes, (adj[:, 1], labels[adj[:, 0]]), 1)
        votes[np.arange(len(labels)), labels] += 1.5
        labels = votes.argmax(1)
    return labels


def paint_code(state: int) -> str:
    """Кодировка TriangleSelector (PrusaSlicer/Bambu) для целого треугольника цвета state (1..16)."""
    if state <= 2:
        return "%X" % (state << 2)
    return "%XC" % (state - 3)


def write_3mf(path, verts, faces, labels, palette):
    hexes = ["#%02X%02X%02X" % tuple(c) for c in palette]
    codes = [paint_code(i + 1) for i in range(len(palette))]
    parts = ['<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">\n'
             '<metadata name="Application">figurine3d</metadata>\n<resources>\n<basematerials id="1">\n']
    parts += [f'<base name="filament{i + 1}" displaycolor="{h}"/>\n' for i, h in enumerate(hexes)]
    parts.append('</basematerials>\n<object id="2" type="model" pid="1" pindex="0">\n<mesh>\n<vertices>\n')
    parts += [f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in verts]
    parts.append('</vertices>\n<triangles>\n')
    parts += [f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="{l}" paint_color="{codes[l]}" '
              f'slic3rpe:mmu_segmentation="{codes[l]}"/>\n'
              for (a, b, c), l in zip(faces, labels)]
    parts.append('</triangles>\n</mesh>\n</object>\n</resources>\n'
                 '<build>\n<item objectid="2"/>\n</build>\n</model>\n')
    ctypes = ('<?xml version="1.0" encoding="UTF-8"?>\n'
              '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
              '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", "".join(parts))


def drop_islands(mesh, labels, k, min_share=0.004, rounds=3):
    """Островки части меньше min_share площади (кожа на спине/коленях, пятна на штанах)
    перекрашиваем в часть, с которой у островка самая длинная граница."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    adj = mesh.face_adjacency
    n = len(labels)
    total = mesh.area_faces.sum()
    for _ in range(rounds):
        same = labels[adj[:, 0]] == labels[adj[:, 1]]
        e = adj[same]
        g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        nc, comp = connected_components(g, directed=False)
        carea = np.bincount(comp, weights=mesh.area_faces, minlength=nc)
        small = carea < min_share * total
        if not small[comp].any():
            break
        # голоса соседей по границе для каждого маленького компонента
        b = adj[~same]
        votes = np.zeros((nc, k))
        for x, y in ((b[:, 0], b[:, 1]), (b[:, 1], b[:, 0])):
            m = small[comp[x]]
            np.add.at(votes, (comp[x[m]], labels[y[m]]), 1)
        target = votes.argmax(1)
        ch = small[comp] & (votes[comp].sum(1) > 0)
        labels = labels.copy()
        labels[ch] = target[comp[ch]]
    return labels


def flat_palette(mesh, face_rgb, vparts, k, seed=0, min_share=0.001, merge_de=12.0):
    """После stylize всё, кроме штанов, — плоские цвета. Их резервируем как филаменты (иначе k-means
    по площади отдаёт цвета клетке, а борода/губы пропадают), клетке — оставшиеся."""
    from .parts import BOTTOM
    to_lab = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(-1, 1, 3).clip(0, 255).astype(np.uint8),
                                    cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    fp = vparts[mesh.faces]
    bottom = (fp == BOTTOM).sum(1) >= 2
    a = mesh.area_faces
    q = np.round(face_rgb[~bottom] / 4) * 4
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    w = np.bincount(inv.ravel(), weights=a[~bottom])
    order = np.argsort(-w)
    lab_u = to_lab(uq)
    cents, cw = [], []
    for i in order:
        if w[i] < min_share * a.sum():
            break
        if cents:
            d = np.linalg.norm(np.array(cents) - lab_u[i], axis=1)
            if d.min() < merge_de:
                cw[int(d.argmin())] += w[i]
                continue
        cents.append(lab_u[i]); cw.append(w[i])
    kb = 3 if bottom.any() else 0              # клетке — 3 цвета (фон, полоса, пересечение)
    while len(cents) > k - kb and len(cents) > 1:
        # слишком много — сливаем самую близкую по цвету пару (редкий, но яркий принт не теряем)
        C = np.array(cents)
        D = np.linalg.norm(C[:, None] - C[None], axis=-1) + np.eye(len(C)) * 1e9
        i, j = np.unravel_index(D.argmin(), D.shape)
        if cw[i] < cw[j]:
            i, j = j, i
        cw[i] += cw[j]
        cents.pop(j); cw.pop(j)
    kb = k - len(cents) if bottom.any() else 0
    fixed = cv2.cvtColor(np.array(cents, np.float32).reshape(-1, 1, 3).astype(np.uint8),
                         cv2.COLOR_LAB2RGB).reshape(-1, 3)
    pal = [fixed]
    if kb > 0:
        _, prgb = quantize(face_rgb[bottom], a[bottom], kb, seed)
        pal.append(prgb)
    palette = np.concatenate(pal).astype(np.uint8)
    pl, col = to_lab(palette), to_lab(face_rgb)
    labels = np.empty(len(face_rgb), int)
    for i in range(0, len(col), 200_000):
        labels[i:i + 200_000] = ((col[i:i + 200_000, None] - pl[None]) ** 2).sum(-1).argmin(1)
    log(f"палитра: {len(fixed)} плоских цветов частей + {kb} на узор")
    return labels, palette


def _lab(c):
    return cv2.cvtColor(np.asarray(c, np.float32).reshape(-1, 1, 3).clip(0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)


def finish_labels(mesh, face_rgb, labels, palette, vparts, k):
    if vparts is not None:
        labels = restrict_by_part(mesh, face_rgb, labels, palette, vparts, k)
    labels = smooth_labels(mesh, labels, k, iters=6)
    return drop_islands(mesh, labels, k, min_share=0.00005)


def restrict_by_part(mesh, face_rgb, labels, palette, vparts, k, min_share=0.015):
    """Каждой части — только «свои» филаменты (≥ min_share её площади). Иначе полутона на краях
    (номер, воротник) уходят в цвет соседней части: коричневый ореол на майке, пятна на коже."""
    to_lab = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(-1, 1, 3).clip(0, 255).astype(np.uint8),
                                    cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    fp = vparts[mesh.faces]
    fpart = np.where(fp[:, 1] == fp[:, 2], fp[:, 1], fp[:, 0])
    pal, col = to_lab(palette), to_lab(face_rgb)
    a = mesh.area_faces
    labels = labels.copy()
    for q in np.unique(fpart):
        m = fpart == q
        share = np.bincount(labels[m], weights=a[m], minlength=k) / max(a[m].sum(), 1e-12)
        ok = share >= min_share
        if not ok.any():
            continue
        bad = m & ~ok[labels]
        if bad.any():
            d = ((col[bad][:, None] - pal[None, ok]) ** 2).sum(-1)
            labels[bad] = np.where(ok)[0][d.argmin(1)]
    return labels


def semantic_palette(mesh, vparts, k):
    """Раскраска по частям тела: каждой части — один цвет (медиана её вершин). Если частей больше,
    чем филаментов, сливаем самые близкие по цвету (малые части сливаются охотнее)."""
    from .parts import NPARTS, BASE, NAMES, SKIN, HAIR, BEARD, OTHER, TOP, BOTTOM, SHOES
    fp = vparts[mesh.faces]
    face = np.where((fp[:, 0] == fp[:, 1]) | (fp[:, 0] == fp[:, 2]), fp[:, 0], fp[:, 1])
    face = smooth_labels(mesh, face, NPARTS, iters=3)
    face = drop_islands(mesh, face, NPARTS, min_share=0.004)
    area = np.bincount(face, weights=mesh.area_faces, minlength=NPARTS)
    vc = mesh.visual.vertex_colors[:, :3].astype(np.float32)
    present = [q for q in range(1, NPARTS) if q != BASE and area[q] > 1e-3 * area.sum()]
    col = {}
    for q in present:
        col[q] = np.median(vc[vparts == q], 0) if (vparts == q).any() else np.array([128, 128, 128.])
    to_lab = lambda c: cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    clusters = [dict(parts=[q], rgb=col[q], area=area[q]) for q in present]
    hx = lambda c: "#%02X%02X%02X" % tuple(np.clip(c, 0, 255).astype(int))
    log("цвета частей: " + ", ".join(f"{NAMES[q]} {hx(col[q])} {area[q] / area.sum() * 100:.0f}%"
                                     for q in present))
    while len(clusters) > max(1, k):
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a, b = clusters[i], clusters[j]
                d = np.linalg.norm(to_lab(a["rgb"]) - to_lab(b["rgb"]))
                cost = d
                pa, pb = set(a["parts"]), set(b["parts"])
                if (BEARD in pa and HAIR in pb) or (HAIR in pa and BEARD in pb):
                    cost *= 0.4                                  # борода — к волосам
                if OTHER in pa or OTHER in pb:
                    cost *= 0.6                                  # аксессуары — куда угодно
                if (TOP in pa and BOTTOM in pb) or (BOTTOM in pa and TOP in pb):
                    cost *= 4.0                                  # верх и низ одежды — главные пятна, не сливать
                if (SKIN in pa and SHOES in pb) or (SHOES in pa and SKIN in pb):
                    cost *= 6.0                                  # обувь цвета кожи выглядит как босые ноги
                if (SKIN in pa) != (SKIN in pb):
                    cost *= 1.5                                  # кожу сливают последней
                if best is None or cost < best[0]:
                    best = (cost, i, j)
        _, i, j = best
        a, b = clusters[i], clusters[j]
        # цвет слитой группы — средний по площади (в Lab), а не цвет большей части:
        # волосы, слитые со штанами, не должны стать красными
        la, lb = to_lab(a["rgb"]), to_lab(b["rgb"])
        lm = (la * a["area"] + lb * b["area"]) / (a["area"] + b["area"])
        rgb = cv2.cvtColor(np.uint8([[np.clip(lm, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0].astype(float)
        clusters[i] = dict(parts=a["parts"] + b["parts"], rgb=rgb, area=a["area"] + b["area"])
        del clusters[j]
    part2cl = np.zeros(NPARTS, int)
    for ci, c in enumerate(clusters):
        for q in c["parts"]:
            part2cl[q] = ci
    darkest = int(np.argmin([c["rgb"].sum() for c in clusters]))
    for q in range(NPARTS):
        if not any(q in c["parts"] for c in clusters):
            part2cl[q] = darkest                               # подставка и мелочь — в самый тёмный
    labels = part2cl[face]
    palette = np.array([np.clip(c["rgb"], 0, 255) for c in clusters], np.uint8)
    names = [", ".join(NAMES[q] for q in c["parts"]) for c in clusters]
    names[darkest] += (", " if names[darkest] else "") + NAMES[BASE]
    return labels, palette, names


def main():
    jd = job_dir()
    p = params(jd)
    out = jd / "out"
    out.mkdir(exist_ok=True)
    mesh = trimesh.load(jd / "figure" / "figure.ply", process=False, force="mesh")
    k = int(np.clip(p["colors"], 1, 16))

    vc = mesh.visual.vertex_colors[:, :3].astype(np.float32)
    face_rgb = vc[mesh.faces].mean(1)
    names = None
    parts_file = jd / "figure" / "figure_parts.npy"
    if k == 1:
        labels, palette = np.zeros(len(mesh.faces), int), np.array([[200, 200, 200]], np.uint8)
    elif parts_file.exists() and p.get("palette", "photo") == "semantic":
        labels, palette, names = semantic_palette(mesh, np.load(parts_file).astype(int), k)
        k = len(palette)
    else:
        if parts_file.exists() and p.get("stylize", True):
            labels, palette = flat_palette(mesh, face_rgb, np.load(parts_file).astype(int), k, int(p["seed"]))
        else:
            labels, palette = quantize(face_rgb, mesh.area_faces, k, int(p["seed"]))
        vparts = np.load(parts_file).astype(int) if parts_file.exists() else None
        labels = finish_labels(mesh, face_rgb, labels, palette, vparts, k)
        # Филамент, который после чистки никому не достался (0%), отдаём цвету, который хуже всего
        # передан палитрой (так ботинки не уходят в бордовый клетки)
        lab_f = _lab(face_rgb)
        for _ in range(3):
            share = np.bincount(labels, weights=mesh.area_faces, minlength=k) / mesh.area_faces.sum()
            unused = np.where(share < 0.0005)[0]
            if not len(unused):
                break
            err = np.linalg.norm(lab_f - _lab(palette)[labels], axis=1)
            bad = err > 20
            if mesh.area_faces[bad].sum() < 0.002 * mesh.area_faces.sum():
                break
            qc = np.round(face_rgb[bad] / 8) * 8
            uq, inv = np.unique(qc, axis=0, return_inverse=True)
            w = np.bincount(inv.ravel(), weights=mesh.area_faces[bad])
            palette = palette.copy()
            palette[unused[0]] = np.clip(uq[w.argmax()], 0, 255)
            log(f"пустой филамент {unused[0] + 1} -> {palette[unused[0]].tolist()} "
                f"({w.max() / mesh.area_faces.sum() * 100:.1f}% площади было передано плохо)")
            pl = _lab(palette)
            labels = np.concatenate([((lab_f[i:i + 200_000, None] - pl[None]) ** 2).sum(-1).argmin(1)
                                     for i in range(0, len(lab_f), 200_000)])
            labels = finish_labels(mesh, face_rgb, labels, palette, vparts, k)

    # порядок филаментов: от самого частого к редкому
    area = np.bincount(labels, weights=mesh.area_faces, minlength=k)
    order = np.argsort(-area)
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    labels, palette, area = remap[labels], palette[order], area[order]
    if names:
        names = [names[i] for i in order]

    # Y-вверх -> Z-вверх (3MF), лицом к -Y (к зрителю в слайсере)
    v = mesh.vertices
    v3 = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    write_3mf(out / "figure.3mf", v3, mesh.faces, labels, palette)

    # превью: грани с цветом палитры
    prev = trimesh.Trimesh(v[mesh.faces].reshape(-1, 3), np.arange(len(mesh.faces) * 3).reshape(-1, 3),
                           process=False)
    fc = np.repeat(palette[labels], 3, axis=0)
    prev.visual.vertex_colors = np.c_[fc, np.full(len(fc), 255, np.uint8)]
    prev.export(out / "preview.glb")
    orig = mesh.copy()
    orig.export(out / "preview_full_color.glb")

    pal = [dict(filament=i + 1, hex="#%02X%02X%02X" % tuple(c), share=round(float(a / area.sum()) * 100, 1),
                parts=names[i] if names else "")
           for i, (c, a) in enumerate(zip(palette, area))]
    save_json(out / "palette.json", pal)
    log("палитра: " + "; ".join(f"{q['filament']}:{q['hex']} {q['share']}% {q['parts']}" for q in pal))
    log("export OK")


if __name__ == "__main__":
    main()
