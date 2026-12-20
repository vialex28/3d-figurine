"""Раскраска «по материалам»: без теней и пятен, как у покрашенной фигурки.

- кожа: один тон; на голове поверх тона — только мелкие детали фото (глаза, брови, губы)
- волосы/борода: свой тон + мелкая фактура
- верх одежды: один базовый цвет + принт (номер, полосы, окантовка) — то, что резко отличается от базы
- низ одежды: узор, вырезанный с фото (клетка), без теней, на всю поверхность (трипланарно)
- обувь, аксессуары: один цвет
"""
import cv2
import numpy as np
import scipy.sparse as sp
from PIL import Image

from .common import log
from .parts import SKIN, HAIR, BEARD, TOP, BOTTOM, SHOES, OTHER, BASE


def to_lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_RGB2LAB)[:, 0].astype(float)


def from_lab(lab):
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_LAB2RGB)[:, 0].astype(float)


def part_lowpass(mesh, colors, parts, iters):
    """Сглаживание цвета по сетке внутри каждой части (низкие частоты = свет/тень/пятна)."""
    n = len(mesh.vertices)
    e = mesh.edges_unique
    same = parts[e[:, 0]] == parts[e[:, 1]]
    e = e[same]
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    A = A + sp.identity(n)
    deg = np.asarray(A.sum(1)).ravel()
    D = sp.diags(1.0 / deg)
    P = D @ A
    c = colors.copy()
    for _ in range(iters):
        c = P @ c
    return c


def pants_swatch(jd, prep):
    """Образец узора штанов с фото: самый широкий сплошной прямоугольник ткани на бедре, без теней."""
    rgba = np.array(Image.open(jd / "prep" / prep["body"]["file"]).convert("RGBA"))
    pf = jd / "prep" / "parts_body.png"
    if not pf.exists():
        return None, None
    lab = np.array(Image.open(pf))
    m = lab == BOTTOM
    rows = np.where(m.any(1))[0]
    if len(rows) < 40:
        return None, None
    r0, r1 = rows[0], rows[-1]
    a, b = int(r0 + 0.12 * (r1 - r0)), int(r0 + 0.45 * (r1 - r0))
    band = m[a:b].all(0)
    best, cur, start, best_rng = 0, 0, 0, None
    for i, v in enumerate(np.r_[band, False]):
        if v:
            if cur == 0:
                start = i
            cur += 1
        else:
            if cur > best:
                best, best_rng = cur, (start, start + cur)
            cur = 0
    if best_rng is None or best < 20:
        return None, None
    sw = rgba[a:b, best_rng[0]:best_rng[1], :3].astype(np.float32)
    # убираем тени: делим яркость на её размытие
    labc = cv2.cvtColor(sw.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L = labc[..., 0]
    sig = max(sw.shape[:2]) / 3
    low = cv2.GaussianBlur(L, (0, 0), sig)
    labc[..., 0] = np.clip(L / np.maximum(low, 1) * np.median(L), 0, 255)
    sw = cv2.cvtColor(labc.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(float)
    px_h = (np.where(rgba[..., 3].any(1))[0][[0, -1]] @ [-1, 1])      # рост человека на фото, px
    log(f"образец узора штанов: {sw.shape[1]}x{sw.shape[0]}px")
    return sw, float(px_h)


def sample_mirror(img, u, v):
    H, W = img.shape[:2]
    u = np.abs(((u / W) + 1) % 2 - 1) * (W - 1)          # зеркальный повтор — без швов
    v = np.abs(((v / H) + 1) % 2 - 1) * (H - 1)
    return img[v.astype(int), u.astype(int)]


def stylize(mesh, parts, jd, prep, height_mm):
    """mesh — фигура в мм (Y вверх, лицом в +Z) с цветами вершин; parts — части по вершинам."""
    c = mesh.visual.vertex_colors[:, :3].astype(float)
    v, n = mesh.vertices, mesh.vertex_normals
    out = c.copy()
    parts = parts.copy()
    H = v[:, 1].max() - v[:, 1].min()
    y0 = v[:, 1].min()
    # «кожа» у щиколоток — ошибка разметки: ниже колен кожи нет (обувь/штанины)
    low_skin = (parts == SKIN) & (v[:, 1] < y0 + 0.28 * H)
    parts[low_skin & (v[:, 1] < y0 + 0.07 * H)] = SHOES
    parts[low_skin & (v[:, 1] >= y0 + 0.07 * H)] = BOTTOM
    low = part_lowpass(mesh, c, parts, 40)
    lab, lab_low = to_lab(c), to_lab(low)
    base = {}
    for q in (SKIN, HAIR, BEARD, TOP, BOTTOM, SHOES, OTHER):
        m = parts == q
        # тон — по местам, видным на фото прямо (лицом к камере): там нет домыслов Paint
        mf = m & (n[:, 2] > 0.5)
        if mf.sum() > 50:
            base[q] = np.median(lab[mf], 0)
        elif m.sum() > 50:
            base[q] = np.median(lab[m], 0)

    # голова — всё выше нижней границы бороды/лица
    head_y = v[np.isin(parts, [BEARD, HAIR])][:, 1].min() if np.isin(parts, [BEARD, HAIR]).any() else v[:, 1].max()
    on_head = v[:, 1] > head_y - 0.02 * height_mm
    top_y = v[:, 1].max()
    Hh = top_y - head_y                                       # от низа бороды до макушки
    cx_head = np.median(v[on_head, 0])

    # Борода одной формой: разметка «борода/кожа» по фото шумная (лоскуты на щеках).
    # Голосование соседей в радиусе ~1/8 головы; выше носа бороды не бывает.
    from scipy.spatial import cKDTree
    hb = np.where(on_head & np.isin(parts, [SKIN, BEARD]))[0]
    if len(hb) > 100 and (parts[hb] == BEARD).any():
        tree = cKDTree(v[hb])
        # «борода» = размечена бородой ИЛИ заметно темнее кожи лица (по сглаженному цвету)
        fs = (parts[hb] == SKIN) & (n[hb, 2] > 0.4)
        skin_L = np.median(lab_low[hb[fs], 0]) if fs.sum() > 50 else np.median(lab_low[hb, 0])
        # по цвету — только там, где лицо смотрит в камеру (сбоку и снизу темнее из-за света)
        is_b = ((parts[hb] == BEARD) | ((lab_low[hb, 0] - skin_L < -15) & (n[hb, 2] > 0.3))).astype(float)
        r = 0.07 * Hh
        frac = np.empty(len(hb))
        for i in range(0, len(hb), 20000):
            nb = tree.query_ball_point(v[hb[i:i + 20000]], r)
            frac[i:i + 20000] = [is_b[l].mean() for l in nb]
        beard = (frac > 0.45) & (v[hb, 1] < head_y + 0.40 * Hh)
        parts[hb] = np.where(beard, BEARD, SKIN)
        log(f"борода: {beard.sum()} вершин после сглаживания разметки")

    # голова (лицо, волосы, борода) — цвет прямо с фото, без «выравнивания» (оно давало плашки);
    # кожа тела — ровный тон, взятый с лица (лицо снято крупно и при хорошем свете)
    # Ворот: разметка фото в рост путает кожу/бороду/майку у шеи -> полоса пятен вместо края.
    # Ниже головы бороды и волос нет; у ворота кожа или майка — по сглаженному цвету.
    if SKIN in base and TOP in base:
        # только сам ворот: узкая полоса под шеей, у оси головы; светлое (принт) не трогаем
        band = (~on_head & (v[:, 1] > head_y - 0.045 * height_mm)
                & (np.abs(v[:, 0] - cx_head) < 0.09 * height_mm)
                & np.isin(parts, [SKIN, TOP, BEARD, HAIR, OTHER])
                & (lab_low[:, 0] < base[SKIN][0] + 10))
        dS = np.linalg.norm(lab_low[band] - base[SKIN], axis=1)
        dT = np.linalg.norm(lab_low[band] - base[TOP], axis=1)
        newp = np.where(dS < dT, SKIN, TOP)
        idx = np.where(band)[0]
        full = np.zeros(len(v), bool)
        full[idx[newp == SKIN]] = True
        sk = smooth_mask(mesh, band, full[band], iters=4)
        parts[idx] = np.where(sk, SKIN, TOP)
        log(f"ворот: {band.sum()} вершин переразмечено по цвету (кожа {sk.mean() * 100:.0f}%)")
    off = ~on_head & np.isin(parts, [BEARD, HAIR])
    parts[off] = SKIN
    face_skin = (parts == SKIN) & on_head & (n[:, 2] > 0.4)
    if face_skin.sum() > 50:
        base[SKIN] = np.median(lab[face_skin], 0)
    # Плоская раскраска (печать — 8 филаментов, фото-полутона на ней превращаются в пятна):
    # кожа — один тон; на лице поверх — только чёткие детали: тёмные (глаза, брови) и губы.
    if SKIN in base:
        m = parts == SKIN
        res = np.repeat(base[SKIN][None], m.sum(), 0)
        lm = lab[m]
        dL = lm[:, 0] - base[SKIN][0]
        da = lm[:, 1] - base[SKIN][1]
        face = on_head[m] & (n[m, 2] > 0.3)
        # тёмные детали — только глаза и брови (всё остальное тёмное на коже — тени)
        yy = (v[m, 1] - head_y) / Hh
        eyes = (yy > 0.42) & (yy < 0.68) & (np.abs(v[m, 0] - cx_head) < 0.32 * Hh)
        dark = smooth_mask(mesh, m, face & eyes & (dL < -30), iters=3)
        lips = smooth_mask(mesh, m, face & ~dark & (da > 12) & (yy > 0.12) & (yy < 0.32)
                           & (np.abs(v[m, 0] - cx_head) < 0.2 * Hh), iters=3)
        for q in (dark, lips):
            if q.sum() > 30:
                res[q] = np.median(lm[q], 0)
        out[m] = from_lab(res)
        log(f"лицо: детали тёмные {dark.sum()}, губы {lips.sum()} вершин")
    for q in (HAIR, BEARD):
        if q in base:
            out[parts == q] = from_lab(np.repeat(base[q][None], (parts == q).sum(), 0))

    if TOP in base:
        m = parts == TOP
        dL = lab[m][:, 0] - base[TOP][0]
        dC = np.linalg.norm(lab[m][:, 1:] - base[TOP][1:], axis=1)
        front = n[m, 2] > 0.2
        # принт: заметно светлее ткани и не похож на кожу (кожа руки у манжеты — не принт);
        # полутона по краю принта — это ткань (иначе на печати коричневый ореол)
        skin_d = np.linalg.norm(lab[m] - base[SKIN], axis=1) if SKIN in base else np.full(m.sum(), 99.0)
        prt = (dL > 45) & (skin_d > 35) & front
        # у манжет рукавов светлые блики фото — не принт: держимся дальше от кожи рук
        arms = (parts == SKIN) & ~on_head & (v[:, 1] < head_y - 0.08 * height_mm)
        if arms.sum() > 50:
            from scipy.spatial import cKDTree
            d_arm, _ = cKDTree(v[arms]).query(v[m], distance_upper_bound=0.03 * height_mm)
            prt &= ~np.isfinite(d_arm)
        prt = smooth_mask(mesh, m, prt)
        res = np.repeat(base[TOP][None], m.sum(), 0)
        if prt.any():
            res[prt] = np.median(lab[m][prt], 0)                # принт — один цвет
        out[m] = from_lab(res)
        log(f"верх: базовый цвет + принт на {prt.mean() * 100:.0f}% площади части")

    if BOTTOM in base:
        m = parts == BOTTOM
        sw, px_h = pants_swatch(jd, prep)
        if sw is not None:
            k = px_h / height_mm                               # px фото на мм фигурки
            x, y, z = v[m, 0], v[m, 1], v[m, 2]
            wf = np.abs(n[m, 2]) ** 2
            ws = np.abs(n[m, 0]) ** 2
            wsum = wf + ws + 1e-6
            cf = sample_mirror(sw, x * k, -y * k)
            cs = sample_mirror(sw, z * k, -y * k)
            out[m] = (cf * wf[:, None] + cs * ws[:, None]) / wsum[:, None]
        else:
            out[m] = from_lab(np.repeat(base[BOTTOM][None], m.sum(), 0))

    for q in (SHOES, OTHER):
        if q in base:
            out[parts == q] = from_lab(np.repeat(base[q][None], (parts == q).sum(), 0))
    return out, parts


def smooth_mask(mesh, part_mask, sub_mask, iters=2):
    """Мажоритарное сглаживание бинарной маски внутри части (убрать крап у границ принта)."""
    n = len(mesh.vertices)
    full = np.zeros(n)
    idx = np.where(part_mask)[0]
    full[idx[sub_mask]] = 1
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr() + sp.identity(n)
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(iters):
        full = (A @ full) / deg
        full = (full > 0.5).astype(float)
    return full[idx] > 0.5
