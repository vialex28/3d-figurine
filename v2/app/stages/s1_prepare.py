"""Этап 1. Подготовка фото: вырезание фона, ориентиры, кропы головы для мультивью.

Вход:  input/front.*, input/profile1.*, [input/profile2.*], [input/body.*]
Выход: prep/head_front.png, head_left.png, head_right.png, [body.png], prep.json
"""
import numpy as np
import cv2
from PIL import Image, ImageOps

try:  # фото с iPhone (HEIC)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from .common import job_dir, params, save_json, log, warn, smooth_1d

MAX_SIDE = 1600
HEAD_CUT = 1.85     # кроп головы: верх + HEAD_CUT * (нос - верх) — подбородок + шея, без плеч
MIN_PROFILE_ANGLE = 75   # профиль, повёрнутый от камеры меньше чем на столько градусов, — это 3/4, не профиль


def load_rgb(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.array(im)


def find_input(jd, name):
    c = sorted((jd / "input").glob(name + ".*"))
    return c[0] if c else None


class Segmenter:
    def __init__(self):
        from rembg import new_session
        self.session = new_session("isnet-general-use")

    def __call__(self, rgb):
        from rembg import remove
        rgba = np.array(remove(Image.fromarray(rgb), session=self.session))
        mask = rgba[..., 3] > 127
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        if n > 1:
            big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = lab == big
        if mask.sum() < 1000:
            raise RuntimeError("не удалось отделить человека от фона")
        return mask


def extents(mask):
    """Левая/правая граница маски по строкам (nan, где пусто)."""
    H, W = mask.shape
    any_ = mask.any(1)
    left = np.where(any_, mask.argmax(1), np.nan).astype(float)
    right = np.where(any_, W - 1 - mask[:, ::-1].argmax(1), np.nan).astype(float)
    return left, right


def head_rows(mask):
    """Верх головы и строка шеи (минимум ширины ниже головы)."""
    H = mask.shape[0]
    rows = np.where(mask.any(1))[0]
    top, bottom = rows[0], rows[-1]
    l, r = extents(mask)
    w = np.nan_to_num(r - l, nan=0)
    w = smooth_1d(w, max(2, H * 0.004))
    d0 = w[top:top + max(5, int(0.3 * (bottom - top)))].max()
    d = w[top:top + max(5, int(1.0 * d0))].max()
    a, b = int(top + 0.9 * d), int(min(bottom, top + 1.9 * d))
    neck = a + int(np.argmin(w[a:b + 1])) if b > a else bottom
    return int(top), int(neck), l, r


def roughness(edge):
    e = smooth_1d(edge, 2)
    return float(np.abs(np.diff(e, 2)).sum())


class FaceMesh:
    def __init__(self):
        import mediapipe as mp
        self.fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                  refine_landmarks=False, min_detection_confidence=0.4)

    def __call__(self, rgb):
        res = self.fm.process(rgb)
        if not res.multi_face_landmarks:
            return None
        H, W = rgb.shape[:2]
        return np.array([[p.x * W, p.y * H] for p in res.multi_face_landmarks[0].landmark])


def off_axis_angle(lm, shape):
    """Угол поворота лица от камеры (0 — анфас, 90 — строгий профиль), solvePnP по 6 точкам."""
    H, W = shape[:2]
    model = np.array([(0, 0, 0), (0, -330, -65), (-225, 170, -135), (225, 170, -135),
                      (-150, -150, -125), (150, -150, -125)], np.float64)
    img = lm[[1, 152, 33, 263, 61, 291]].astype(np.float64)
    cam = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(model, img, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    f = R @ np.array([0, 0, 1.0])
    return float(np.degrees(np.arccos(min(1.0, abs(f[2])))))


def auto_level(rgb, mask):
    """Тёмные комнатные фото -> яркость по силуэту человека: 95-й перцентиль яркости в ~225."""
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[mask]
    if luma.size < 100:
        return rgb
    gain = float(np.clip(225.0 / max(np.percentile(luma, 95), 1), 1.0, 2.5))
    return np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def crop_head(rgb, mask, top, cut, pad_frac=0.06):
    rows = slice(max(0, top), cut)
    m = mask.copy()
    m[cut:] = False
    cols = np.where(m.any(0))[0]
    H, W = mask.shape
    pad = int(pad_frac * (cut - top))
    y0, y1 = max(0, top - pad), min(H, cut + pad)
    x0, x1 = max(0, cols[0] - pad), min(W, cols[-1] + pad)
    rgba = np.dstack([rgb, (m * 255).astype(np.uint8)])[y0:y1, x0:x1]
    return rgba, (x0, y0)


def to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def skin_ref(rgb, nose, size):
    """Эталон цвета кожи — медиана квадрата вокруг носа на анфас."""
    x, y, r = int(nose[0]), int(nose[1]), max(3, int(size))
    patch = rgb[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
    return to_lab(np.median(patch, 0).reshape(1, 1, 3))[0, 0]


def analyse_profile(rgb, mask, skin):
    """Куда смотрит нос. Два признака, не зависящих от причёски:
    1) у края со стороны лица — кожа, со стороны затылка — волосы (эталон кожи с анфас);
    2) шея крепится ближе к затылку, а не под лицом."""
    top, neck, l, r = head_rows(mask)
    h = neck - top
    lab = to_lab(rgb)
    bw = max(3, int(0.06 * h))
    sl, sr, n = 0, 0, 0
    for y in range(int(top + 0.4 * h), int(top + 0.75 * h)):
        if np.isnan(l[y]):
            continue
        li, ri = int(l[y]), int(r[y])
        for side, (x0, x1) in (("l", (li, li + bw)), ("r", (ri - bw + 1, ri + 1))):
            px = lab[y, x0:x1][mask[y, x0:x1]]
            if len(px) == 0:
                continue
            d = np.sqrt((0.5 * (px[:, 0] - skin[0])) ** 2 + (px[:, 1] - skin[1]) ** 2 + (px[:, 2] - skin[2]) ** 2)
            frac = float((d < 18).mean())
            if side == "l":
                sl += frac
            else:
                sr += frac
        n += 1
    s_skin = (sl - sr) / max(n, 1)                      # >0 — кожа слева, лицо слева
    ym = int(top + 0.55 * h)
    hl, hr = l[ym], r[ym]
    cn = 0.5 * (l[neck] + r[neck])
    pos = (cn - hl) / max(hr - hl, 1)
    s_neck = (pos - 0.5) * 2                            # >0 — шея справа (затылок справа), лицо слева
    score = 2 * s_skin + s_neck
    face = "left" if score > 0 else "right"             # нос смотрит влево на снимке -> вид 'left'
    return dict(top=top, neck=neck, face=face, conf=abs(score),
                why=f"кожа {s_skin:+.2f}, шея {s_neck:+.2f}", **nose_on_side(mask, top, neck, face))


def nose_on_side(mask, top, neck, face):
    """Кончик носа — самая выступающая точка края со стороны лица."""
    _, _, l, r = head_rows(mask)
    h = neck - top
    a2, b2 = int(top + 0.35 * h), int(top + 0.8 * h)
    if face == "left":
        i = a2 + int(np.nanargmin(l[a2:b2]))
        return dict(nose=(l[i], i))
    i = a2 + int(np.nanargmax(r[a2:b2]))
    return dict(nose=(r[i], i))


def main():
    jd = job_dir()
    out = jd / "prep"
    out.mkdir(exist_ok=True)
    from weights import vision
    vision(install_pose=find_input(jd, "body") is not None)
    seg = Segmenter()
    fm = FaceMesh()
    from .parts import PartSegmenter, preview as parts_preview
    ps = PartSegmenter()

    def save_parts(view, rgba, nose_y=None, hip_y=None, ankle_y=None):
        lab = ps.parts(rgba[..., :3], rgba[..., 3] > 127, nose_y=nose_y, hip_y=hip_y, ankle_y=ankle_y)
        Image.fromarray(lab).save(out / f"parts_{view}.png")
        Image.fromarray(parts_preview(rgba, lab)).save(out / f"partsview_{view}.png")
    prep = {"views": {}}

    # ---------- анфас ----------
    p = find_input(jd, "front")
    if p is None:
        raise SystemExit("нет фото анфас")
    rgb = load_rgb(p)
    mask = seg(rgb)
    top, neck, l, r = head_rows(mask)
    lm = fm(rgb)
    if lm is not None:
        nose, chin = lm[1], lm[152]
        log(f"front: лицо найдено, нос {nose.round()}, подбородок {chin.round()}")
    else:
        warn(jd, "Анфас: лицо не распознано, ориентиры оценены по силуэту — качество ниже")
        ny = top + 0.55 * (neck - top)
        nose = np.array([np.nanmean([l[int(ny)], r[int(ny)]]), ny])
        chin = np.array([nose[0], top + 0.85 * (neck - top)])
    u = nose[1] - top
    skin = skin_ref(rgb, nose, 0.06 * u)
    cut = int(min(mask.shape[0], top + HEAD_CUT * u))
    rgba, (x0, y0) = crop_head(auto_level(rgb, mask), mask, top, cut)
    Image.fromarray(rgba).save(out / "head_front.png")
    save_parts("front", rgba, nose_y=nose[1] - y0)
    prep["views"]["front"] = dict(file="head_front.png", top=top - y0, cut=cut - y0,
                                  nose=[nose[0] - x0, nose[1] - y0], chin=[chin[0] - x0, chin[1] - y0])

    # ---------- профили ----------
    profs = []
    for name in ("profile1", "profile2"):
        p = find_input(jd, name)
        if p is None:
            continue
        rgb = load_rgb(p)
        mask = seg(rgb)
        plm = fm(rgb)
        ang = off_axis_angle(plm, rgb.shape) if plm is not None else None
        if ang is not None and 60 <= ang < MIN_PROFILE_ANGLE and params(jd).get("allow_oblique_profile", False):
            warn(jd, f"{name}: поворот ~{ang:.0f}°, косой ракурс включён для сравнения")
        elif ang is not None and ang < MIN_PROFILE_ANGLE:
            warn(jd, f"{'Профиль 1' if name == 'profile1' else 'Профиль 2'} снят под углом ~{ang:.0f}° "
                     f"к камере, а нужен строго сбоку (90°) — фото не используется. Пересними: видно "
                     f"одно ухо, второго глаза не видно.")
            continue
        a = analyse_profile(rgb, mask, skin)
        log(f"{name}: нос смотрит {a['face']} (уверенность {a['conf']:.2f}; {a['why']}; "
            f"поворот {'лицо не найдено — похоже на строгий профиль' if ang is None else f'{ang:.0f}°'})")
        profs.append((name, rgb, mask, a))
    if not profs:
        warn(jd, "Нет годных профилей — голова строится только по анфас, бока и затылок додуманы")

    def flip(item):
        name, rgb, mask, a = item
        rgb, mask = rgb[:, ::-1].copy(), mask[:, ::-1].copy()
        a = analyse_profile(rgb, mask, skin)
        return (name + "_mirror", rgb, mask, a)

    forced = params(jd).get("profile1_side", "auto")
    if not profs:
        pass
    elif forced in ("left", "right"):
        other = "right" if forced == "left" else "left"
        profs[0][3]["face"] = forced
        if len(profs) > 1:
            profs[1][3]["face"] = other
        log(f"сторона профиля задана вручную: profile1 = {forced}")
        if len(profs) == 1:
            n, rgb_, mask_, _ = profs[0]
            rgb_, mask_ = rgb_[:, ::-1].copy(), mask_[:, ::-1].copy()
            profs.append((n + "_mirror", rgb_, mask_, {**analyse_profile(rgb_, mask_, skin), "face": other}))
            warn(jd, "Дан один профиль — второй получен зеркалированием (асимметрия лица потеряется)")
        # нос ищем заново со стороны, заданной вручную
        for i, (n, rgb_, mask_, a) in enumerate(profs):
            profs[i] = (n, rgb_, mask_, {**a, **nose_on_side(mask_, a["top"], a["neck"], a["face"])})
    elif len(profs) == 1:
        warn(jd, "Дан один профиль — второй получен зеркалированием (асимметрия лица потеряется)")
        profs.append(flip(profs[0]))
    elif len(profs) == 2 and profs[0][3]["face"] == profs[1][3]["face"]:
        best = max(profs, key=lambda t: t[3]["conf"])
        warn(jd, f"Оба профиля определились как '{best[3]['face']}' — второй заменён зеркальной копией "
                 f"{best[0]}. Проверь, что сняты разные стороны.")
        profs = [best, flip(best)]

    for name, rgb, mask, a in profs:
        view = a["face"]
        u = a["nose"][1] - a["top"]
        cut = int(min(mask.shape[0], a["top"] + HEAD_CUT * u))
        rgba, (x0, y0) = crop_head(auto_level(rgb, mask), mask, a["top"], cut)
        Image.fromarray(rgba).save(out / f"head_{view}.png")
        save_parts(view, rgba, nose_y=a["nose"][1] - y0)
        prep["views"][view] = dict(file=f"head_{view}.png", source=name, top=a["top"] - y0,
                                   cut=cut - y0, nose=[a["nose"][0] - x0, a["nose"][1] - y0])

    # ---------- тело ----------
    p = find_input(jd, "body")
    if p is not None:
        rgb = load_rgb(p)
        if params(jd).get("body_mirror"):
            rgb = rgb[:, ::-1].copy()
            log("фото в рост отзеркалено (селфи в зеркале)")
        H, W = rgb.shape[:2]
        mask = seg(rgb)
        import mediapipe as mp
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2,
                                    enable_segmentation=True) as pose:
            res = pose.process(rgb)
        if res.pose_landmarks is not None and res.segmentation_mask is not None:
            # rembg режет «всё переднее» (кровать, собаку) — оставляем только человека по маске позы
            person = (res.segmentation_mask > 0.5).astype(np.uint8)
            k = max(3, int(0.015 * H)) | 1
            person = cv2.dilate(person, np.ones((k, k), np.uint8)) > 0
            before = mask.sum()
            mask = mask & person
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            if n > 1:
                mask = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            if mask.sum() < 0.9 * before:
                log(f"тело: убрано лишнее вокруг человека ({100 * (1 - mask.sum() / before):.0f}% маски)")
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = int(0.03 * (y1 - y0))
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = min(H, y1 + pad), min(W, x1 + pad)
        body = dict(file="body.png")
        if res.pose_landmarks:
            L = np.array([[q.x * W, q.y * H] for q in res.pose_landmarks.landmark])
            nose, mouth = L[0], (L[9] + L[10]) / 2
            ears = L[[7, 8]]
            chin_y = mouth[1] + 1.35 * (mouth[1] - nose[1])
            half = max(abs(ears[0, 0] - ears[1, 0]) * 0.6, 0.03 * W)
            band = mask[:, int(max(0, nose[0] - half)):int(nose[0] + half)]
            head_top = int(np.argmax(band.any(1)))
            body.update(nose=[nose[0] - x0, nose[1] - y0], head_top=head_top - y0,
                        chin=[nose[0] - x0, chin_y - y0],
                        # руки: плечо, локоть, запястье, кисть (для маски «руки перед телом»)
                        arms=[[[L[i, 0] - x0, L[i, 1] - y0] for i in chain]
                              for chain in ((11, 13, 15, 19), (12, 14, 16, 20))],
                        shoulder_w=float(np.linalg.norm(L[11] - L[12])))
            log(f"body: поза найдена, голова {head_top}..{chin_y:.0f}px")
        else:
            warn(jd, "Фото в рост: поза не распознана, положение головы оценено грубо")
            top = ys.min()
            hh = (ys.max() - top) / 7.5
            cx = np.mean(xs[ys < top + hh])
            body.update(nose=[cx - x0, top + 0.6 * hh - y0], head_top=top - y0,
                        chin=[cx - x0, top + hh - y0])
        rgba = np.dstack([auto_level(rgb, mask), (mask * 255).astype(np.uint8)])[y0:y1, x0:x1]
        Image.fromarray(rgba).save(out / "body.png")
        if res.pose_landmarks:
            hip_y = float((L[23, 1] + L[24, 1]) / 2 - y0)
            ankle_y = float(min(L[27, 1], L[28, 1]) - y0 - 0.02 * (y1 - y0))
            save_parts("body", rgba, nose_y=float(L[0, 1] - y0), hip_y=hip_y, ankle_y=ankle_y)
        else:
            save_parts("body", rgba)
        prep["body"] = body
    else:
        log("фото в рост не дано — будет бюст")

    save_json(jd / "prep.json", prep)
    log("prepare OK")


if __name__ == "__main__":
    main()
