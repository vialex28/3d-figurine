"""Совмещение фото лица с моделью головы по 468 точкам MediaPipe FaceMesh.

Модель головы рендерится (серый, со светом) в той же пиксельной системе, что и фото анфас;
на рендере и на фото ищутся точки лица; разность «фото − рендер» интерполируется тонкой
пластиной (TPS) и прибавляется к пиксельным координатам вершин. Так глаза, нос, рот модели
берут цвет ровно своих мест на фото, а не «похожего силуэта».
"""
import numpy as np


def render_gray(verts, normals, faces, px, depth, shape, light=(0.25, 0.35, 0.9)):
    """Серый рендер меша в пикселях снимка (px — проекция вершин, depth — к камере больше)."""
    import cv2
    H, W = shape
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    shade = 0.12 + 0.85 * np.clip(normals @ L, 0, 1)
    g = np.linspace(0, 1, 6)
    B = np.array([(a, b, 1 - a - b) for a in g for b in g if a + b <= 1 + 1e-9])
    img = np.zeros(H * W)
    zb = np.full(H * W, -np.inf)
    for b in B:
        p = (px[faces] * b[None, :, None]).sum(1)
        z = (depth[faces] * b[None, :]).sum(1)
        c = (shade[faces] * b[None, :]).sum(1)
        u = np.round(p[:, 0]).astype(int)
        v = np.round(p[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = v[ok] * W + u[ok]
        np.maximum.at(zb, idx, z[ok])
        sel = z[ok] >= zb[idx] - 1e-12
        img[idx[sel]] = c[ok][sel]
    img = img.reshape(H, W)
    hole = (img == 0).astype(np.uint8)
    cover = cv2.morphologyEx((img > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img8 = cv2.inpaint(img8, hole & cover, 3, cv2.INPAINT_TELEA)
    img8[cover == 0] = 0
    return img8


def landmarks(rgb, xyz=False):
    import mediapipe as mp
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=False, min_detection_confidence=0.3)
    res = fm.process(np.ascontiguousarray(rgb[..., :3]))
    fm.close()
    if not res.multi_face_landmarks:
        return None
    H, W = rgb.shape[:2]
    points = np.array([[p.x * W, p.y * H, -p.z * W] for p in res.multi_face_landmarks[0].landmark])
    return points if xyz else points[:, :2]


def fit_warp(lm_render, lm_photo, max_shift):
    """Функция px -> px + сдвиг (TPS по точкам лица), сдвиг ограничен max_shift пикселей."""
    from scipy.interpolate import RBFInterpolator
    d = lm_photo - lm_render
    rbf = RBFInterpolator(lm_render, d, kernel="thin_plate_spline", smoothing=2.0)
    # далеко от лица TPS уходит в линейную экстраполяцию — гасим к среднему сдвигу
    c = lm_render.mean(0)
    r_face = np.linalg.norm(lm_render - c, axis=1).max()
    mean_d = np.median(d, 0)

    def warp(px):
        out = np.empty_like(px)
        for i in range(0, len(px), 200_000):
            q = px[i:i + 200_000]
            dd = rbf(q)
            r = np.linalg.norm(q - c, axis=1)
            w = np.clip((2.0 * r_face - r) / r_face, 0, 1)[:, None]      # до 1 радиуса лица — полностью
            dd = w * dd + (1 - w) * mean_d
            n = np.linalg.norm(dd, axis=1, keepdims=True)
            dd = dd * np.minimum(1, max_shift / np.maximum(n, 1e-9))
            out[i:i + 200_000] = q + dd
        return out

    return warp, float(np.median(np.linalg.norm(d, axis=1)))


def debug_image(render, photo, lm_r, lm_p):
    import cv2
    a = cv2.cvtColor(render, cv2.COLOR_GRAY2BGR)
    b = cv2.cvtColor(np.ascontiguousarray(photo[..., :3]), cv2.COLOR_RGB2BGR)
    for p in lm_r:
        cv2.circle(a, tuple(np.round(p).astype(int)), 1, (0, 0, 255), -1)
    for p in lm_p:
        cv2.circle(b, tuple(np.round(p).astype(int)), 1, (0, 255, 0), -1)
    for p in lm_r:
        cv2.circle(b, tuple(np.round(p).astype(int)), 1, (0, 0, 255), -1)
    return np.concatenate([a, b], 1)
