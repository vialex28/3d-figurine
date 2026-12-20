"""Семантические части для раскраски под FDM: красим не «цвета фото», а части тела.

Сегментация — MediaPipe selfie_multiclass (фон, волосы, кожа тела, кожа лица, одежда, прочее).
Борода/брови — тёмное внутри лица + волосы ниже носа. Одежда делится на верх/низ по линии бёдер,
обувь — всё ниже лодыжек.
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

NONE, SKIN, HAIR, BEARD, TOP, BOTTOM, SHOES, OTHER, BASE = range(9)
NPARTS = 9
NAMES = {SKIN: "кожа", HAIR: "волосы", BEARD: "борода/брови", TOP: "верх одежды", BOTTOM: "низ одежды",
         SHOES: "обувь", OTHER: "аксессуары", BASE: "подставка"}

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")


def model_path() -> str:
    p = Path(os.environ.get("MODELS_DIR", "/models")) / "mediapipe" / "selfie_multiclass.tflite"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, p)
    return str(p)


class PartSegmenter:
    def __init__(self):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path()), output_category_mask=True))

    def _classes(self, rgb):
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[..., :3]))
        return self.seg.segment(img).category_mask.numpy_view().copy()

    def classes(self, rgb):
        """Модель квадратная (256x256): высокий кроп (человек в рост) режем на квадратные плитки
        с перекрытием, каждый пиксель берём из плитки, где он ближе к центру."""
        H, W = rgb.shape[:2]
        if H <= 1.3 * W:
            return self._classes(rgb)
        side = W
        starts = list(range(0, max(1, H - side), int(0.6 * side))) + [H - side]
        out = np.zeros((H, W), np.uint8)
        best = np.full(H, np.inf)
        for y0 in sorted(set(starts)):
            c = self._classes(rgb[y0:y0 + side])
            dist = np.abs(np.arange(H) - (y0 + side / 2))
            rows = (np.arange(H) >= y0) & (np.arange(H) < y0 + side) & (dist < best)
            out[rows] = c[np.arange(H)[rows] - y0]
            best[rows] = dist[rows]
        return out

    def parts(self, rgb, mask, nose_y=None, hip_y=None, ankle_y=None, skin_lab=None):
        """Карта частей (uint8) для кропа. nose_y/hip_y/ankle_y — в пикселях кропа."""
        import cv2
        cat = self.classes(rgb)
        H, W = cat.shape
        lab = np.zeros((H, W), np.uint8)
        lab[cat == 1] = HAIR
        lab[(cat == 2) | (cat == 3)] = SKIN
        lab[cat == 4] = TOP
        lab[cat == 5] = OTHER
        L = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        rows = np.arange(H)[:, None]
        face = cat == 3
        if face.sum() > 200:
            # борода и брови: заметно темнее кожи лица
            skin_L = np.median(L[..., 0][face])
            dark = face & (L[..., 0] < skin_L - 22)
            if nose_y is not None:
                dark |= (cat == 1) & (rows > nose_y)          # волосы ниже носа — борода
            dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            lab[dark] = BEARD
        # «прочее» цвета кожи — это кожа (руки на мелком фото модель путает)
        sk = ((cat == 2) | (cat == 3)) & mask
        if skin_lab is None and sk.sum() > 50:
            skin_lab = np.median(L[sk], 0)
        if skin_lab is not None:
            other = lab == OTHER
            d = np.linalg.norm(L[..., 1:] - skin_lab[1:], axis=-1)
            lab[other & (d < 12) & (np.abs(L[..., 0] - skin_lab[0]) < 45)] = SKIN
        if hip_y is not None:
            # на фото в рост «волосы/борода» ниже плеч — это тёмная одежда (ремень, складки)
            if nose_y is not None:
                low = rows > nose_y + 0.35 * (hip_y - nose_y)
                lab[((lab == HAIR) | (lab == BEARD)) & low] = TOP
            lab[(lab == TOP) & (rows > hip_y)] = BOTTOM
        if ankle_y is not None:
            # штанины закрывают лодыжки: ниже лодыжки обувь — только то, что по цвету не похоже на низ
            low = ((lab == TOP) | (lab == BOTTOM) | (lab == OTHER)) & (rows > ankle_y)
            bot = (lab == BOTTOM) & (rows <= ankle_y) & mask
            if bot.sum() > 100:
                ref = np.median(L[bot], 0)
                like = np.linalg.norm(L - ref, axis=-1) < 30
                lab[low & like] = BOTTOM
                lab[low & ~like] = SHOES
            else:
                lab[low] = SHOES
        lab[~mask] = NONE
        # пиксели силуэта без класса — по ближайшему классу
        miss = mask & (lab == NONE)
        if miss.any() and (lab != NONE).any():
            import scipy.ndimage as ndi
            _, (iy, ix) = ndi.distance_transform_edt(lab == NONE, return_indices=True)
            lab[miss] = lab[iy[miss], ix[miss]]
        return lab


PREVIEW = np.array([[0, 0, 0], [240, 190, 160], [90, 60, 30], [60, 50, 50], [40, 80, 220],
                    [200, 40, 40], [240, 240, 240], [40, 200, 40], [90, 90, 90]], np.uint8)


def preview(rgb, lab):
    return (rgb[..., :3] // 2 + PREVIEW[lab] // 2).astype(np.uint8)


def sample_labels(lab: np.ndarray, uv_px: np.ndarray):
    H, W = lab.shape
    u = np.clip(np.round(uv_px[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(uv_px[:, 1]).astype(int), 0, H - 1)
    return lab[v, u]


def propagate_labels(mesh, labels: np.ndarray, known: np.ndarray, max_iter: int = 400, weights=None):
    """Неизвестные метки вершин — большинством известных соседей (затылок, спина).
    weights — множители голосов по частям (на теле кожа растекается неохотно)."""
    import scipy.sparse as sp
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    labels = labels.copy()
    known = known.copy()
    for _ in range(max_iter):
        if known.all():
            break
        onehot = np.zeros((n, NPARTS))
        onehot[np.where(known)[0], labels[known]] = 1
        votes = A @ onehot
        if weights is not None:
            votes = votes * weights[None, :]
        newly = (~known) & (votes.sum(1) > 0)
        if not newly.any():
            break
        labels[newly] = votes[newly].argmax(1)
        known |= newly
    labels[~known] = SKIN
    return labels


def smooth_labels_vertices(mesh, labels: np.ndarray, iters: int = 2):
    import scipy.sparse as sp
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    for _ in range(iters):
        onehot = np.zeros((n, NPARTS))
        onehot[np.arange(n), labels] = 1
        votes = A @ onehot + 1.5 * onehot
        labels = votes.argmax(1)
    return labels
