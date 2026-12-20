"""Общие утилиты этапов: файлы задачи, параметры, геометрия проекций."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def job_dir() -> Path:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m stages.<stage> <job_dir>")
    return Path(sys.argv[1])


def load_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_np_default),
                          encoding="utf-8")


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def params(jd: Path) -> dict:
    p = load_json(jd / "params.json", {}) or {}
    defaults = {
        "height_mm": 150.0,
        "colors": 1,
        "base": True,
        "refine": False,
        "smooth": False,
        "mode": "graft",       # whole — фигурка целиком по фото в рост; graft — пересадка головы
        "quality": "normal",   # fast | normal | high
        "seed": 12345,
    }
    defaults.update(p)
    return defaults


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def warn(jd: Path, msg: str):
    """Предупреждение — попадает в state задачи и показывается в UI."""
    log("WARN: " + msg)
    wpath = jd / "warnings.json"
    w = load_json(wpath, []) or []
    w.append(msg)
    save_json(wpath, w)


# ---------------------------------------------------------------------------
# Каноническая система координат мешей (после нормализации в stage head/body):
#   Y — вверх, лицо смотрит в +Z, левая рука человека — в +X.
# Виды (ортографические камеры), как в Hunyuan3D-2mv:
#   front — камера на +Z;   на снимке u = x
#   left  — камера на +X (видно левое ухо, нос смотрит ВЛЕВО на снимке);  u = -z
#   right — камера на -X (видно правое ухо, нос смотрит ВПРАВО на снимке); u = z
#   back  — камера на -Z;   u = -x
# v на снимке растёт вниз: v = -y.  depth — к камере (больше = ближе).
# ---------------------------------------------------------------------------

def project(verts: np.ndarray, view: str):
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    if view == "front":
        return np.stack([x, -y], 1), z
    if view == "left":
        return np.stack([-z, -y], 1), x
    if view == "right":
        return np.stack([z, -y], 1), -x
    if view == "back":
        return np.stack([-x, -y], 1), -z
    raise ValueError(view)


def view_dir(view: str) -> np.ndarray:
    """Направление на камеру (нормаль, видимая камере, имеет положительную проекцию)."""
    return {"front": np.array([0, 0, 1.0]), "back": np.array([0, 0, -1.0]),
            "left": np.array([1.0, 0, 0]), "right": np.array([-1.0, 0, 0])}[view]


def fit_ortho(mesh_uv: np.ndarray, top_px: float, bottom_px: float, center_u_px: float,
              mesh_top: float = None, mesh_bottom: float = None, mesh_center_u: float = None):
    """Подобие mesh-проекция -> пиксели снимка по вертикали (верх/низ) и центру по горизонтали.
    Возвращает функцию uv_mesh -> uv_px и масштаб (px на единицу меша)."""
    mt = mesh_uv[:, 1].min() if mesh_top is None else mesh_top
    mb = mesh_uv[:, 1].max() if mesh_bottom is None else mesh_bottom
    mc = 0.5 * (mesh_uv[:, 0].min() + mesh_uv[:, 0].max()) if mesh_center_u is None else mesh_center_u
    s = (bottom_px - top_px) / max(mb - mt, 1e-6)

    def f(uv):
        return np.stack([(uv[:, 0] - mc) * s + center_u_px, (uv[:, 1] - mt) * s + top_px], 1)

    return f, s


def zbuffer_visible(uv_px: np.ndarray, depth: np.ndarray, shape, radius: int = 2, eps: float = None):
    """Видимость вершин по точечному z-буферу (вершины меша плотные)."""
    H, W = shape
    if eps is None:
        eps = 0.01 * (depth.max() - depth.min() + 1e-9)
    zb = np.full(H * W, -np.inf)
    ui = np.round(uv_px[:, 0]).astype(int)
    vi = np.round(uv_px[:, 1]).astype(int)
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            uu, vv = ui + du, vi + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            np.maximum.at(zb, vv[ok] * W + uu[ok], depth[ok])
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    vis = np.zeros(len(depth), bool)
    vis[ok] = depth[ok] >= zb[vi[ok] * W + ui[ok]] - eps
    return vis


def sample_image(img: np.ndarray, uv_px: np.ndarray):
    """Билинейная выборка RGB(A) по координатам пикселей."""
    import cv2
    n = len(uv_px)
    W = 1024                                   # remap ограничен 32767 по стороне — укладываем в сетку
    pad = (-n) % W
    mapx = np.r_[uv_px[:, 0], np.zeros(pad)].astype(np.float32).reshape(-1, W)
    mapy = np.r_[uv_px[:, 1], np.zeros(pad)].astype(np.float32).reshape(-1, W)
    out = cv2.remap(img, mapx, mapy, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.reshape(-1, img.shape[2] if img.ndim == 3 else 1)[:n]


def erode_alpha(rgba: np.ndarray, frac: float = 0.006):
    """Края маски содержат цвет фона (стена, кровать) — для покраски берём только «внутренность»."""
    import cv2
    k = max(3, int(frac * max(rgba.shape[:2]))) | 1
    out = rgba.copy()
    out[..., 3] = cv2.erode(rgba[..., 3], np.ones((k, k), np.uint8))
    return out


def propagate_colors(mesh, colors: np.ndarray, known: np.ndarray, max_iter: int = 400):
    """Заливает неизвестные цвета вершин от соседей (затылок, макушка, бока)."""
    import scipy.sparse as sp
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(n, n)).tocsr()
    colors = colors.astype(np.float64).copy()
    known = known.copy()
    colors[~known] = 0
    for _ in range(max_iter):
        if known.all():
            break
        k = known.astype(np.float64)
        s = A @ (colors * k[:, None])
        c = A @ k
        newly = (~known) & (c > 0)
        if not newly.any():
            break
        colors[newly] = s[newly] / c[newly, None]
        known = known | newly
    if (~known).any():
        colors[~known] = colors[known].mean(0) if known.any() else 128
    return colors


def smooth_1d(a: np.ndarray, sigma: float):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(a, sigma, mode="nearest")
