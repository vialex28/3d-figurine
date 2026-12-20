from compare import render
from pathlib import Path
import cv2
import numpy as np
def row(job):
    pic=render(Path("data/jobs")/job/"head/head.ply",size=340)
    return np.vstack(np.hsplit(pic,2))
cv2.imwrite("models.png",np.hstack([row(j) for j in ("portrait","turbo","alternate","single")]))
