from compare import render
import cv2, numpy as np, sys
from pathlib import Path

for name in sys.argv[1:]:
    jd=Path('data/jobs')/name
    mesh=jd/'figure/figure.ply'
    full=render(mesh,836,angles=(0,.83,1.57))
    panels=[full[:,k*836+248:k*836+588] for k in range(3)]
    cv2.imwrite(name+'-full.png',np.hstack(panels))
    face=render(mesh,520,neck=True,angles=(1.57,0,-1.57),window_mm=43)
    cv2.imwrite(name+'-face.png',np.hstack([face[:365,i*520+65:i*520+455] for i in range(3)]))
