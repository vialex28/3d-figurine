import cv2,numpy as np,trimesh
from compare import render
from pathlib import Path
panels=[]
for key in ['real','finish']:
 p=Path('data/jobs')/key/'figure/figure.ply'
 m=trimesh.load(p,process=False)
 v=m.vertices
 d=(151.6-v[:,1])/149.4*1092
 print(key,[round(np.ptp(v[(d>a)&(d<b),0])*1092/149.4,1) for a,b in [(40,106),(65,72),(118,124),(160,165),(209,211),(299,301)]])
 panels.append(render(p,780)[:,230:550])
cv2.imwrite('size-check.png',np.hstack(panels))
