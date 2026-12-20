from stages.jersey import *
m=trimesh.load('data/jobs/true20/figure/figure.ply',process=False)
o=kit(m)
print(o.is_volume,len(o.faces),o.bounds)
o.export('kit.ply')
from compare import render
import cv2
for i,angle in enumerate([0,.8,3.14]):
    cv2.imwrite(f'kit{i}.png',render('kit.ply',1520,angles=(angle,))[195:1515,470:1050])
