from compare import *
frames=[]
for key in ['scale112','dec20-four','true20']:
 p=Path('data/jobs')/key/'figure/figure.ply'
 v=trimesh.load(p,process=False).vertices
 print(key, np.ptp(v[v[:,1]>140,0]))
 frames.append(render(p,810,angles=(0,))[:,245:565])
cv2.imwrite('calibrated.png',np.hstack(frames))
