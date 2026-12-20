from compare import *
old=Path("data/jobs/true20/figure/figure.ply")
new=Path("data/jobs/jersey20/figure/figure.ply")
a=trimesh.load(old,process=False)
b=trimesh.load(new,process=False)
from scipy.spatial import cKDTree
def head(m):return m.vertices[m.vertices[:,1]>130]
print('Head max distance',cKDTree(head(a)).query(head(b))[0].max(),len(head(a)),len(head(b)))
del a,b
before=render(old,1050,angles=(0,))[:,338:712]
after=render(new,1050,angles=(0,.86,3.14159))
cv2.imwrite('jersey20-review.png',np.hstack([before]+[after[:,k*1050+338:k*1050+712] for k in [0,1,2]]))
detail=render(new,1940,angles=(0,))[:,600:1340]
cv2.imwrite('jersey20-detail.png',detail[260:1140])
