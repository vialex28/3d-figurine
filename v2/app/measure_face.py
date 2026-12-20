from stages.s3b_detail import detect,render_gray,project,fit_ortho,load_view,load_json
import trimesh,numpy as np,cv2,sys
from pathlib import Path
def metrics(l):
    c=l[[468,473],:2].mean(0)
    d=np.linalg.norm(l[468,:2]-l[473,:2])
    print(np.round(np.array([l[b,0]-l[a,0] for a,b in [(234,454),(172,397),(98,327),(61,291)]]+[l[k,1]-c[1] for k in [1,13,152]]+[l[145,1]-l[159,1],l[374,1]-l[386,1]])/d*100,1))
for name in sys.argv[1:]:
    jd=Path('/data/jobs')/name
    photo,_,d=load_view(jd,load_json(jd/'prep.json')['views']['front'])
    print(name)
    metrics(detect(photo))
    m=trimesh.load(jd/'head/detail.ply',process=False)
    uv,z=project(m.vertices,'front')
    f,s=fit_ortho(uv,d['top'],d['cut'],d['center_u'])
    g=cv2.medianBlur(render_gray(m.vertices,m.vertex_normals,m.faces,f(uv),z,photo.shape[:2]),5)
    lm=detect((g[...,None]*[1.,.82,.7]).astype('uint8'))
    if lm is not None: metrics(lm)
