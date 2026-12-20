"""Compare raw and fitted geometry with identical scale and lighting."""
import sys
from pathlib import Path
import numpy as np
import cv2
import trimesh

def render(path, size=420, neck=False, angles=None, window_mm=29):
    mesh = trimesh.load(path, process=False)
    v = mesh.vertices - mesh.bounds.mean(0)
    if neck:
        v[:,1] -= mesh.extents[1]*.366
    n = mesh.vertex_normals
    scale = (size-16)/mesh.extents.max()
    views = []
    if neck: scale = size/window_mm
    for a in (angles if angles is not None else ((0,1.57,3.14) if neck else (0,.8))):
        c,s = np.cos(a),np.sin(a)
        r = np.array([[c,0,-s],[0,1,0],[s,0,c]])
        pts = v @ r.T
        shade = 38+197*np.maximum(0,n @ r.T @ [-.45,.52,.72])
        xy = pts[:,:2]*[scale,-scale]+size/2
        img = np.full((size,size),26,dtype='uint8')
        zb = np.full((size,size),-np.inf)
        faces = mesh.faces[(mesh.face_normals @ r.T)[:,2]>0]
        if neck: faces = faces[np.abs(v[faces,1].mean(1)) < window_mm/2+2]
        for start in range(0,len(faces),10000):
            f = faces[start:start+10000]
            tri = xy[f]
            lo,hi = np.ceil(tri.min(1)).astype(int),np.floor(tri.max(1)).astype(int)
            nx,ny = np.maximum(hi-lo+1,0).T
            num = nx*ny
            i = np.repeat(np.arange(len(f)),num)
            offset = np.arange(len(i)) - (np.cumsum(num)-num)[i]
            x,y = lo[i,0]+offset%nx[i],lo[i,1]+offset//nx[i]
            a,b,c = tri[i].transpose(1,0,2)
            dx,dy = x-a[:,0],y-a[:,1]
            u,vv = (b-a).T
            j,k = (c-a).T
            det = u*k-vv*j
            det[det==0] = np.nan
            l,m = (dx*k-dy*j)/det,(dy*u-dx*vv)/det
            ok = (l>=0)&(m>=0)&(l+m<=1)&(x>=0)&(x<size)&(y>=0)&(y<size)
            weights = np.column_stack((1-l-m,l,m))[ok]
            x,y,fi = x[ok],y[ok],f[i[ok]]
            z = (weights*pts[fi,2]).sum(1)
            np.maximum.at(zb,(y,x),z)
            hit = z==zb[y,x]
            img[y[hit],x[hit]] = (weights[hit]*shade[fi[hit]]).sum(1)
        views.append(img)
    return np.hstack(views)

if __name__=='__main__':
    cv2.imwrite(sys.argv[1],np.vstack([render(Path(p),neck="neck" in sys.argv[1]) for p in sys.argv[2:]]))
