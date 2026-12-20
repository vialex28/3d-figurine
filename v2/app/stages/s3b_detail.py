"""One-image face detail pass. Coordinate convention x right, y up, z towards viewer."""
from pathlib import Path
import cv2, numpy as np, trimesh
from .common import job_dir, params, load_json, log, project, fit_ortho, warn
from .s3_head import load_view
from .face_align import render_gray


def detect(img):
    import mediapipe as mp
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                         min_detection_confidence=.25) as fm:
        r=fm.process(np.ascontiguousarray(img[:,:,:3]))
    if not r.multi_face_landmarks: return None
    h,w=img.shape[:2]
    return np.array([[q.x*w,q.y*h,-q.z*w] for q in r.multi_face_landmarks[0].landmark])


def reconstruct(photo, lm, folder):
    import onnxruntime as ort
    s=ort.InferenceSession(str(folder/'mb.onnx'),providers=['CPUExecutionProvider'])
    lo,hi=lm[:468,:2].min(0),lm[:468,:2].max(0)
    size=(hi-lo).mean()*1.52
    center=(lo+hi)/2
    M=np.column_stack([np.eye(2)*120/size,60-center*120/size])
    crop=cv2.warpAffine(photo[:,:,2::-1],M,(120,120))
    x=(crop.transpose(2,0,1)[None].astype('f')-127.5)/128.
    b=np.load(folder/'face.npz',allow_pickle=False)
    param=s.run(None,{s.get_inputs()[0].name:x})[0].ravel()*b['std']+b['mean']
    v=(b['u'][:,0]+b['w_shp']@param[12:52]+b['w_exp']@param[52:]).reshape(-1,3)
    return v,b['tri'].T,b['keypoints'][::3]//3


def main():
    jd=job_dir()
    p=params(jd)
    out=jd/'head'
    (out/'detail.ply').unlink(missing_ok=True)
    if p['quality']!='portrait' or p.get('mode')=='whole': return
    mesh=trimesh.load(out/'head.ply',process=False)
    photo,_,d=load_view(jd,load_json(jd/'prep.json')['views']['front'])
    uv,z=project(mesh.vertices,'front')
    f,scale=fit_ortho(uv,d['top'],d['cut'],d['center_u'])
    xy=f(uv)
    g=cv2.medianBlur(render_gray(mesh.vertices,mesh.vertex_normals,mesh.faces,xy,z,photo.shape[:2]),5)
    src=detect((g[...,None]*[1.,.82,.7]).astype('uint8'))
    lm=detect(photo)
    if src is None or lm is None:
        warn(jd, "Точки лица не найдены. Сохранена исходная голова.")
        return
    from weights import ROOT, face
    folder=ROOT / "tddfa"
    data=dict(src=src,lm=lm,scale=scale,origin=f(np.zeros((1,2)))[0])
    if (folder/'face.npz').exists() and (folder/'mb.onnx').exists():
        face(folder)
        v,tri,ids=reconstruct(photo,lm,folder)
        log(f"3DDFA {v.shape} {v.min(0)} {v.max(0)}")
        trimesh.Trimesh(v,tri[:,::-1],process=False).export(out/'bfm.ply')
        data.update(bfm=v,ids=ids,tri=tri)
    np.savez(out/'fit.npz',**data)
    from .sculpt import sculpt
    sculpt(jd)


if __name__=='__main__': main()
