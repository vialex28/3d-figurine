"""Local, bounded face deformation. All distances in projected pixels until the final update."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .face_align import render_gray, landmarks


def match(source, target):
    # Remove global camera offset, scale and rotation from relative landmark depth.
    x, y = target - target.mean(0), source - source.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    a = x @ r
    return a * ((a*y).sum() / (a*a).sum()) + source.mean(0)


def fit(mesh, rgba, px, depth, scale):
    def detect(points, z):
        render = render_gray(mesh.vertices, mesh.vertex_normals, mesh.faces, points, z, rgba.shape[:2])
        g = cv2.medianBlur(render, 5)
        return landmarks((g[..., None] * [1., .82, .7]).astype('uint8'), xyz=True)

    photo = landmarks(rgba, xyz=True)
    src = detect(px, depth)
    if src is None or photo is None:
        return dict(applied=False, reason='Не найдены ориентиры на фото или модели.')
    width = np.linalg.norm(src[454] - src[234])
    if width < 80 or abs(photo[1,0] - photo[[234,454],0].mean()) > .2 * np.ptp(photo[:,0]):
        return dict(applied=False, reason='Нужен более крупный анфас.')
    target = match(src, photo)
    diff = target - src
    diff[:, 2] *= .45  # FaceMesh depth is only a weak prior.
    diff *= np.minimum(1., .035*width / np.maximum(np.linalg.norm(diff, axis=1), 1e-6))[:,None]
    # Smooth residual field on a small grid. Do not move neck, ears or back.
    h,w = rgba.shape[:2]
    yy,xx = np.mgrid[:h:3,:w:3]
    grid = np.stack([xx,yy],-1)
    hull = cv2.convexHull(np.int32(src[:,:2]/3))
    inside = cv2.fillConvexPoly(np.zeros(xx.shape,'uint8'), hull, 1)
    fade = np.clip(cv2.distanceTransform(inside, cv2.DIST_L2, 5)*3/(.14*width),0,1)
    dist, idx = cKDTree(src[:,:2]).query(grid, k=24)
    weights = np.exp(-.5*(dist/(.045*width))**2)
    field = (weights[...,None]*diff[idx]).sum(2)/np.maximum(weights.sum(2)[...,None],1.e-7)
    field *= fade[...,None]
    x,y = px.T
    ok = (x>=0)&(x<w)&(y>=0)&(y<h)
    # Smooth the interpolated displacement, never unsharp-mask a sparse
    # depth map: gaps between vertices can expose the back of the skull.
    field = cv2.GaussianBlur(field, (0,0), 1.6)
    # Narrow crease along the existing lid margins and mouth opening.
    # Width scales with the face, independent of the source photo resolution.
    lines = np.zeros((h,w), 'uint8')
    for ids in ([33,246,161,160,159,158,157,173,133],
                [362,398,384,385,386,387,388,466,263],
                [78,191,80,81,82,13,312,311,310,415,308]):
        cv2.polylines(lines, [np.rint(src[ids,:2]).astype('int32')], False, 1)
    distance = cv2.distanceTransform(1-lines, cv2.DIST_L2, 5)[::3,::3]
    ridge = .004*np.exp(-.5*(distance/(.022*width))**2)
    crease = .013*np.exp(-.5*(distance/(.009*width))**2)
    field[:,:,2] += width*(ridge-crease)*fade

    visible = np.clip((depth[ok]-depth.min()) / np.ptp(depth) * 4 - 2, 0, 1)

    delta = sample_field(field, px, ok, visible)
    v = mesh.vertices.copy()
    original = mesh.face_normals.copy()
    # On thin triangles even a smooth nonlinear warp can flip the short
    # altitude. Interpolate the displacement along the longest edge there.
    axes = np.array([1,-1,1])/scale
    def constrain(d):
        ids = np.arange(len(mesh.faces))
        for _ in range(12):
            tri = mesh.faces[ids]
            q = v[tri] + d[tri]*axes
            normal = np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
            bad = (np.einsum("ij,ij->i",normal,original[ids]) < .25*np.linalg.norm(normal,axis=1))
            if not bad.any():
                break
            tri = tri[bad]
            ed = v[tri[:,[1,2,0]]] - v[tri[:,[2,0,1]]]
            i = (ed*ed).sum(2).argmax(1)
            a,b,c = tri[np.arange(len(i))[:,None],(i[:,None]+np.arange(3))%3].T
            e = v[c]-v[b]
            t = ((v[a]-v[b])*e).sum(1)/np.maximum((e*e).sum(1),1.e-16)
            d[a] = d[b]+t[:,None]*(d[c]-d[b])
            ids = np.flatnonzero(np.isin(mesh.faces,a).any(1))
        return d
    def error(lm):
        return float(np.mean(np.linalg.norm((match(lm,photo)-lm)[:,:2],axis=1)))
    before = error(src)
    for strength in (.85,.45,.2):
        d = constrain(strength*delta)
        mesh.vertices = v + d*[1,-1,1]/scale
        bad = ((original*mesh.face_normals).sum(1)<.25) & (np.linalg.norm(original,axis=1)>.9)
        print("strength", strength, "invalid normals", bad.sum(), flush=True)
        if bad.any():
            continue
        final = detect(px+d[:,:2],depth+d[:,2])
        print("errors", before, None if final is None else error(final), flush=True)
        if final is not None and error(final) < before:
            return dict(applied=True, before_px=before, after_px=error(final), strength=strength,
                        max_shift_px=float(np.linalg.norm(d,axis=1).max()))
    mesh.vertices = v
    return dict(applied=False, before_px=before, reason='Нет улучшения или нарушены нормали сетки.')


def sample_field(field, px, ok, visible):
    # Bilinear sampling without the OpenCV remap limit on vertex count.
    from scipy.ndimage import map_coordinates
    delta = np.zeros((len(px),3))
    for i in range(3):
        delta[ok,i] = map_coordinates(field[:,:,i],px[ok,::-1].T/3,order=3)*visible
    return delta
