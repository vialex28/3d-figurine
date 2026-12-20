"""Join open, oblique sections with a shared, tapered neck surface."""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from .parts import SKIN


def section(solid, origin, slope, sign):
    from .s5_assemble import from_manifold
    normal = np.array([0.,1.,slope])*sign
    normal /= np.linalg.norm(normal)
    offset = float(normal @ origin)
    clip = solid.trim_by_plane(normal,offset)
    if clip.is_empty():
        raise ValueError("empty cut")
    m = from_manifold(clip)
    v = np.asarray(m.vertices)
    cap = (abs(v@normal-offset)<1.e-7)[m.faces].all(1)
    f = np.asarray(m.faces)[~cap]
    # Extract oriented boundary cycles. Keep small satellite cuts capped.
    def edge_loop(faces):
        edges = faces[:,[0,1,1,2,2,0]].reshape(-1,2)
        key = edges.min(1)*len(v)+edges.max(1)
        _, idx, count = np.unique(key,return_index=True,return_counts=True)
        border = edges[idx[count==1]]
        nxt = dict(border)
        if len(nxt)!=len(border) or not nxt:
            raise ValueError("non-simple section")
        loops=[]
        while nxt:
            start = next(iter(nxt))
            ids=[start]
            while True:
                j=nxt.pop(ids[-1])
                if j==start: break
                ids.append(j)
            loops.append(np.asarray(ids))
        return loops
    loops = edge_loop(f)
    ring = max(loops,key=lambda ids: np.ptp(v[ids,0]))
    if len(loops)>1:
        # Retain caps of other components by flood-filling only the chosen cap.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tri = m.faces[cap]
        e = tri[:,[0,1,1,2]].reshape(-1,2)
        _, lab = connected_components(coo_matrix((np.ones(len(e)),e.T),shape=(len(v),len(v))), directed=False)
        f = np.vstack((f,tri[lab[tri[:,0]]!=lab[ring[0]]]))
    if sign==1: ring = ring[::-1]
    return v,f,ring,m.visual.vertex_colors,m.metadata['parts']


def sample(v, ids, center, count):
    # Use arc length rather than polar angle so folds under the jaw stay ordered.
    pts = v[ids][:,[0,2]]-center
    angle = np.arctan2(pts[:,1],pts[:,0])
    start = np.argmin(abs(angle)+np.maximum(-pts[:,0],0)*10)
    ids = np.roll(ids,-start)
    closed = np.r_[ids,ids[:1]]
    t = np.r_[0,np.cumsum(np.linalg.norm(np.diff(v[closed],axis=0),axis=1))]
    t /= t[-1]
    curve = np.column_stack([np.interp(np.arange(count)/count,t,a) for a in v[closed].T])
    return ids,t,curve


def zipper(a,ta,b,tb):
    i=j=0
    out=[]
    while i<len(a) or j<len(b):
        x,y = a[i%len(a)],b[j%len(b)]
        if j==len(b) or (i<len(a) and ta[i+1]<tb[j+1]):
            i+=1
            out.append([x,y,a[i%len(a)]])
        else:
            j+=1
            out.append([x,y,b[j%len(b)]])
    return out


def join(body,head,bi,chin,h):
    from .s5_assemble import to_manifold
    cx,cz = bi['nose_x'], bi['head_zc']
    hb = bi['head_top'] - bi['chin_y']
    base = bi['chin_y']-.201*hb
    # A low chin estimate can put the usual section through both shoulders.
    # Find the first narrow section, keeping clearance below the jaw.
    bv=np.asarray(body.vertices)
    level=bv[:,1]+.34*(bv[:,2]-cz)
    def span_at(y):
        band=bv[np.abs(level-y)<.009*h,0]
        return np.ptp(band) if len(band)>10 else np.inf
    adaptive=span_at(base)>1.18*h
    if adaptive:
        for y in np.linspace(base,bi['chin_y'],22):
            if .3*h < span_at(y) < .56*h:
                base=y
                break
        lift=max(0,base+.165*h-chin)
        head=head.copy()
        head.apply_translation([0,lift,0])
        chin+=lift
    if chin-base<.12*h:
        raise ValueError('short neck')
    center = np.array([cx,cz-.093*h])
    lo = section(to_manifold(body),[cx,base,cz],.34,-1)
    hi = section(to_manifold(head),[cx,chin+.014*h,cz],.30 if adaptive else .16,1)
    n,rows = 192,30
    a,ta,P = sample(lo[0],lo[2],center,n)
    b,tb,Q = sample(hi[0],hi[2],center,n)
    for curve in (P,Q):
        if not (.24*h<np.ptp(curve[:,0])<1.18*h):
            raise ValueError("section outside neck")
    # Parameterize the waist with the same winding as the lower boundary.
    angles = np.unwrap(np.arctan2(P[:,2]-center[1],P[:,0]-center[0]))
    theta = np.sign(angles[-1]-angles[0])*np.arange(n)*2*np.pi/n
    waist = np.column_stack((center[0]+.208*h*np.cos(theta),np.zeros(n),center[1]+.245*h*np.sin(theta)))
    blocks=[lo[0],hi[0]]
    faces=[lo[1],hi[1]+len(lo[0])]
    colors=[lo[3],hi[3]]
    parts=[lo[4],hi[4]]
    offset=len(lo[0])+len(hi[0])
    uniform = np.linspace(0,1,n+1)
    rings=[]
    for k in range(1,rows):
        t=k/rows
        w0=(1-t)**5
        w1=t**3
        p=P*w0+Q*w1+waist*(1-w0-w1)
        p[:,1]=(1-t)*P[:,1]+t*Q[:,1]
        rings.append(gaussian_filter1d(p,1.7,axis=0,mode='wrap'))
    skin = np.median(hi[3][hi[4]==SKIN],axis=0) if (hi[4]==SKIN).any() else [200,155,130,255]
    for row in rings:
        new = offset+np.arange(n)
        faces.append(zipper(a,ta,new,uniform))
        blocks.append(row)
        colors.append(np.tile(skin,(n,1)))
        parts.append(np.full(n,SKIN))
        offset+=n
        a,ta=new,uniform
    faces.append(zipper(a,ta,b+len(lo[0]),tb))
    v,f=np.vstack(blocks),np.vstack(faces)
    used,idx=np.unique(f,return_inverse=True)
    mesh=trimesh.Trimesh(v[used],idx.reshape(-1,3),process=False)
    mesh.visual.vertex_colors=np.vstack(colors)[used].astype('uint8')
    mesh.metadata['parts']=np.concatenate(parts)[used]
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("seam topology")
    # Fair both seams in the vertex graph. Limit diffusion to the cut
    # contours and bridge; avoid blurring the jaw, collar or face.
    from scipy.sparse import coo_matrix, diags
    from scipy.spatial import cKDTree
    x = mesh.vertices.copy()
    d0 = cKDTree(P).query(x)[0]/h
    d1 = cKDTree(Q).query(x)[0]/h
    w = np.maximum(np.clip(1-d0/.155,0,1), np.clip(1-d1/.084,0,1))
    w[used>=len(lo[0])+len(hi[0])] = 1
    sel = np.flatnonzero(w>0)
    e = mesh.edges
    e = e[w[e[:,0]]>0]
    A = coo_matrix((np.ones(len(e)),e.T),shape=(len(x),len(x))).tocsr()[sel]
    A = diags(1/np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(50):
        x[sel] += .6*w[sel,None]*(A@x-x[sel])
    # Smooth the remaining change of slope across different vertex densities.
    # Use area-weighted centroids on a physical grid rather than vertex counts.
    from scipy.ndimage import gaussian_filter, map_coordinates
    zone = np.flatnonzero((d1<.27) | (d0<.25))
    influence = np.clip((.15-d1)/.115,0,1)*np.clip((cz+.145*h-x[:,2])/(.13*h),0,1)
    influence = np.maximum(influence, .6*np.clip((.11-d0)/.09,0,1))
    influence *= influence*(3-2*influence)
    move = np.flatnonzero(influence>.001)
    weights = mesh.area_faces
    area = np.bincount(mesh.faces.ravel(),weights=np.repeat(weights,3))[zone]
    if adaptive:
        rear=np.clip((cz-x[:,2])/(.15*h),0,1)
        influence=np.maximum(influence,rear*np.clip((.19-np.minimum(d0,d1))/.10,0,1))
        move=np.flatnonzero(influence>.001)
    for _ in range(5 if adaptive else 3):
        grid = (x-x[zone].min(0))/(h*.0125)+2
        cell = np.rint(grid[zone]).astype(int)
        shape = tuple(cell.max(0)+3)
        ids = np.ravel_multi_index(cell.T,shape)
        def interp(weight):
            a = np.bincount(ids,weight,minlength=np.prod(shape)).reshape(shape)
            return map_coordinates(gaussian_filter(a,4.5 if adaptive else 2.95),grid[move].T,order=1)
        denom = interp(area)
        avg = np.column_stack([interp(area*q) for q in x[zone].T])/denom[:,None]
        x[move] += .7*influence[move,None]*(avg-x[move])
    mesh.vertices=x
    return mesh

def untangle(mesh):
    """Relax only triangles flagged by MeshLab and their two-ring neighborhood."""
    import pymeshlab as ml
    from scipy.sparse import coo_matrix, diags
    from .common import log
    x = np.array(mesh.vertices)
    f = np.asarray(mesh.faces)
    for attempt in range(5):
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(x, f))
        ms.compute_selection_by_self_intersections_per_face()
        bad = ms.current_mesh().face_selection_array()
        log(f"intersecting faces: {bad.sum()}")
        if not bad.any():
            mesh.vertices = x
            return mesh
        del ms
        mask = np.zeros(len(x),bool)
        mask[f[bad]] = True
        for _ in range(2+attempt):
            mask[f[mask[f].any(1)]] = True
        sel = np.flatnonzero(mask)
        edges = mesh.edges
        e = edges[mask[edges[:,0]]]
        a = coo_matrix((np.ones(len(e)),e.T),shape=(len(x),len(x))).tocsr()[sel]
        a = diags(1/np.asarray(a.sum(1)).ravel()) @ a
        for _ in range(30):
            x[sel] += .64*(a@x-x[sel])
    raise ValueError("self-intersections after local fairing")
