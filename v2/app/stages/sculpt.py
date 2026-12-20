"""Ray intersections in a regular orthographic grid, in XYZ order."""
import numpy as np
import cv2
import trimesh
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from .common import log,load_json,save_json
from .portrait import match


def hits(v,faces,shape):
    for start in range(0,len(faces),8192):
        f=faces[start:start+8192]
        tri=v[f,:2]
        lo=np.ceil(tri.min(1)).astype(int).clip(0,np.array(shape)-1)
        hi=np.floor(tri.max(1)).astype(int).clip(0,np.array(shape)-1)
        nx,ny=np.maximum(hi-lo+1,0).T
        num=nx*ny
        i=np.repeat(np.arange(len(f)),num)
        offset=np.arange(len(i))-(np.cumsum(num)-num)[i]
        x,y=lo[i,0]+offset%nx[i],lo[i,1]+offset//nx[i]
        a,b,c=tri[i].transpose(1,0,2)
        dx,dy=x-a[:,0],y-a[:,1]
        u,r=(b-a).T
        j,k=(c-a).T
        det=u*k-r*j
        det[det==0]=np.nan
        l,m=(dx*k-dy*j)/det,(dy*u-dx*r)/det
        ok=(l>=0)&(m>=0)&(l+m<=1)
        z=(np.column_stack((1-l-m,l,m))[ok]*v[f[i[ok]],2]).sum(1)
        yield x[ok],y[ok],z,np.sign(det[ok]).astype('int8')


def remesh(m,scale,origin,lm,finish=False,profile=False,smooth_back=False,natural=False):
    from skimage.measure import marching_cubes
    pitch=m.extents[1]/400
    low=m.bounds[0]-pitch*10.371
    shape=np.ceil(m.extents/pitch+22).astype(int)
    if profile:
        low[0]-=24*pitch
        shape[0]+=48
    vol=np.zeros(shape,'f')
    for x,y,z,sign in hits((m.vertices-low)/pitch,m.faces,shape[:2]):
        iz=z.astype(int)
        np.add.at(vol,(x,y,iz),sign*(1-z+iz))
        np.add.at(vol,(x,y,iz+1),sign*(z-iz))
    np.cumsum(vol,axis=2,out=vol)
    mask=np.clip(np.abs(vol),0,1)
    del vol
    # Preserve the centre of the face. Smooth beard and hair volumetrically,
    # so thin spikes actually disappear rather than collapsing into slivers.
    X=origin[0]+(low[0]+np.arange(shape[0])*pitch)*scale
    Y=origin[1]-(low[1]+np.arange(shape[1])*pitch)*scale
    eye=lm[[33,263],1].mean()
    span=lm[263,0]-lm[33,0]
    u=(X[:,None]-lm[1,0])/span
    t=(Y[None,:]-eye)/span
    hair=np.clip((-t-.49)/.23,0,1)
    if finish:
        # Avoid a straight ledge across the temple at the border of two
        # smoothing radii. Vary the blend with the observed hairline.
        hair=nd.gaussian_filter1d(np.clip((-t-.56+.28*u*u)/.32,0,1),12,axis=1)
        hair=hair*hair*(3-2*hair)
    beard=np.clip((t-.56+np.abs(u)*.36)/.22,0,1)
    beard*=1-.97*np.exp(-((u/.36)**4+((t-(lm[13,1]-eye)/span)/.14)**4))
    field=nd.gaussian_filter(mask,1.65,output=np.float32)
    for w,s,bias in [(hair,7.2 if finish else 4.9,.064),(beard,5.0,.015)]:
        region=np.flatnonzero(w.max(0)>.001)
        if not len(region): continue
        sl=slice(max(0,region.min()-24),region.max()+25)
        smooth=nd.gaussian_filter(mask[:,sl],s,output=np.float32)
        field[:,sl]+=w[:,sl,None]*(smooth+bias-field[:,sl])
    if smooth_back:
        # Subdue thin, projecting strands on the occiput. Keep the ears clear.
        z=low[2]+np.arange(shape[2])*pitch
        end=np.searchsorted(z,-.24)
        w=np.clip((-z[:end]-.33)/.18,0,1)*np.clip((.36-t[:,:,None])/.30,0,1)
        rear=field[:,:,:end]
        rear+=w*(nd.gaussian_filter(rear,6.0)+.035-rear)
    if natural:
        # Remove overhangs at the lip seam before sculpting the closed mouth.
        lip=np.exp(-((X[:,None]-lm[13,0])/(.39*span))**6-((Y[None,:]-lm[13,1])/(.18*span))**6)
        brow=np.exp(-(u/.65)**6-((t+.21)/.155)**4)
        for weight,sigma in [(lip,7.0),(brow,5.1)]:
            i=np.flatnonzero(weight.max(0)>.001)
            sl=slice(max(0,i.min()-25),i.max()+26)
            front=field[:,sl,shape[2]//2:]
            front+=weight[:,sl,None]*(nd.gaussian_filter(front,sigma)+.023-front)
    if profile:
        from .profile_finish import ear_field
        ear_field(field,low,pitch)
    v,f,_,_=marching_cubes(field,.5,allow_degenerate=False)
    mesh=trimesh.Trimesh(v*pitch+low,f,process=False)
    if mesh.volume<0: mesh.invert()
    return mesh


def sculpt(jd):
    out=jd/'head'
    options=load_json(jd/'params.json')
    natural=options.get("natural_portrait",False)
    finish=options.get('face_finish',False)
    profile=options.get('profile_detail',False)
    # The replacement pinnae were fitted to a single-view head with earbuds.
    replace_ears=profile and options.get('head_model','single')=='single'
    a=np.load(out/'fit.npz')
    src,lm,scale,origin=[a[k] for k in ('src','lm','scale','origin')]
    target=match(src,lm)
    raw=trimesh.load(out/'head.ply',process=False)
    m=remesh(raw,scale,origin,src,finish,replace_ears,profile and not replace_ears,natural)
    log(f"volume {len(m.faces)} closed={m.is_watertight}")
    xy=m.vertices[:,:2]*[scale,-scale]+origin
    z=m.vertices[:,2]*scale
    wh=np.array([int(max(xy[:,0].max(),lm[:,0].max()))+12,int(xy[:,1].max())+12])
    Y,X=np.mgrid[:wh[1],:wh[0]]
    eyes=src[[33,263],:2].mean(0)
    span=src[263,0]-src[33,0]
    x=(X-eyes[0])/span
    y=(Y-eyes[1])/span
    def depth(v,f):
        d=np.full(X.shape,-1e5)
        for i,j,k,_ in hits(v,f,wh): np.maximum.at(d,(j,i),k)
        return d
    old=depth(np.column_stack((xy,z)),m.faces)
    delta=np.zeros_like(old)
    if 'bfm' in a:
        V=a['bfm'].astype(float)
        I=a['ids'][[36,39,42,45,30,48,54,8]]
        corr=[33,133,362,263,1,61,291,152]
        goal=(src[corr,:2]+target[corr,:2])/2
        A=np.linalg.lstsq(np.c_[V[I,:2],np.ones(len(I))],goal,rcond=None)[0]
        bxy=np.c_[V[:,:2],np.ones(len(V))]@A
        bz=V[:,2]*np.sqrt(abs(np.linalg.det(A[:2])))
        shape=depth(np.c_[bxy,bz],a['tri'])
        use=(shape>-1e4)&(old>-1e4)&(abs(x)<.61)&(y>-.49)&(y<1.15)
        rel=shape-old
        bias=np.median(rel[use])
        diff=np.clip(rel-bias,-span*.10,span*.10)
        diff[~use]=0
        blend=np.clip(nd.distance_transform_edt(use)/(.12*span),0,1)
        # Respect the donor's beard and lips, use the fitted cheek and nose relief.
        soft=nd.gaussian_filter(blend,span*.045)
        delta+=.36*soft*nd.gaussian_filter(diff,4)*np.clip((.73-y)/.26,0,1)*np.clip((y+.44)/.31,0,1)
        log(f"3DDFA {use.sum()} pixels, depth offset {bias:.2f}")
    if finish:
        # Relax the hard brow ridge and the overhang at the hairline.
        valid=old>-1e4
        for cy,sy,radius,amount in [(-.225,.125,.090,.70),(-.96,.24,.095,.34)]:
            blurred=nd.gaussian_filter(np.where(valid,old,0),span*radius)
            blurred/=np.maximum(nd.gaussian_filter(valid.astype(float),span*radius),.01)
            fade=np.exp(-((y-cy)/sy)**2-(x/.61)**6)
            delta+=amount*fade*np.where(valid,np.clip(blurred-old,-14,14),0)
    if natural:
        # Soften the generated furrow and the original, uneven eye sockets.
        valid=old>-1e4
        def smooth_depth(radius):
            return nd.gaussian_filter(np.where(valid,old,0),radius)/np.maximum(nd.gaussian_filter(valid.astype(float),radius),.01)
        fade=np.exp(-((y+.155)/.225)**4-(x/.61)**6)
        delta+=.56*fade*np.clip(smooth_depth(.055*span)-old-delta,-18,18)
    if natural: base_depth=delta.copy()
    for ids,iris in [([33,160,158,133,153,144],468),([362,385,387,263,373,380],473)]:
        pts=.55*src[ids,:2]+.45*target[ids,:2]
        if natural: pts=target[ids,:2]
        left,right=pts[0],pts[3]
        width=np.linalg.norm(right-left)
        vec=(right-left)/width
        c=(left+right)/2
        u=((X-c[0])*vec[0]+(Y-c[1])*vec[1])/width
        t=(-(X-c[0])*vec[1]+(Y-c[1])*vec[0])/width
        arc=np.clip(1-4*u*u,0,1)**.75
        upper=-.155*arc
        lower=.102*arc
        if finish:
            top,bot=(159,145) if iris==468 else (386,374)
            axis=lm[ids[3],:2]-lm[ids[0],:2]
            vertical=np.array([-axis[1],axis[0]])/(axis@axis)
            mid=lm[[ids[0],ids[3]],:2].mean(0)
            upper=np.clip((lm[top,:2]-mid)@vertical,-.21,-.09)*arc
            lower=np.clip((lm[bot,:2]-mid)@vertical,.065,.16)*arc
        border=np.minimum(t-upper,lower-t)
        side=np.clip((.56-abs(u))/.12,0,1)
        # Round the eye, cut lid margins, retain an upper fold.
        inside=np.clip(.5+border/.045,0,1)*side
        smooth=nd.gaussian_filter(np.maximum(old,0),width*.13)
        change=(smooth-old)*.74+width*(.06*arc-.36*t*t)
        delta+=inside*(np.clip(change,-.085*width,.09*width)-.35*delta)
        delta+=width*side*(.038*np.exp(-((t-upper+.052)/.054)**2)
              -.031*np.exp(-((t-upper)/.027)**2)-.014*np.exp(-((t-lower)/.032)**2)
              -.021*np.exp(-((t-upper+.123)/.033)**2))
        gaze=target[iris,:2]-target[[ids[0],ids[3]],:2].mean(0)
        pupil=c+np.clip(gaze/width,[-.09,-.075],[.09,.035])*width
        rr=np.hypot(X-pupil[0],Y-pupil[1])/width
        delta-=inside*width*(.026*np.exp(-((rr-.163)/.029)**2)+.067*np.exp(-(rr/.081)**4))
        if finish:
            delta+=width*side*(.008*np.exp(-((t-upper+.066)/.055)**2)
                    -.015*np.exp(-((t-upper)/.032)**2)
                    +.006*np.exp(-((t-lower)/.035)**2))
            delta-=width*inside*.033*np.exp(-(rr/.098)**4)
    if natural: delta=base_depth+.66*(delta-base_depth)
    # Transfer only the low-frequency outline of short facial hair.
    from .face_align import fit_warp
    labels=cv2.imread(str(jd/'prep/parts_front.png'),0)
    if labels is not None:
        warp,_=fit_warp(src[:468,:2],lm[:468,:2],span*.22)
        # Evaluate the landmark warp on a coarse grid to bound memory use.
        grid=np.stack((X,Y),2)[::5,::5]
        loc=warp(grid.reshape(-1,2)).reshape(grid.shape).astype('f')
        loc=cv2.remap(loc,X.astype('f')/5,Y.astype('f')/5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        hairmask=cv2.remap((labels==3).astype('f'),loc,None,cv2.INTER_LINEAR)
        hairs=hairmask*(Y>src[2,1]-span*.025)
        hairs=cv2.morphologyEx(hairs,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
        mouth=src[13,:2]
        lip=np.exp(-((X-mouth[0])/(span*.27))**6-((Y-mouth[1])/(span*.096))**4)
        hairs=nd.gaussian_filter(hairs,span*.027)*(1-lip)
        rng=np.random.default_rng(19)
        grain=nd.gaussian_filter(rng.standard_normal(X.shape),(2.4,1.1))
        grain=np.clip(grain/grain.std(),-2,2)
        if not profile:
            delta+=span*hairs*(.029+.00185*grain)
        else:
            delta+=span*hairs*(.016+.0008*grain)
        brow=hairmask*(y<-.105)*(y>-.42)
        delta+=span*nd.gaussian_filter(brow,4)*((.009 if natural else .019)+.0015*grain)
    if natural:
        # Follow the photographed closed lip line, removing ridges in the moustache.
        line=target[[61,78,191,80,81,82,13,312,311,310,415,308,291],:2]
        line=line[line[:,0].argsort()]
        u=(X-line[:,0].mean())/(.5*np.ptp(line[:,0]))
        d=(Y-np.interp(X,line[:,0],line[:,1]))/span
        taper=np.exp(-(u/.92)**6)
        region=np.exp(-(u/1.33)**6-((d+.038)/.209)**6)
        bow=.009*np.exp(-((np.abs(u)-.24)/.15)**2)
        relief=.011*np.exp(-((d+.021+bow)/.025)**2)+.016*np.exp(-((d-.029)/.029)**2)
        relief-=.015*np.exp(-(d/.013)**2)+.005*np.exp(-((d-.067)/.028)**2)
        relief+=.019*np.exp(-((d+.086-.05*u*u)/.044)**2)
        delta+=region*(.98*np.clip(smooth_depth(span*.102)-old-delta,-36,36)+span*taper*relief)
    delta=nd.gaussian_filter(delta,1.18)
    w=np.clip((z-z.min())/np.ptp(z)*5-2.8,0,1)
    shift=nd.map_coordinates(delta,xy[:,::-1].T,order=1)*w
    v=m.vertices.copy()
    # Shallow, swept grooves. Fade them towards the temples and hairline.
    if labels is not None:
        hair=cv2.remap((labels==2).astype('f'),loc,None,cv2.INTER_LINEAR)
        hair=nd.gaussian_filter(hair,span*.027)
        alpha=nd.map_coordinates(hair,xy[:,::-1].T,order=1)
        u=(xy[:,0]-eyes[0])/span
        t=(eyes[1]-xy[:,1])/span
        q=(z-z.min())/np.ptp(z)
        crown=np.clip((t-.87)/.24,0,1)
        mask=np.maximum(alpha*np.clip((t-.22)/.35,0,1),crown)
        # Arc tangent to the top of the skull. Shorter grooves on the sides.
        ang=np.arctan2(np.maximum(t-.19,.12),1.45*(q-.51))
        phase=ang+.31*u-.25*u*u+.045*np.sin(6*u+ang*3)+.027*np.sin(13*ang+u*2)
        grooves=.46*np.cos(34*phase)+.34*np.cos(63*phase+4*u)+.2*np.sin(112*phase+6*u)
        mask*=np.clip((q-.26)/.31,0,1)
        direction=np.column_stack((u,t-.18,1.55*(q-.49)))
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),.4)
        v += (span/scale*.008*mask*grooves)[:,None]*direction
    v[:,2]+=shift/scale
    if natural:
        dx=(xy[:,0]-eyes[0])/span
        dy=(xy[:,1]-eyes[1])/span
        front=np.clip((z-z.min())/np.ptp(z)*4-2,0,1)
        v[:,1]-=span/scale*.103*np.maximum(-dy-.22,0)**1.25
        v[:,1]+=span/scale*.052*np.exp(-((dy+.20)/.19)**2-(dx/.32)**4)*front
        v[:,0]+=span/scale*front*dx*(.05*np.exp(-((dy-.73)/.43)**2)+.084*np.exp(-((dy-.46)/.16)**2-(dx/.23)**4))
    if finish and not natural:
        # Spread the eye sockets slightly and restore the vertical proportions
        # between nose, lip seam and chin, without moving the back of the skull.
        dx=(xy[:,0]-eyes[0])/span
        dy=(xy[:,1]-eyes[1])/span
        front=np.clip((z-z.min())/np.ptp(z)*4-2,0,1)
        eye_band=np.exp(-(dy/.35)**2-(dx/.62)**4)
        mouth_band=np.exp(-((dy-.80)/.23)**2-(dx/.46)**4)
        nose_band=np.exp(-((dy-.48)/.14)**2-(dx/.27)**4)
        v[:,0]+=span/scale*front*dx*(.025*eye_band+.079*mouth_band+.132*nose_band)
        v[:,1]-=span/scale*front*(.056*mouth_band-.015*nose_band)
        # Bring the high crown closer to the observed hairline without
        # shortening the section between eyes and jaw.
        v[:,1]-=span/scale*.108*np.maximum(-dy-.18,0)**1.25
        v[:,0]*=1+.042*np.exp(-((dy-.2)/.89)**4)
    if profile:
        from .profile_finish import beard
        v,beard_mask=beard(v,src,scale,origin)
    m.vertices=v
    if not m.is_volume: raise ValueError("Invalid remeshed head")
    from .neck import untangle
    untangle(m)
    idx=cKDTree(raw.vertices).query(m.vertices)[1]
    m.visual.vertex_colors=raw.visual.vertex_colors[idx]
    m.export(out/'detail.ply')
    parts=np.load(out/'head_parts.npy')[idx]
    if profile:
        from .parts import SKIN,BEARD
        if replace_ears:
            parts[(np.abs(v[:,0])>.484)&(v[:,1]<.216)&(v[:,1]>-.21)&(v[:,2]<.025)]=SKIN
        parts[beard_mask>.5]=BEARD
    np.save(out/'detail_parts.npy',parts)
    save_json(out/'details.json',dict(bfm='bfm' in a,faces=len(m.faces),closed=bool(m.is_watertight)))
    log("sculpt OK")
