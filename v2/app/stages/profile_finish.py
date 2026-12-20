"""Portrait-specific sculpt in the fitted head's Y-up, +Z-front coordinates."""
import numpy as np
from scipy import ndimage as nd


def ramp(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)


def ear_field(field,low,pitch):
    # Work in an X slab on either side. The upper helix inclines backwards,
    # the soft lobe tapers towards the cheek. Only one profile was available.
    X,Y,Z=[a+np.arange(n)*pitch for a,n in zip(low,field.shape)]
    sy=slice(*np.searchsorted(Y,[-.72,.60]))
    sz=slice(*np.searchsorted(Z,[-.61,.65]))
    y,z=Y[sy,None],Z[None,sz]
    def oval(cy,cz,ry,rz):
        return ((y-cy)/ry)**2+((z-cz)/rz)**2
    remove=oval(.126,-.181,.142,.127)
    w=np.maximum(ramp((2.0-remove)/.86),ramp((1.7-oval(-.006,.082,.23,.155))/.96))
    w=np.maximum(w,ramp((1.8-oval(-.365,-.077,.14,.132))/.95))
    w=np.maximum(w,ramp((1.7-oval(-.30,.194,.185,.17))/.99))
    w=nd.gaussian_filter(w,12)
    # Use the cleaner of the two sides as reference for cable remnants.
    profiles=[]
    for side in (-1,1):
        idx=np.where(X*side>0)[0][::side]
        slab=field[idx,sy,sz]
        k=len(idx)-1-(slab[::-1]>=.5).argmax(0)
        k=np.minimum(k,len(idx)-2)
        j,l=np.indices(k.shape)
        a=slab[k,j,l]
        b=slab[k+1,j,l]
        profiles.append(np.where(a>=.5,abs(X[idx[k]])+pitch*(a-.5)/np.maximum(a-b,.0001),0))
    ref=np.minimum(*profiles)*.78+np.maximum(*profiles)*.22
    ref=nd.gaussian_filter(ref,6)
    # Interpolate through the old generated ear using surrounding sections.
    hole=remove<1.26
    for _ in range(95):
        ref[hole]=nd.gaussian_filter(ref,2.3)[hole]
    ref=nd.gaussian_filter(ref,5)
    t=(y-.004)/.193
    u=(-z-.122-.046*t)/.135
    r=np.hypot(u/(1+.15*t+.048*np.sin(5*t)),t)
    # Profile of the outer rim, concha, tragus and the branching antihelix.
    def g(a,b,du,dt):
        return np.exp(-((u-a)/du)**2-((t-b)/dt)**2)
    def ridge(points,sigma):
        d=np.full(r.shape,10.)
        for (a,b),(c,e) in zip(points,points[1:]):
            q=np.clip(((u-a)*(c-a)+(t-b)*(e-b))/((c-a)**2+(e-b)**2),0,1)
            d=np.minimum(d,(u-a-q*(c-a))**2+(t-b-q*(e-b))**2)
        return np.exp(-d/sigma**2)
    relief=.031*np.exp(-((r-.83)/.143)**2)*ramp((u+.98)/.54)
    relief-=.032*g(-.18,-.09,.40,.30)+.019*g(.05,.45,.36,.21)
    relief+=.025*ridge([(-.22,-.48),(.19,-.37),(.38,-.12),(.33,.06),(.04,.21),(-.35,.31)],.125)
    relief+=.014*ridge([(.23,.14),(.38,.35),(.30,.55)],.112)
    relief+=.043*g(-.59,-.12,.20,.17)+.016*g(-.10,-.69,.40,.24)
    relief=nd.gaussian_filter(relief,1.05)
    base=.450+.057*u+.023*t-.018*ramp((-t-.22)/.59)
    thick=.058*np.sqrt(np.maximum(0,1-r*r))
    outer=base+thick+relief
    inner=base-thick-.080*ramp((.63-u)/1.10)-.042*ramp((-t-.16)/.6)
    inner=inner+(.043+.060*ramp((-t-.45)/.44))*ramp((r-.63)/.37)
    for side in (-1,1):
        ii=np.where(side*X>.23)[0]
        x=side*X[ii,None,None]
        skin=field[ii,sy,sz]
        original=profiles[(side+1)//2]
        # Keep a broad smooth transition around the retouched patch. A hard
        # iso-surface switch shows up under grazing light on the temples.
        target=nd.gaussian_filter(original*(1-w)+ref*w,5)
        mix=nd.gaussian_filter(ramp(w*2.2),7)
        contour=original*(1-mix)+target*mix
        weight=ramp(w*7)*ramp((ref-.255)/.075)
        skin+=weight*(ramp(.5+(contour-x)/.037)-skin)
        dist=np.minimum(np.minimum(outer-x,x-inner),(.985-r)*.135)
        pinna=nd.gaussian_filter(ramp(.5+dist/.012).astype('f'),1.65)
        field[ii,sy,sz]=skin+pinna*(1-skin)


def beard(v,src,scale,origin):
    # Continuous sideburn, cheek and chin mask. Short relief follows the jaw,
    # avoiding isolated tufts and the horizontal edge of a projected texture.
    x,y,z=v.T
    ax=np.abs(x)
    px=x*scale+origin[0]
    py=-y*scale+origin[1]
    span=src[263,0]-src[33,0]
    du=(px-src[13,0])/span
    dv=(py-src[13,1])/span
    rear=ramp((z+.006-.048*ramp((-y-.18)/.3))/.094)
    upper=.057-.44*ramp((z-.085)/.424)
    cheek=ramp((upper-y)/.125)*rear*ramp((ax-.12)/.13)
    moustache=ramp((dv+.264-.128*(np.abs(du)/.34)**1.8)/.050)*ramp((.391-np.abs(du))/.09)
    moustache*=ramp((z-.38)/.11)
    chin=ramp((dv-.072)/.11)*ramp((z-.13)/.25)
    mask=1-(1-cheek)*(1-moustache)*(1-chin)
    mask*=ramp((y+.665)/.094)*ramp((y+.372+.54*z)/.092)
    lips=(du/.305)**4+((dv-.003)/.103)**2
    mask*=ramp((lips-.62)/.95)
    mask*=1-.38*np.exp(-((dv-.147)/.066)**2-(du/.19)**4)
    # Soft uniform pile with restrained directional detail. All noise is
    # spatially continuous, including across the two cheek-to-chin transitions.
    rng=np.random.default_rng(45)
    grid=rng.standard_normal((146,78,140)).astype('f')
    pattern=nd.gaussian_filter(grid,(.62,1.08,.62))
    pattern/=pattern.std()
    coords=np.array([x*109+73,y*76+53,(z+.26)*109+19])
    texture=np.tanh(nd.map_coordinates(pattern,coords,order=1,mode='reflect')*.70)
    # Use a smooth outward direction so fine tessellation cannot amplify noise.
    direction=np.column_stack((x,.65*(y+.19),z-.052))
    direction/=np.maximum(.18,np.linalg.norm(direction,axis=1,keepdims=True))
    # Short, staggered shallow marks on the jaw. The growth follows
    # the curvature continuously instead of running across the cheeks.
    angle=np.arctan2(x,z+.085)
    grain=rng.standard_normal((115,510)).astype('f')
    grain=nd.gaussian_filter(grain,(.68,.64))
    grain/=grain.std()
    rows=(y-.08*np.cos(2*angle)-.53*z)*114+94
    cols=(angle+.19*y*np.sin(2*angle))*91+255
    strokes=np.tanh(nd.map_coordinates(grain,[rows,cols],order=3,mode='reflect'))
    lift=(.009+.0016*texture+.00115*strokes)*mask
    return v+direction*lift[:,None],mask
