"""Relief for the dec20 kit, in mm at 150 mm model height, Y up."""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, map_coordinates


def ramp(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)


def band(x,r,edge=.18):
    return ramp(.5+(r-np.abs(x))/edge)


def bump(x,r):
    return np.exp(-np.minimum((x/r)**2,40))


def polygon(x,y,pts):
    inside=np.zeros(len(x),bool)
    dist=np.full(len(x),1.e5)
    for (a,b),(c,d) in zip(pts,pts[1:]+pts[:1]):
        t=np.clip(((x-a)*(c-a)+(y-b)*(d-b))/((c-a)**2+(d-b)**2),0,1)
        dist=np.minimum(dist,(x-a-t*(c-a))**2+(y-b-t*(d-b))**2)
        if d!=b:
            inside^=((y>b)!=(y>d)) & (x<a+(y-b)*(c-a)/(d-b))
    return np.sqrt(dist)*np.where(inside,1,-1)


def nine(x,y):
    outer=[(-4,6),(-2.6,7.4),(2.6,7.4),(4,6),(4,-6),(2.6,-7.4),(-2.6,-7.4),
           (-4,-6),(-4,-4),(-1.25,-4),(-1.25,-4.8),(1.25,-4.8),(1.25,-1.45),(-2.6,-1.45),(-4,-.05)]
    d=np.minimum(polygon(x,y,outer),np.maximum(abs(x)-1.25,abs(y-2.95)-1.85))
    return .46*ramp((d+.16)/.32)+.17*bump(d-.33,.17)


def refine(m,scale):
    # Split long edges only around the garment and footwear; stitch adjacent
    # triangles sharing one or two split edges without introducing T junctions.
    v=np.asarray(m.vertices)
    f=np.asarray(m.faces)
    x,y,z=v.T/scale
    a=abs(x)
    sel=((y>60)&(y<129))|((y>3)&(y<13))|((y>12)&(y<61)&(a>11)&(a<18))
    active=sel[f].any(1)
    tri=f[active]
    edges=tri[:,[0,1,1,2,2,0]].reshape(-1,2)
    edges.sort(1)
    e,inv=np.unique(edges,axis=0,return_inverse=True)
    split=sel[e].any(1)&(np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)>.218*scale)
    e=e[split]
    mid=np.full(len(split),-1)
    mid[split]=np.arange(len(e))+len(v)
    ids=mid[inv.reshape(-1,3)]
    code=(ids>=0)@np.array([1,2,4])
    blocks=[f[~active],tri[code==0]]
    for k in range(1,8):
        row=code==k
        shift={1:0,2:1,4:2,3:0,6:1,5:2,7:0}[k]
        i,j,l=np.roll(tri[row],-shift,axis=1).T
        p,q,r=np.roll(ids[row],-shift,axis=1).T
        if k==7: faces=[(i,p,r),(j,q,p),(l,r,q),(p,q,r)]
        elif k in (3,6,5): faces=[(i,p,l),(p,q,l),(p,j,q)]
        else: faces=[(i,p,l),(p,j,l)]
        blocks.extend(np.column_stack(t) for t in faces)
    return np.vstack([v,v[e].mean(1)]),np.vstack(blocks),e


def kit(m,height=150):
    scale=height/150.
    v,f,e=refine(m,scale)
    obj=trimesh.Trimesh(v,f,process=False)
    xyz=v/scale
    chosen=np.flatnonzero((xyz[:,1]>3.02)&(xyz[:,1]<129.85))
    x,y,z=xyz[chosen].T
    a=abs(x)
    # Sample a continuous area-weighted normal field. The source has many
    # tiny edges where graph averaging would tilt adjacent vertices apart.
    grid=(xyz[chosen]-xyz[chosen].min(0))/.50+4
    dim=tuple(np.ceil(grid.max(0)).astype(int)+5)
    idx=np.ravel_multi_index(np.rint(grid).astype(int).T,dim)
    area=obj.area_faces
    def smooth(values):
        total=np.bincount(f.ravel(),weights=np.repeat(values,3),minlength=len(v))[chosen]
        field=np.bincount(idx,weights=total,minlength=np.prod(dim)).reshape(dim)
        return map_coordinates(gaussian_filter(field,1.32),grid.T,order=1)
    n=np.column_stack([smooth(area*c) for c in obj.face_normals.T])/np.maximum(smooth(area)[:,None],1.e-8)
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],.35)
    nx,ny,nz=n.T
    h=np.zeros(len(x))
    # Embroidered numbers on both faces of the jersey.
    front=ramp((z-2)/3)
    rear=ramp((-z-5)/3)
    for side,mask,cx,cy,s in [(1,front,.25,101,1),(-1,rear,.25,102,1.60)]:
        ok=(mask>0)&(a<8)&(abs(y-cy)<13)
        h[ok]+=mask[ok]*nine((x[ok]-cx)*side/s,(y[ok]-cy)/s)
    # Ribbed neck binding and curved raglan seams.
    u=abs(x-.68)
    t=y-123.6-.048*u*u-.49*np.clip(2-z,0,7)
    collar=ramp((9-u)/1.8)*ramp((129.7-y)/1.1)
    h+=collar*(.34*band(t,.84,.34)+.13*bump(t+.66,.18)+.14*bump(t-.65,.19))
    seam=u-(6.15+.99*(125.5-y)-.023*(125.5-y)**2)
    rag=ramp((y-107)/4)*ramp((126.4-y)/1.4)*ramp((abs(z+4)-1.8)/2)
    h+=rag*(.35*band(seam,.54,.35)+.12*bump(seam-1.04,.22))
    # Sleeves, bottom binding, narrow parallel topstitch.
    cuff=y-106.3-.22*(a-19)-.9*(x>0)
    sleeve=ramp((a-13.7)/2)*ramp((4-z)/3)
    h+=sleeve*(.32*band(cuff,1.05,.42)+.15*bump(cuff-.82,.19)+.14*bump(cuff+.82,.19))
    hem=y-78.9-.008*x*x-.43*np.sin(.34*x)
    torso=ramp((18.2-a)/1.4)
    h+=torso*(.27*band(hem,.77,.44)+.135*bump(hem-.53,.21)-.11*bump(hem+1.0,.33))
    # Sports emblem, five toes and a tapered footprint.
    px=x+6.6
    py=y-114.3
    h+=.39*front*ramp((1-np.hypot((px+.16*py)/(.91+.22*np.clip(py,-1,1)),py/1.65))/.3)
    for i in range(5):
        h+=.38*front*band(np.hypot(px-.72+i*.58,py-2.30+.074*i*i),.35-.027*i,.21)
    # Small shield with inset chevrons.
    ok=(x>4)&(x<11)&(y>110)&(y<119)&(z>3)
    xx=x[ok]-7.3
    yy=y[ok]-114.6
    sd=polygon(xx,yy,[(-2,2.35),(2,2.35),(1.78,-.86),(0,-2.48),(-1.78,-.86)])
    h[ok]+=.19*ramp((sd+.11)/.25)+.24*bump(sd-.18,.235)+.23*band(xx,1.13)*sum(band(yy-.47*abs(xx)-p,.24) for p in [-.86,.30])
    # Fabric tension under the arms and above the waistband.
    for sign in [-1,1]:
        xx=x*sign
        for cy,slope,curv,length,c in [(83,.68,.036,6,10),(88,.92,-.04,5,12),(94,-.82,.038,4,12),(108,-.7,.014,4.8,11),(114,-1.18,.03,4,12)]:
            d=y-cy-sign*.85-slope*(xx-c)-curv*(xx-c)**2
            h+=bump(xx-c,length)*(.75*front+.52*rear)*(.34*bump(d,.67)-.18*bump(d-1.0,.56))*torso
    # Fitted watch strap and raised bezel on the left wrist.
    strap=y-80.35-.12*(x-22)+.22*(z+3)
    arm=ramp((x-18.1)/1.18)
    tangent=(x-22.25)*.74-(z+2.93)*.67+.24*(y-80.35)
    dial=np.hypot(tangent,strap)
    face=ramp((nx+nz-.32)/.56)
    h+=arm*(.43*band(strap,1.34,.36)+.12*band(abs(strap)-1.04,.16,.18))*(1-face*band(dial,2.0,.45))
    h+=arm*face*(.98*band(dial,2.15,.42)+.24*bump(dial-1.78,.22))
    # Shallow finger separations fade to knuckles, leaving the thumbs free.
    right=(x>0).astype(float)
    tip=y-62-1.65*right
    hand=ramp((a-19.35)/1.6)*ramp((8.9-tip)/2.5)*ramp((tip+.7)/1.3)
    finger=z+right*3.0-2.95+.115*tip-.17*(a-22)
    for j in (-1,0,1):
        h-=hand*.39*bump(finger-j*(2.22-.045*tip),.32)
    for j in (-1.5,-.5,.5,1.5):
        h+=hand*(.13+.17*bump(tip-5.95,.95))*bump(finger-2.02*j,.7)
    # Joggers: side welt, slash pockets, knee folds, ankle cuffs.
    leg=ramp((77.3-y)/1.6)*ramp((y-11.5)/2)*ramp((18-a)/1.4)
    side=leg*ramp((a-9)/3)*ramp((nx*np.sign(x)-.2)/.45)
    outer=z-np.interp(y,[10,25,41,55,70,77],[-5.7,-4.3,-.5,.1,.2,.4])
    h+=side*(.24*band(outer,.53,.36)+.14*bump(outer-1.05,.235))
    pocket=a-(11.7+.37*(75-y))
    h+=leg*ramp((z-1)/3)*ramp((y-63)/1.6)*ramp((76-y)/1.3)*(.34*band(pocket,.56,.38)-.18*bump(pocket+.78,.3))
    for mid,angle,width in [(15,.38,4),(18,-.56,4),(37,-.48,5),(41,.52,4),(45,-.42,3),(63,-1,4)]:
        d=y-mid-angle*(a-10)-1.5*np.sign(x)-.05*(a-10)**2
        d+=.34*np.sin(.65*a+mid)*np.sign(x)
        h+=leg*bump(a-10-1.35*np.sin(mid),width)*(.29*bump(d,.95)-.16*bump(d-1.05,.68))*(.48+.52*abs(nz))
    ankle=y-11.75-.08*z
    h+=.25*band(ankle,.88,.34)+.12*band(abs(ankle)-.64,.16,.21)
    # Sole lip, vamp and laces on the two turned-out shoes.
    along=z+.85*np.sign(x)
    across=a-9.45-.28*z
    sole=y-4.28-.003*(z+2)**2
    h+=ramp((y-3.05)/.47)*(.35*band(sole,.5,.32)-.12*bump(sole-.77,.22))
    shoe=ramp((10.65-y)/1.25)*ramp((y-5)/.7)
    h+=shoe*(.25*bump(along-9.0+.13*across**2,.34)+.21*band(abs(across)-2.26,.25)*ramp((along-1)/2)*ramp((9-along)/2))
    for i in range(4):
        h+=shoe*ramp((ny-.08)/.35)*band(across,2.28,.55)*.33*band(along-2.54-1.52*i-.21*(-1)**i*across,.26,.24)
    v[chosen]+=n*(scale*h[:,None])
    obj.vertices=v
    col=m.visual.vertex_colors
    obj.visual.vertex_colors=np.vstack([col,col[e[:,0]]])
    if 'parts' in m.metadata:
        parts=m.metadata['parts']
        obj.metadata['parts']=np.r_[parts,parts[e[:,0]]]
    return obj
