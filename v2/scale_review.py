from compare import *
a=cv2.imread('data/jobs/trim/prep/body.png',-1)
a[a[:,:,3]<100,:3]=26
panels=[cv2.resize(a[32:1124,10:410,:3],(280,764))]
for key in ['trim','scale112','scale106']:
 p=Path('data/jobs')/key/'figure/figure.ply'
 panels.append(cv2.cvtColor(render(p,792)[8:772,256:536],cv2.COLOR_GRAY2BGR))
for a,t in zip(panels,['Photo','124%','112%','106%']):
 a[:,:]=a
 cv2.putText(a,t,(12,35),0,.65,(225,225,225),1,cv2.LINE_AA)
cv2.imwrite('scale-review.png',np.hstack(panels))
