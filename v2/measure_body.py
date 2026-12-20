import trimesh,numpy as np
m=trimesh.load('data/jobs/true20/figure/figure.ply',process=False)
v=m.vertices
for h in [4,5,6,7,8,9,10,11,13,18,27,37,41,45,52,60,65,70,74,76,78,80,82,85,88,90,94,100,104,106,108,110,114,118,122,124,125,126,127,128,129,130,131]:
 a=v[abs(v[:,1]-h)<.22];a=a[a[:,0].argsort()]
 print(h,' '.join('%.1f:%.1f/%.1f:%.1f'%(*[f(b[:,0]) for f in [min,max]],min(b[:,2]),max(b[:,2])) for b in np.split(a,np.where(np.diff(a[:,0])>1)[0]+1) if len(b)>3))
print(np.percentile(m.edges_unique_length,[10,50,80,90,95,99]))
