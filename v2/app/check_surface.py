import sys
from pathlib import Path
import numpy as np
import pymeshlab as ml
for job in sys.argv[1:]:
    path=Path('/data/jobs')/job
    ms=ml.MeshSet()
    ms.load_new_mesh(str(path/'figure/figure.ply'))
    ms.compute_selection_by_self_intersections_per_face()
    mesh=ms.current_mesh()
    bad=mesh.face_selection_array()
    centers=mesh.vertex_matrix()[mesh.face_matrix()[bad]].mean(axis=1)
    print(job,'self-intersecting faces',bad.sum(),'y mm',np.unique(centers[:,1].astype(int),return_counts=True))
    if bad.any(): print(centers[:20].round(3))
