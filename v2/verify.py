from pathlib import Path
import os, sys, zipfile, json
import numpy as np
import trimesh

for name in sys.argv[1:]:
    job = Path(os.getenv('DATA_DIR', Path(__file__).parent / 'data')) / 'jobs' / name
    stats = json.loads((job/'figure/figure.json').read_text())
    file = job/'out/figure.3mf'
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        from xml.parsers import expat
        from array import array
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse import coo_matrix
        verts, faces = array('d'), array('i')
        def start(tag, attrs):
            if tag=='vertex':
                verts.extend(float(attrs[k]) for k in ('x','y','z'))
            elif tag=='triangle':
                faces.extend(int(attrs[k]) for k in ('v1','v2','v3'))
        parser = expat.ParserCreate()
        parser.StartElementHandler = start
        with z.open('3D/3dmodel.model') as f:
            parser.ParseFile(f)
    mesh = trimesh.Trimesh(np.asarray(verts).reshape(-1,3), np.asarray(faces).reshape(-1,3),process=False)
    edges = mesh.edges
    count = connected_components(coo_matrix((np.ones(len(edges)),edges.T),shape=(len(mesh.vertices),)*2),directed=False,return_labels=False)
    print(name,len(mesh.faces),mesh.extents,mesh.is_volume,count,'zero area',sum(mesh.area_faces==0))
    assert mesh.is_volume and count==1 and np.all(mesh.area_faces>0)
    assert len(mesh.faces)==stats['faces']
    assert np.allclose(mesh.extents, np.array(stats['size_mm'])[[0,2,1]],atol=.06)
