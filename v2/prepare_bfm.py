import numpy as np, pickle
from pathlib import Path
class Reader(pickle.Unpickler):
    def find_class(self,mod,name):
        return {("numpy","ndarray"):np.ndarray,("numpy","dtype"):np.dtype,
                ("numpy.core.multiarray","_reconstruct"):np._core.multiarray._reconstruct}[mod,name]
folder=Path("../models/tddfa")
items={}
for filename in ["bfm","stats"]:
    with (folder/(filename+".pkl")).open("rb") as fh:
        items.update(Reader(fh,encoding="latin1").load())
with (folder/"tri.pkl").open("rb") as fh: items["tri"]=Reader(fh,encoding="latin1").load()
print([(k,v.shape,v.dtype,v.min(),v.max()) for k,v in items.items()])
np.savez(folder/"face.npz",**items)
