"""Prepare optional 3DDFA_V2 assets from a pinned upstream revision."""
import hashlib
import os
import pickle
import runpy
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

REV = "1b6c67601abffc1e9f248b291708aef0e43b55ae"
FILES = {
    "configs/bfm_noneck_v3.pkl": "89ac96480eddc331120f2c8401737c55a5fcc97b10f8a64574e63976c3d246ca",
    "configs/param_mean_std_62d_120x120.pkl": "090d7150f77cb66c29ddae21e4508fbde59123dcd1dea7facc24a7ed06d1c795",
    "configs/tri.pkl": "0562a594d8369f7d1c86306522ff76fd3a2c81cf90ba9443893c1191ad0abbb8",
    "models/mobilenet_v1.py": "b05dcb4349b2be5b0e9cb479a6c8baf7e8626f4f8aca3386aafbeeef40354cbb",
    "weights/mb1_120x120.pth": "a45a946c6e9b16f8d3cf2e69376da9560a7cf9afae671bebceb7e437a405ea79",
}


class Reader(pickle.Unpickler):
    def find_class(self, mod, name):
        return {("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
                ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct}[mod, name]


def main():
    target = Path(os.environ.get("MODELS_DIR", "/models")) / "tddfa"
    target.mkdir(parents=True, exist_ok=True)
    outputs = ["face.npz", "mb.onnx"]
    if all((target / name).exists() for name in outputs):
        from weights import face
        face(target)
        print("3DDFA already installed")
        return
    if any((target / name).exists() for name in outputs):
        raise SystemExit("Incomplete 3DDFA installation. Move the existing file aside first.")
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        folder = Path(tmp)
        items = {}
        for name, expected in FILES.items():
            print("Downloading", name)
            url = f"https://raw.githubusercontent.com/cleardusk/3DDFA_V2/{REV}/{name}"
            path = folder / Path(name).name
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            path.write_bytes(data)
            if name.endswith(".pkl"):
                with path.open("rb") as stream:
                    obj = Reader(stream, encoding="latin1").load()
                items.update({"tri": obj} if name.endswith("tri.pkl") else obj)
        np.savez(folder / "face.npz", **items)
        model = runpy.run_path(str(folder / "mobilenet_v1.py"))["mobilenet"](num_classes=62)
        weights = torch.load(folder / "mb1_120x120.pth", map_location="cpu", weights_only=True)["state_dict"]
        state = {k.removeprefix("module.").replace("fc_param.", "fc."): v for k, v in weights.items()}
        model.load_state_dict({k: v for k, v in state.items() if k in model.state_dict()})
        model.eval()
        sample = torch.zeros(1, 3, 120, 120)
        torch.onnx.export(model, sample, str(folder / "mb.onnx"), input_names=["input"], output_names=["output"])
        session = ort.InferenceSession(str(folder / "mb.onnx"), providers=["CPUExecutionProvider"])
        np.testing.assert_allclose(session.run(None, {"input": sample.numpy()})[0],
                                   model(sample).detach().numpy(), atol=1e-4, rtol=1e-4)
        from weights import face
        face(folder)
        for name in outputs:
            (folder / name).replace(target / name)
    print("Installed 3DDFA in", target)


if __name__ == "__main__":
    main()
