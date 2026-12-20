"""Pinned v2 model cache. Run python weights.py [--check] inside the portrait image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

LOCK = json.loads(Path(__file__).with_name("weights.lock.json").read_text())
ROOT = Path(os.getenv("MODELS_DIR", "/models"))
SHAPES = Path(os.getenv("HY3DGEN_MODELS", ROOT / "hy3dgen"))
PAINT = "tencent/Hunyuan3D-2"
MODULE = "hunyuan3d-paint-v2-0-turbo/unet/modules.py"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
        return h.hexdigest()


def verify(path, expected):
    # Pipeline stages run in separate processes. Avoid rereading unchanged
    # multi-GB files over a Windows bind mount for each job. The CLI always
    # hashes every byte, including when --check is used.
    stat = path.stat()
    cache = Path("/tmp/figurine-verified")
    marker = cache / expected
    signature = repr((str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
                      stat.st_mtime_ns, stat.st_ctime_ns))
    large = stat.st_size > 100 * 1024**2
    if large and __name__ != "__main__" and marker.is_file() and marker.read_text() == signature:
        return path
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}. Move the file aside and retry.")
    if large:
        cache.mkdir(exist_ok=True, mode=0o700)
        marker.write_text(signature)
    return path


def fetch(path, url, expected, check=False):
    if path.exists() or check:
        return verify(path, expected)
    print("Downloading", path, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmpfile = Path(tmp) / "download"
        with urllib.request.urlopen(url, timeout=120) as response, tmpfile.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify(tmpfile, expected).replace(path)
    return path


def hf_file(repo, name, root, expected, check):
    path = root / name
    if not path.exists() and not check:
        from huggingface_hub import hf_hub_download
        print("Downloading", name, flush=True)
        hf_hub_download(repo, name, revision=LOCK["revisions"][repo], local_dir=root)
    return verify(path, expected)


def shape(repo, subfolder, check=False):
    for filename in ("config.yaml", "model.fp16.safetensors"):
        name = f"{subfolder}/{filename}"
        hf_file(repo, name, SHAPES / repo, LOCK["shape"][f"{repo}/{name}"], check)


def paint(check=False):
    revision = LOCK["revisions"][PAINT]
    cache = Path(os.getenv("HF_HOME", ROOT / "hf")) / "hub/models--tencent--Hunyuan3D-2"
    snapshot = cache / "snapshots" / revision
    root = ROOT / "paint" / revision
    files = {}
    for name, expected in LOCK["paint"].items():
        print("Checking", name, flush=True)
        legacy = snapshot / name
        # Older releases patched modules.py in the HF snapshot itself.
        if name == MODULE and legacy.is_file() and digest(legacy) != expected:
            legacy = cache / "blobs/36b4594d83e1462cbd9fc6c15447a76ee7b5f536"
        if legacy.is_file() and not (root / name).exists():
            files[name] = verify(legacy, expected)
        else:
            files[name] = hf_file(PAINT, name, root, expected, check)
    return files


def vision(check=False, install_pose=False):
    import mediapipe
    modules = Path(mediapipe.__file__).parent / "modules"
    for name, sha in LOCK["bundled"].items():
        verify(modules / name, sha)
    for url, sha in LOCK["isnet"].items():
        fetch(Path(os.getenv("U2NET_HOME", "/opt/u2net")) / "isnet-general-use.onnx", url, sha, check)
    for url, sha in LOCK["mediapipe"].items():
        heavy = "pose_landmark_heavy" in url
        name = "pose_landmark_heavy.tflite" if heavy else "selfie_multiclass.tflite"
        file = fetch(ROOT / "mediapipe" / name, url, sha, check)
        if heavy and install_pose:
            # MediaPipe Pose only reads its package-relative path.
            target = modules / "pose_landmark" / name
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                    shutil.copyfile(file, Path(tmp) / name)
                    (Path(tmp) / name).replace(target)
            verify(target, sha)


def face(folder):
    pair = [digest(folder / name) for name in ("face.npz", "mb.onnx")]
    for label, expected in LOCK["tddfa"].items():
        if pair == expected:
            return label
    raise ValueError(f"Unrecognized 3DDFA pair in {folder}. Back up both files before reinstalling.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only, without downloading")
    check = parser.parse_args().check
    vision(check)
    print("MediaPipe and ISNet OK")
    folder = ROOT / "tddfa"
    if not check and not any((folder / f).exists() for f in ("face.npz", "mb.onnx")):
        import setup_face
        with tempfile.TemporaryDirectory() as deps:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                            "--target", deps, "onnx==1.17.0"], check=True)
            sys.path.insert(0, deps)
            setup_face.main()
    print("3DDFA OK:", face(folder))
    for group in sorted({name.rsplit("/", 1)[0] for name in LOCK["shape"]}):
        shape(*group.rsplit("/", 1), check=check)
        print(group, "OK")
    print("Paint and Delight OK:", len(paint(check)), "files")


if __name__ == "__main__":
    main()
