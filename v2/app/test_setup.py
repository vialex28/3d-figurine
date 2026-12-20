"""Offline tests for presets and file verification. No GPU jobs are dispatched."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import weights


class SetupTests(unittest.TestCase):
    def test_fetch(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "fixture"
            src.write_bytes(b"test")
            expected = hashlib.sha256(b"test").hexdigest()
            dst = Path(tmp) / "cache" / "model"
            with self.assertRaises(FileNotFoundError):
                weights.fetch(dst, src.as_uri(), expected, check=True)
            with self.assertRaises(ValueError):
                weights.fetch(dst, src.as_uri(), "0"*64)
            self.assertFalse(dst.exists())
            weights.fetch(dst, src.as_uri(), expected)
            src.unlink()
            self.assertEqual(weights.fetch(dst, src.as_uri(), expected), dst)
            dst.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                weights.fetch(dst, src.as_uri(), expected)

    def test_paint_patch(self):
        from stages.s4t_texture import prepare_paint, PATCH_MARK
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "original"
            src.write_text("            config = json.load(file)\n")
            out = Path(tmp) / "runtime"
            with patch.object(weights, "paint", return_value={weights.MODULE: src}):
                prepare_paint(out)
            self.assertIn(PATCH_MARK, (out / weights.MODULE).read_text())
            self.assertNotIn(PATCH_MARK, src.read_text())

    def test_presets(self):
        from fastapi.testclient import TestClient
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"DATA_DIR":tmp,"FIGURINE_REPLAY":"1"}):
            import server
            with patch.object(server, "JOBS", Path(tmp)), patch.object(server.q, "put") as submit:
                client = TestClient(server.app)
                presets = client.get("/api/presets").json()
                self.assertEqual(set(presets), {"scale112","true20","jersey20"})
                files = {"front": ("test.jpg", b"test"), "body": ("body.jpg", b"test")}
                def post(data, photos=files):
                    return client.post("/api/jobs", files=photos, data=data)
                for key, preset in presets.items():
                    result = post({"preset":key})
                    self.assertEqual(result.status_code, 200, result.text)
                    path = Path(tmp) / result.json()["id"] / "params.json"
                    params = json.loads(path.read_text())
                    self.assertEqual(params["preset"], key)
                    self.assertEqual({k: params[k] for k in preset}, preset)
                result = post({"preset":"true20","head_scale":"1.05","profile1_side":"right"})
                params = client.get("/api/jobs/"+result.json()["id"]).json()["params"]
                self.assertEqual(params["head_scale"], 1.05)
                self.assertEqual(params["profile1_side"], "right")
                self.assertEqual(post({"preset":"../unknown"}).status_code, 422)
                self.assertEqual(post({"preset":"jersey20"},{"front":files["front"]}).status_code,422)
                result = post({})
                self.assertNotIn("preset",client.get("/api/jobs/"+result.json()["id"]).json()["params"])
                self.assertEqual(submit.call_count, 5)


if __name__ == "__main__":
    unittest.main()
