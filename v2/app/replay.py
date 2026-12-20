"""Run CPU stages on a prepared job and preserve the server's logs."""
import sys, time, json
import os
os.environ["FIGURINE_REPLAY"] = "1"
from server import JOBS, write_state, run_job, read_state

if __name__ == "__main__":
    for name in sys.argv[1:]:
        jd = JOBS / name
        assert jd.resolve().parent == JOBS.resolve() and (jd / "shapes/head_raw.ply").exists()
        write_state(jd, id=name, created=time.time(), params=json.loads((jd/"params.json").read_text()))
        run_job(name, os.getenv("FROM_STAGE","s3_head"))
        state = read_state(jd)
        print(state)
        if state["status"] != "done":
            sys.exit(1)
