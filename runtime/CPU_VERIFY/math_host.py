"""Single-purpose in-memory launcher for the unchanged G18 CPU numeric worker."""
from pathlib import Path
import hashlib
import json
import os
import socket
import sys

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "IRT"


def run():
    if not (__debug__ and sys.flags.isolated and not sys.stdin.isatty() and not sys.stdout.isatty()):
        raise ValueError("Pipe-only CPU worker")
    _, src, cpu, nt, st = sys.argv
    n, s = int(nt), int(st)
    if (n, s) not in {(24, 2), (16, 2)}:
        raise ValueError("Unexpected CPU contract")
    if (Path(cpu).resolve() != KIT / "cpu251" or Path(src).resolve() != Path(src)
            or Path(src) != KIT.parent / "sources/lqr_fi_v3/src"):
        raise ValueError("Unexpected CPU path")
    for name in ("numeric_worker.py",):
        stamped = json.loads((KIT / "repair_manifest.json").read_bytes())
        path = KIT / name
        if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != stamped[name]:
            raise ValueError("Changed math worker")
    sys.path.insert(0, str(KIT))
    import numeric_worker as original
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = original.offline

    import numpy as np
    os.environ["OPENBLAS_NUM_THREADS"] = str(s)
    import scipy.linalg
    from threadpoolctl import ThreadpoolController
    ctl = ThreadpoolController()
    def library(part):
        paths = [v["filepath"] for v in ctl.info() if v["internal_api"] == "openblas"
                 and Path(v["filepath"]).parent.name.lower() == part + ".libs"]
        if len(paths) != 1:
            raise RuntimeError("Unexpected BLAS layout")
        return ctl.select(filepath=paths)

    def verify(lib, count):
        info = lib.info()
        if (len(info) != 1 or info[0]["num_threads"] != count
                or info[0]["architecture"] != "Haswell" or info[0]["version"] != "0.3.28"):
            raise RuntimeError("CPU setting not active")

    npblas, spblas = library("numpy"), library("scipy")
    names = np.lib.introspect.opt_func_info(func_name="^(log|exp)$", signature="float64")
    if any(names[fn]["dd"]["current"] != "AVX2" for fn in ("exp", "log")):
        raise RuntimeError("Not using the requested NumPy kernel")
    # The process limits are checked after the DLLs load. On this laptop/desktop
    # OPENBLAS_NUM_THREADS=24 alone initialized the NumPy library with 16.
    with npblas.limit(limits=n, user_api="blas"), spblas.limit(limits=s, user_api="blas"):
        verify(npblas, n)
        verify(spblas, s)
        # The release reads exactly two path arguments. It validates lqr.py,
        # CPU-only torch 2.5.1, AVX2 and the BLAS architecture itself.
        sys.argv = [str(KIT / "numeric_worker.py"), src, cpu]
        original.run()
        verify(npblas, n)
        verify(spblas, s)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        # Never include payloads, exception messages, scores or parameters.
        raise SystemExit(3) from None
