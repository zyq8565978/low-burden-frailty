"""Two-machine checks. No row values, row fingerprints or fitted objects in the receipt."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import sys
import traceback

HERE = Path(__file__).resolve().parent
VERSION = "G18-A4-BDR-CHARLS-2x16-v1"
FLAGS = "HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY TRANSFORMERS_OFFLINE TABPFN_DISABLE_TELEMETRY DO_NOT_TRACK".split()
KEY = ["person", "family", "household", "split"]


class Stop(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Stop(text)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2).encode()


def console():
    need(__debug__ and os.name == "nt" and sys.argv[1:] == [] and
         sys.stdin.isatty() and sys.stdout.isatty() and sys.stderr.isatty(),
         "Use the authorised local Windows console, not a pipeline.")
    need(all(os.getenv(k) == "1" for k in FLAGS), "Use the supplied offline launcher.")


def confirm(text):
    import msvcrt
    flush = ctypes.windll.kernel32.FlushConsoleInputBuffer
    flush.argtypes = [ctypes.c_void_p]
    need(flush(msvcrt.get_osfhandle(sys.stdin.fileno())), "Interactive console required.")
    print(text, "Press Y to confirm; other keys stop.", flush=True)
    return msvcrt.getwch().lower() == "y"


def guarded(run):
    try:
        console()
        run()
        return 0
    except KeyboardInterrupt:
        print("Interrupted; no automatic continuation.")
    except Exception as error:
        # Keep raw exception text (which can contain participant data) off the console.
        trace = traceback.extract_tb(error.__traceback__)
        print("STOP:", type(error).__name__, error if isinstance(error, Stop) else "",
              " -> ".join(Path(f.filename).name + ":" + str(f.lineno) for f in trace[-6:]))
    return 1


def token(v):
    return int.from_bytes(hashlib.sha256(v.encode()).digest()[:8], "little")


def select(t, q):
    import numpy as np
    from aggregate import FORMS
    from fastengine import frozen_order
    ix = np.flatnonzero(q.split.isin(["test","China"]) & q.family.eq(q.db.map(FORMS)))
    idx = frozen_order(q, ix, FORMS)["CHARLS"][:32]
    b = t.reset_index().assign(order=[token("gao-bg-form|"+str(i)+"|"+str(f))
                                     for i,f in zip(t.person,t.family)])
    b = b.sort_values("order").drop_duplicates("person")
    pick = b.assign(ranks=b.person.map(lambda v:token("gao-bg-person|"+v))).nsmallest(2,"ranks")["index"].to_numpy()
    need(len(pick)==2 and len(idx)==32 and q.iloc[idx].split.eq("China").all(), "G18 sample mismatch")
    return idx, pick


def ah(a):
    import numpy as np
    a = np.ascontiguousarray(a, dtype="<i8")
    return digest(str(a.shape).encode()+a.tobytes())


def fingerprint(t,q,xt,xq,y,cats,idx,pick):
    import numpy as np
    def roster(f):
        h = hashlib.sha256()
        for row in f[KEY].itertuples(index=False, name=None):
            h.update(json.dumps(row, separators=(",",":")).encode()+b"\n")
        return h.hexdigest()
    def features(x):
        # Stable comparison of computed floating-point predictors across CPUs.
        # Rounded copy for checking only. Never substitute for the actual inputs.
        need(x.shape[1]==58 and not np.isinf(x).any(), "Feature dimensions")
        a = np.round(np.asarray(x, dtype="<f8"), 7)
        a[a==0] = 0.
        a[np.isnan(a)] = np.nan
        return digest(str(a.shape).encode()+a.tobytes(order="C"))
    need(len(t)==len(xt)==len(y) and len(q)==len(xq)==81741, "A4 input length")
    return dict(train=roster(t), query=roster(q), labels=ah(y), columns=ah(cats),
                train_x=features(xt), query_x=features(xq), blocks=ah(idx), background=ah(pick))


def probability_check(p, shift=None):
    # One digest for the complete 32-row p(frail) vector; no individual scores.
    # Identical bins guarantee |new-old| < 1e-4. A boundary crossing is inconclusive.
    import numpy as np
    p = np.asarray(p,dtype=float)
    need(p.shape==(32,) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), "Probability format")
    if shift is None:
        z = p[:,None]*10000 + np.arange(1024)/1024
        shift = int(np.abs(z-np.rint(z)).min(axis=0).argmax())
    need(type(shift) is int and 0<=shift<1024,"Invalid grid")
    return dict(shift=shift, sha256=ah(np.floor(p*10000 + shift/1024)))


def validate_config(r):
    c = r["cfg"]
    need(r["version"]==VERSION and len(set(r["units"]))==len(r["units"])==18 and
         set(c)=={"context_rows","average_before_softmax","softmax_temperature","n_estimators"} and
         c["context_rows"]==3000 and c["average_before_softmax"] is True and
         c["softmax_temperature"]==.8 and c["n_estimators"]==32, "Unexpected A4 configuration")
