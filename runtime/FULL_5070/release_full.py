"""Check fixed software plus the approved engineering receipt. This module has no data access."""
import hashlib,json,os,stat,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PY_FILES=("release_full.py","run_full.py","full_console.py","engine_full.py","pausecontrol.py",
          "full_flow.py","vault.py")
FILES=frozenset(["FULL_5070/"+n for n in (*PY_FILES,"08_FULL_RESUME.cmd","09_PAUSE.cmd")]+
                ["ESTIMATE_ONLY/"+n for n in ("07_ESTIMATE_ONLY.cmd","estimate_only.py",
                                               "launch_manifest.json","RUNTIME_ESTIMATE_ONLY.json")])
def verify(root,checks):
    if set(checks)!=FILES:raise ValueError("MANIFEST_SET")
    for name in FILES:
        p=root/name
        if (p.resolve()!=p or not p.is_relative_to(root) or not p.is_file()
                or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=checks[name]):
            raise ValueError("SOFTWARE_CHANGED")
    return hashlib.sha256(json.dumps(checks,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def check():
    file=HERE/"full_manifest.json"
    flags={"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1","TRANSFORMERS_OFFLINE":"1",
           "TABPFN_DISABLE_TELEMETRY":"1","DO_NOT_TRACK":"1","OPENBLAS_CORETYPE":"Haswell",
           "OPENBLAS_NUM_THREADS":"24","MKL_NUM_THREADS":"1","OMP_NUM_THREADS":"2"}
    if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode and
            HERE==Path(r"D:\G18\FULL_5070") and file.resolve()==file and file.stat().st_nlink==1 and
            all(p.stat().st_file_attributes&stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED for p in (HERE,ROOT)) and
            all(os.environ.get(k)==v for k,v in flags.items())):
        raise ValueError("LOCAL_LAUNCHER_REQUIRED")
    return verify(ROOT,json.loads(file.read_bytes()))
