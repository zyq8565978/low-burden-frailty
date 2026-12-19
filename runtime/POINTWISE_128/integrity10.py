"""Check fixed software plus the approved engineering receipt. This module has no data access."""
import hashlib,json,os,stat,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"FULL_5070"))
import release_full
PY_FILES=("integrity10.py","resume_checked.py","console10.py","pointwise.py","resume_flow.py","recovery_report.py")
FILES=frozenset(["POINTWISE_128/"+f for f in (*PY_FILES,"09_PAUSE.cmd","10_FULL_RESUME.cmd")]
                +["FULL_5070/full_manifest.json"])
def verify(root,checks):
    if set(checks)!=FILES:raise ValueError("MANIFEST_SET")
    for name in FILES:
        p=root/name
        if (p.resolve()!=p or not p.is_relative_to(root) or not p.is_file()
                or p.stat().st_nlink!=1 or hashlib.sha256(p.read_bytes()).hexdigest()!=checks[name]):
            raise ValueError("SOFTWARE_CHANGED")
    return hashlib.sha256(json.dumps(checks,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def check():
    file=HERE/"point_manifest.json"
    flags={"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1","TRANSFORMERS_OFFLINE":"1",
           "TABPFN_DISABLE_TELEMETRY":"1","DO_NOT_TRACK":"1","OPENBLAS_CORETYPE":"Haswell",
           "OPENBLAS_NUM_THREADS":"24","MKL_NUM_THREADS":"1","OMP_NUM_THREADS":"2"}
    if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode and
            HERE==Path(r"D:\G18\POINTWISE_128") and file.resolve()==file and file.stat().st_nlink==1 and
            all(p.stat().st_file_attributes&stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED for p in (HERE,ROOT)) and
            all(os.environ.get(k)==v for k,v in flags.items())):
        raise ValueError("LOCAL_LAUNCHER_REQUIRED")
    release_full.check()
    return verify(ROOT,json.loads(file.read_bytes()))
