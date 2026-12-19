"""Verify the local accelerator separately and require the full original releases."""
import hashlib,json,os,stat,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"POINTWISE_128"))
import integrity10

CODE=("console11.py","integrity11.py","run_fast.py","g18_inference.py","speedkv.py","evidence11.py")
FILES=frozenset(["FAST_128/"+k for k in (*CODE,"11_FAST_RESUME.cmd","09_PAUSE.cmd")]
                +["POINTWISE_128/point_manifest.json"])
def verify(root,pins):
    if not isinstance(pins,dict) or set(pins)!=FILES:raise ValueError("MANIFEST_SET")
    for name in FILES:
        f=root/name
        if (not f.is_relative_to(root) or f.resolve()!=f or not f.is_file() or f.stat().st_nlink!=1 or
            f.stat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or
            hashlib.sha256(f.read_bytes()).hexdigest()!=pins[name]):
            raise ValueError("SOFTWARE_CHANGED")
    return hashlib.sha256(json.dumps(pins,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def check():
    f=HERE/"fast_manifest.json"
    if not (__debug__ and sys.flags.isolated and sys.flags.utf8_mode and sys.dont_write_bytecode and
            HERE==Path(r"D:\G18\FAST_128") and f.resolve()==f and f.stat().st_nlink==1 and
            HERE.stat().st_file_attributes&stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED):
        raise ValueError("LOCAL_LAUNCHER_REQUIRED")
    release=verify(ROOT,json.loads(f.read_bytes()))
    branch=integrity10.check()
    return release,branch
