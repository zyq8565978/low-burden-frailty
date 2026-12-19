"""Release pins, no research rows."""
from pathlib import Path
import json,os,sys,zipfile
from repair_core import HERE,sha,need
READY="616185ba89bbc08cba8d0cbe33bcac92106a8942c839a3578e52e1a4976b26b4"
MANIFEST="4ff9108af68d8c9b004032bc2d8ce616b027eb701619350f267728892ee5ca62"
DIAG="3e4621830477606bab5769c2d95f8fe833c210b22b57e26db974b32646edf5fc"
PAIR="be4f6f757f14a5f7610acf8da3e7302cd6ed8b7a295ead16c95d2ecd68a8293c"
SCRIPT_NAMES=("features","lqr","missing_types","measurement","private_cache","cohort_data","bindings")
KIT_FILES=("repair_core.py","numeric_worker.py","instruments.py","integrity.py","test_repair.py",
           "new_replay.py","01_REPLAY_CHECK.cmd","setup_cpu.py","README_CN.txt")
def verify_repair(directory):
    m=json.loads((directory/"repair_manifest.json").read_bytes())
    need(set(m)==set(KIT_FILES)|{"measurement_checks.json"},"INVALID_KIT")
    for n,v in m.items():
        path=directory/n
        need(path.resolve()==path and sha(path.read_bytes())==v,"REPAIR_CHANGED")
    old=json.loads((directory/"measurement_checks.json").read_bytes())
    need(old["ready"]==READY and len(old["forms"])==19,"WRONG_RECEIPT")
    return old
def pins(data):
    need(sha(data)==MANIFEST,"WRONG_MANIFEST")
    return json.loads(data)
def source_pins(m):
    return {n+".py":m["sources/lqr_fi_v3/src/"+n+".py"] for n in SCRIPT_NAMES}
def verify_kit(root):
    m=pins((root/"manifest.json").read_bytes())
    for k,h in m.items():
        p=root/k
        need(p.resolve()==p and sha(p.read_bytes())==h,"KIT_CHANGED")
    return m
def original(root):
    p=root/"G18_5070_READY.zip"
    need(sha(p.read_bytes())==READY,"WRONG_ORIGINAL")
    with zipfile.ZipFile(p) as z:return pins(z.read("manifest.json"))
def console(root):
    need(root.resolve()==root and sha((root/"pair5070.py").read_bytes())==PAIR,"WRONG_PAIR")
    sys.path.insert(0,str(root))
    import pair5070
    need(pair5070.HERE==root,"WRONG_ROOT")
    return pair5070
def check(folder):
    path=folder/"diagnostic_manifest.json"
    m=path.read_bytes()
    need(sha(m)==DIAG,"WRONG_DIAGNOSTIC")
    for k,v in json.loads(m).items():
        need(sha((folder/k).read_bytes())==v,"DIAGNOSTIC_CHANGED")
def validate_report(result):
    need(result.get("status")=="DIAGNOSTIC_ONLY_NO_BENCHMARK" and
         set(result["matrix_mismatches"])=={"train_x","query_x"} and len(result["changes"])==4 and
         {(a,b,c,d,e,f,g) for a,b,c,d,e,f,g in result["changes"]}==
         {(m,c,"VALUE","different","equal" if c=="lz" else "different","equal","ELSA:value, HRS:value")
          for m in ("train_x","query_x") for c in ("extreme","lz")},"DIAGNOSIS_OUT_OF_SCOPE")
