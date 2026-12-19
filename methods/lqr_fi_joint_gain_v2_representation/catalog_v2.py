"""Read native dictionaries only, never respondent tables. Also used to reproduce the map."""
import csv, json, os, sqlite3, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
SKILL=Path(os.environ.get('PIG_SKILL_DIR',Path.home()/'.codex/skills/seven-aging-pig-skill'))
CAT=SKILL/'data-store/catalog'
def conn():return sqlite3.connect((CAT/'catalog.sqlite').as_uri()+'?mode=ro',uri=True)
def tables():
    with (CAT/'available_tables.csv').open(encoding='utf-8-sig',newline='') as f:return {r['file_id']:r for r in csv.DictReader(f)}
def variables(db,fid):return {n:(t or '',s) for n,t,s in db.execute('select name,label,label_set from variables where file_id=?',(fid,))}
def labels(db,fid,s):return dict(db.execute('select code,label from value_labels where file_id=? and label_set=?',(fid,s))) if s else {}
def csvout(p,rows,heads=None):
    if not heads:heads=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,heads);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import re
    mode,pattern,*files=sys.argv[1:];rx=re.compile(pattern,re.I)
    if mode=='tables':
        for k,r in tables().items():
            if rx.search(r['relative_path']):print(k,r['relative_path'])
    else:
        with conn() as c:
            for f in files:
                for k,(t,s) in variables(c,f).items():
                    if rx.search(k+' '+t):print(f,k,t,json.dumps(labels(c,f,s),ensure_ascii=False) if mode=='codes' else '')
