"""Encrypted per-call/per-block engine provenance. No new slots or exports.
The scoring protocol and sealed origin are the same. The accelerator has its own binding.
"""
import re
from vault import need,key

MODES=("old","raw","revert","check","fast")
def zero():
    return {k:0 for k in (*MODES,"hits")}

def validate(t,n):
    need(type(t) is dict and set(t)==set(zero()) and all(type(v) is int and v>=0 for v in t.values())
         and sum(t[k] for k in MODES)==n and t["hits"]<=32*(t["check"]+t["fast"]),"KV_COUNTS")

def add(a,b):
    for k in a:a[k]+=b[k]

class Audit:
    def __init__(self,db,engine,release):
        need(re.fullmatch("[0-9a-f]{64}",release),"KV_RELEASE")
        self.db,self.engine,self.release=db,engine,release
        self.pending={}
        self.totals=zero()
        self.finished=set()
    def keys(self):return self.db.keys()
    def _trace(self,d):
        if "kv11" not in d:return ("old",0)
        log=d["kv11"]
        need(type(log) is dict and set(log)=={"release","mode","hits"} and log["release"]==self.release
             and log["mode"] in MODES[1:] and type(log["hits"]) is int
             and 0<=log["hits"]<=32 and (log["mode"] in ("check","fast") or log["hits"]==0),"KV_CALL")
        return log["mode"],log["hits"]
    def _block(self,k,d):
        if "kv11" in d:
            log=d["kv11"]
            need(type(log) is dict and set(log)=={"release","totals"} and log["release"]==self.release,"KV_BINDING")
            t=log["totals"]
        else:
            t=zero()
            t["old"]=d["calls"]
        validate(t,d["calls"])
        if k not in self.finished:
            self.finished.add(k)
            add(self.totals,t)
    def read(self,k):
        d=self.db.read(k)
        if k.startswith("call"):self.pending[k]=self._trace(d)
        elif k.startswith("block"):self._block(k,d)
        return d
    def save(self,k,d,retire=()):
        if k.startswith("call"):
            need(self.engine is not None and self.engine.trace is not None and k not in self.pending,"KV_LOG")
            d=dict(d,kv11=dict(release=self.release,**self.engine.trace))
            trace=self._trace(d)
            self.db.save(k,d,retire=retire)
            self.pending[k]=trace
            self.engine.trace=None
        elif k.startswith("block"):
            retire=tuple(retire)
            need(retire==tuple(key("call",i) for i in range(d["calls"])) and set(retire)==set(self.pending),"KV_COMMIT")
            local=zero()
            for v,h in self.pending.values():
                local[v]+=1
                local["hits"]+=h
            validate(local,d["calls"])
            d=dict(d,kv11=dict(release=self.release,totals=local))
            self.db.save(k,d,retire=retire)
            self._block(k,d)
            self.pending.clear()
        else:self.db.save(k,d,retire=retire)
    def verify_total(self,n):
        need(not self.pending,"KV_PENDING")
        validate(self.totals,n)
