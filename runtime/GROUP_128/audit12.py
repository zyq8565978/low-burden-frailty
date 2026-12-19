"""Encrypted per-call/per-block engine provenance. No new slots or exports.
The scoring protocol and sealed origin are the same. The accelerator has its own binding.
"""
import re
from screen12 import classes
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
    def __init__(self,db,engine,prior,release):
        need(re.fullmatch("[0-9a-f]{64}",prior),"PRIOR_RELEASE")
        self.prior=prior
        self.stage=None
        self.record={}
        self.width=0
        need(re.fullmatch("[0-9a-f]{64}",release),"KV_RELEASE")
        self.db,self.engine,self.release=db,engine,release
        self.pending={}
        self.totals=zero()
        self.finished=set()
    def keys(self):return self.db.keys()
    def begin_screen(self,i,n):
        need(not self.pending and not self.record and self.stage is None and 0<n<=16,"SCREEN_STATE")
        self.stage=i
        self.width=2*n
        self.engine.check_inputs=True
    def decision(self):
        need(self.stage is not None and len(self.record)==len(self.pending)==self.width
             and not self.engine.check_inputs,"SCREEN_INCOMPLETE")
        return classes([self.record[k] for k in range(self.width)])
    def _trace(self,d):
        need(not ("kv11" in d and "kv12" in d),"ENGINE_CONFLICT")
        if "kv12" in d:
            log=d["kv12"]
            j=d["ordinal"]
            need(type(log) is dict and set(log)=={"release","mode","hits","input_class"}
                 and log["release"]==self.release and log["mode"] in MODES[1:]
                 and type(log["hits"]) is int and 0<=log["hits"]<=32
                 and (log["mode"] in ("check","fast") or log["hits"]==0),"KV_CALL")
            if self.stage is not None:
                need(d["block"]==self.stage,"SCREEN_BLOCK")
            value=log["input_class"]
            if j<self.width:
                need(type(value) is str and re.fullmatch("[a-f0-9]{64}",value)
                     and j==len(self.record) and j not in self.record,"SCREEN_KEY")
                self.record[j]=value
                if j+1==self.width:self.engine.check_inputs=False
            else:need(value is None,"SCREEN_SCOPE")
            return log["mode"],log["hits"]
        need(self.stage is None,"SCREEN_MISSING")
        if "kv11" not in d:return ("old",0)
        log=d["kv11"]
        need(type(log) is dict and set(log)=={"release","mode","hits"} and log["release"]==self.prior
             and log["mode"] in MODES[1:] and type(log["hits"]) is int
             and 0<=log["hits"]<=32 and (log["mode"] in ("check","fast") or log["hits"]==0),"KV_CALL")
        return log["mode"],log["hits"]
    def _block(self,k,d):
        need(not ("kv11" in d and "kv12" in d) and ("input_groups" not in d or "kv12" in d),"BLOCK_ENGINE")
        if "kv12" in d or "kv11" in d:
            log=d.get("kv12",d.get("kv11"))
            expected=self.release if "kv12" in d else self.prior
            need(type(log) is dict and set(log)=={"release","totals"} and log["release"]==expected,"KV_BINDING")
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
            d=dict(d,kv12=dict(release=self.release,input_class=self.engine.screen_token,**self.engine.trace))
            trace=self._trace(d)
            self.db.save(k,d,retire=retire)
            self.pending[k]=trace
            self.engine.trace=None
            self.engine.screen_token=None
        elif k.startswith("block"):
            retire=tuple(retire)
            need(retire==tuple(key("call",i) for i in range(d["calls"])) and set(retire)==set(self.pending),"KV_COMMIT")
            local=zero()
            for v,h in self.pending.values():
                local[v]+=1
                local["hits"]+=h
            validate(local,d["calls"])
            d=dict(d,kv12=dict(release=self.release,totals=local))
            self.db.save(k,d,retire=retire)
            self._block(k,d)
            self.pending.clear()
            self.stage=None
            self.record.clear()
            self.width=0
        else:self.db.save(k,d,retire=retire)
    def verify_total(self,n):
        need(not self.pending and self.stage is None and not self.record,"KV_PENDING")
        validate(self.totals,n)
