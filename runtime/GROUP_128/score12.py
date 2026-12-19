"""Acceleration behind the same predict_proba call. Never store or reuse predictions.
The original trained object performs the native check and the independent shadow calls.
"""
import gc,math,time,statistics
import numpy as np
import torch
from vault import need,Fault
from speedkv import Incompatible,require,MiB
from compact12 import TrainingCache,projection,training_token
import hashlib

MEMBERS=32
def summarize(events,mode):
    # A disabled path ends on a full uncached reference even if a prior attempt was partial.
    need(mode in ("fast","check","raw","revert") and len(events)>=MEMBERS and
         all(type(b) is bytes and len(b)==32 for b in events),"INPUT_MEMBERS")
    if mode=="check":
        need(len(events) in (2*MEMBERS,3*MEMBERS) and
             all(events[k]==events[k%MEMBERS] for k in range(len(events))),"INPUT_RECHECK")
    if mode in ("fast","raw"):need(len(events)==MEMBERS,"INPUT_COUNT")
    return hashlib.sha256(b"".join(events[-MEMBERS:])).hexdigest()


def make_bank(classifier):
    from tabpfn.inference import InferenceEngineCachePreprocessing
    obj=classifier.executor_
    require(classifier.n_estimators==32 and classifier.fit_mode=="fit_preprocessors"
            and classifier.n_jobs==1 and list(classifier.classes_)==[0,1,2]
            and isinstance(obj,InferenceEngineCachePreprocessing) and obj.model is classifier.model_
            and len(obj.preprocessors)==len(obj.y_trains)==len(obj.X_trains)==32
            and all(len(y)==len(x)==3000 for y,x in zip(obj.y_trains,obj.X_trains))
            and obj.force_inference_dtype is None)
    return TrainingCache(obj.model,32)

def valid(a):
    return (isinstance(a,np.ndarray) and a.shape==(128,3) and a.dtype.kind=="f"
            and np.isfinite(a).all() and (a>=0).all() and (a<=1).all()
            and np.allclose(a.sum(1),1.,rtol=0,atol=1e-5))

class Accelerated:
    def __init__(self,model,bg,control,say):
        self.check_inputs=False
        self.screen_token=None
        self.model=model
        self.control=control
        self.say=say
        self.bank=None
        self.disabled=False
        self.trace=None
        self.checked=set()
        self.certified=0
        self.unpaired=0
        self.since=0
        self.due=True
        self.calls=0
        self.pads=bg[np.arange(128)%2]
        self.cold=True
        self.refs=[]
        self.speeds=[]
    def challenge(self):
        self.due=True
    def close(self):
        if self.bank is not None:
            self.bank.__exit__(None,None,None)
            self.bank=None
        self.disabled=True
    def _reset(self,reason):
        self.close()
        gc.collect()
        torch.cuda.empty_cache()
        self.say("KV_FALLBACK",f"| {reason} | 已关闭加速，本次及之后使用原算法。")
    def _raw(self,x):
        t=time.perf_counter()
        result=self.model.predict_proba(x)
        seconds=time.perf_counter()-t
        need(valid(result) and math.isfinite(seconds) and seconds>0,"REFERENCE_PROBABILITY")
        return result,seconds
    def _try_fast(self,x):
        if self.bank is None:
            self.say("KV_WARMUP","| 正在建立本次运行的临时缓存，前三次短批与原算法逐项对比。")
            self.bank=make_bank(self.model)
            self.bank.__enter__()
        if self.cold:
            # Always compute this whole batch on a cold cache first, preserving all its inputs.
            with self.bank.ensemble():self.model.predict_proba(x)
            self.cold=False
            self.control.check()
        before=self.bank.hits
        t=time.perf_counter()
        with self.bank.ensemble():y=self.model.predict_proba(x)
        elapsed=time.perf_counter()-t
        hits=self.bank.hits-before
        require(0<=hits<=32 and math.isfinite(elapsed) and elapsed>0)
        return y,elapsed,hits
    def _finish(self,p,mode,hits=0):
        self.trace={"mode":mode,"hits":int(hits)}
        self.calls+=1
        return p
    def predict_proba(self,x):
        self.screen_token=None
        if not self.check_inputs:return self._score(x)
        need(x.shape==(128,58),"SCREEN_LAYOUT")
        values=[]
        def capture(module,args):
            values.append(training_token(args[0]))
        # Only capture the normalized training rows entering the X projection.
        # No queried rows, labels, probabilities, individual contributions or outcomes.
        with projection(self.model.executor_.model).register_forward_pre_hook(capture):
            result=self._score(x)
        self.screen_token=summarize(values,self.trace["mode"])
        return result
    def _score(self,x):
        self.control.check()
        self.trace=None
        if len(x)!=128:
            # Native batches only. Do not attach any cache at this stage.
            need(self.bank is None and self.calls==0 and len(x) in (1536,1379),"NATIVE_LAYOUT")
            return self.model.predict_proba(x)
        need(x.shape==(128,58),"SHORT_LAYOUT")
        if self.disabled:return self._finish(self._raw(x)[0],"raw")
        single=bool(np.array_equal(x[1:],self.pads[1:],equal_nan=True))
        audit=(self.due or self.certified<3 or self.since>=127 or single not in self.checked)
        reason=None
        try:
            fast,elapsed,hits=self._try_fast(x)
        except Incompatible:reason="UNSUPPORTED_LAYOUT"
        except (torch.OutOfMemoryError,MemoryError):reason="MEMORY"
        if reason is not None:
            self._reset(reason)
            self.control.check()
            return self._finish(self._raw(x)[0],"revert")
        if hits==0 and self.certified<3:
            self._reset("NO_REUSE")
            self.control.check()
            return self._finish(self._raw(x)[0],"revert")
        if not valid(fast) or audit:
            self.control.check()
            # No capture is active during this call. The full stack is used for every member.
            target,original=self._raw(x)
            if not (valid(fast) and fast.dtype==target.dtype and fast.tobytes()==target.tobytes()):
                severe=(not valid(fast) or np.max(np.abs(fast.astype(float)-target))>1.e-4)
                self._reset("SHADOW_MISMATCH")
                need(not (severe and self.unpaired),"KV_DRIFT")
                return self._finish(target,"revert")
            if hits:
                self.checked.add(single)
                self.certified+=1
                self.refs.append(original)
                self.speeds.append(elapsed)
                self.since=0
                self.due=False
                if self.certified>=3 and (self.certified==3 or self.certified%8==0):
                    self.say("KV_ACTIVE",f"| 本次复用 {hits}/32 | 已双算 {self.certified} 次")
                if self.certified<=3:
                    self.say("KV_MATCH",f"| {self.certified}/3 | 128 行三类概率逐字节相同 | 复用 {hits}/32")
                if self.certified==3:
                    a=statistics.median(self.refs)
                    b=statistics.median(self.speeds)
                    self.say("KV_VERIFIED",f"| 原 {a:.3f} s | 加速 {b:.3f} s | {a/b:.2f}x | 显存缓存 {self.bank.device_bytes//MiB} MiB | 内存缓存 {self.bank.host_bytes//MiB} MiB")
            return self._finish(target,"check",hits)
        need(self.certified>=3 and single in self.checked,"UNCHECKED_LAYOUT")
        self.since+=1
        self.unpaired+=1
        return self._finish(fast,"fast",hits)
