"""In-process K,V reuse for the *unchanged* TabPFN 2.0.9 feature encoder, using
the training prefix actually seen alongside each 128-query batch. No disk or network.
A miss evaluates the original layer stack on the entire input.
"""
import ctypes
from contextlib import contextmanager,ExitStack
from dataclasses import dataclass
import torch

MiB=1024**2
class Incompatible(Exception):pass
def require(condition):
    if not condition:raise Incompatible("UNSUPPORTED_LAYOUT")

def ram_available():
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(str(i),ctypes.c_uint64) for i in range(7)]
    if not hasattr(ctypes,"windll"):return 0
    m=Memory()
    m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):return 0
    # Leave both physical RAM and Windows commit space available for the original solver.
    return min(getattr(m,"1"),getattr(m,"3")+1536*MiB)

@dataclass
class Entry:
    train:torch.Tensor
    kv:torch.Tensor
    size:int
    device:str

@contextmanager
def patch_instance(instance,name,fn):
    # Temporary per-instance decoration. Never edit the library or the network's parameters.
    own=instance.__dict__
    existed=name in own
    prior=own.get(name)
    setattr(instance,name,fn)
    try:yield
    finally:
        if existed:setattr(instance,name,prior)
        else:delattr(instance,name)

class TrainingCache:
    def __init__(self,model,members,device_capacity=4300*MiB,host_capacity=9*1024*MiB):
        self.model=model
        self.members=members
        self.stack=model.transformer_encoder
        self.layers=tuple(self.stack.layers)
        self.items=tuple(m.self_attn_between_items for m in self.layers)
        require(members>0 and not model.training and not model.transformer_decoder
                and not model.cache_trainset_representation
                and self.stack.min_num_layers_layer_dropout==self.stack.num_layers==len(self.layers)>0)
        require(all(m.multiquery_item_attention_for_test_set and not m.pre_norm and
                    m.self_attn_between_features is not None and not m.training for m in self.layers))
        require(all(m.dropout_p in (None,0.) and not m.has_cached_kv and
                    m._d_k==m._d_v==32 and m._nhead_kv==m._nhead and
                    (m._w_qkv is not None or m._w_kv is not None) for m in self.items))
        require(len({id(m) for m in self.items})==len(self.items))
        self.device_capacity=device_capacity
        self.host_capacity=host_capacity
        self.entries={}
        self.excluded=set()
        self.hits=self.misses=self.bypassed=0
        self.host_bytes=self.device_bytes=0
        self.active=None
        self.next=0
        self.installed=False
        self.forward0=self.stack.forward
        self.parameters=tuple(self.stack.parameters())
        self.versions=tuple(p._version for p in self.parameters)

    @property
    def nbytes(self):
        return self.device_bytes+self.host_bytes

    def __enter__(self):
        require(not self.installed)
        self.context=patch_instance(self.stack,"forward",self._stack)
        self.context.__enter__()
        self.installed=True
        return self

    def __exit__(self,*exc):
        try:
            self.context.__exit__(*exc)
        finally:
            self.clear()
            self.installed=False
            self.active=None

    def clear(self):
        self.entries.clear()
        self.device_bytes=self.host_bytes=0

    def _forget(self,index):
        prev=self.entries.pop(index,None)
        if prev is not None:
            if prev.device=="cuda":self.device_bytes-=prev.size
            else:self.host_bytes-=prev.size

    def _weights(self):
        require(not self.model.training and self.installed and self.active is None)
        require(all(p._version==v for p,v in zip(self.parameters,self.versions)))

    @contextmanager
    def member(self,i):
        self._weights()
        require(0<=i<self.members)
        self.active="run"
        self.next=i
        try:
            yield
            require(self.next==i+1)
        finally:self.active=None

    @contextmanager
    def ensemble(self):
        self._weights()
        self.active="run"
        self.next=0
        try:
            yield
            require(self.next==self.members)
        finally:self.active=None

    @contextmanager
    def reference(self):
        require(self.active is None)
        yield

    def _storage(self,n):
        free,cap=torch.cuda.mem_get_info()
        # Always leave headroom for the uncached path and other desktop applications.
        if n+self.device_bytes<=self.device_capacity and free>n+2900*MiB:
            return "cuda"
        if n+self.host_bytes<=self.host_capacity and ram_available()>n+3800*MiB:
            return "cpu"
        return None

    def _stack(self,x,**kw):
        if self.active is None:return self.forward0(x,**kw)
        index=self.next
        self.next+=1
        require(0<=index<self.members and x.ndim==4 and x.shape[:2]==(1,3128)
                and x.is_cuda and x.dtype in (torch.float16,torch.float32)
                and torch.is_inference_mode_enabled() and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda")==torch.float16
                and kw==dict(single_eval_pos=3000,half_layers=False,cache_trainset_representation=False))
        require(all(not a.has_cached_kv for a in self.items))
        if index in self.excluded or any(m.save_peak_mem_factor is not None for m in self.layers):
            self.bypassed+=1
            return self.forward0(x,**kw)
        training=x[:,:3000]
        prior=self.entries.get(index)
        if prior is not None and prior.train.shape==training.shape and prior.train.dtype==training.dtype:
            # Full byte comparison. Includes signed zero. No approximate hashing or input rounding.
            same=torch.equal(prior.train.to(x.device).view(torch.uint8),training.view(torch.uint8))
            if same:
                self.hits+=1
                return self._cached(x,prior)
        del prior
        self._forget(index)
        self.misses+=1
        g=x.shape[2]
        shape=(len(self.items),g,3000,2,1,32)
        n=training.nelement()*training.element_size()+len(self.items)*g*3000*2*32*2
        where=self._storage(n)
        if not where:
            self.bypassed+=1
            return self.forward0(x,**kw)
        train=training.detach().to(device=where,copy=True,memory_format=torch.contiguous_format)
        dest=torch.empty(shape,dtype=torch.float16,device=where)
        test=x[:,3000:].clone()
        seen=[]
        def wrap(layer,original,attn):
            def capture(*args,**kwargs):
                parts=original(*args,**kwargs)
                if kwargs.get("reuse_first_head_kv"):
                    require(layer==len(seen) and not kwargs.get("use_cached_kv"))
                    q,k,v,kv,qkv=parts
                    require(q is not None and k is None and v is None and qkv is None
                            and kv is not None and kv.dtype==torch.float16 and kv.is_cuda
                            and kv.shape==(g,3000,2,attn._nhead,32) and kv.stride(-2)==0)
                    dest[layer].copy_(kv[:,:,:,:1,:])
                    seen.append(layer)
                return parts
            return capture
        with ExitStack() as local:
            for j,a in enumerate(self.items):
                local.enter_context(patch_instance(a,"compute_qkv",wrap(j,a.compute_qkv,a)))
            output=self.forward0(x,**kw)
        require(len(seen)==len(self.items))
        entry=Entry(train,dest,n,where)
        # Certify each new training representation against the original layer stack
        # on the same input, including the full vector fed to the decoder for every query.
        shadow=self._cached(x,entry,test)
        if not torch.equal(shadow[:,3000:,-1].view(torch.uint8),output[:,3000:,-1].view(torch.uint8)):
            self.excluded.add(index)
            return output
        self.entries[index]=entry
        if where=="cuda":self.device_bytes+=n
        else:self.host_bytes+=n
        return output

    def _cached(self,x,prior,test=None):
        kv=prior.kv.to(x.device)
        try:
            for a,head in zip(self.items,kv):
                a._kv_cache=head.expand(-1,-1,-1,a._nhead,-1)
            # All 128 targets stay in their original positions. The normal feature attention,
            # feed-forward, output head, ensemble aggregation and probability code are unchanged.
            result=self.forward0(x[:,3000:] if test is None else test,single_eval_pos=0,half_layers=False,
                                 cache_trainset_representation=True)
            require(result.shape==x[:,3000:].shape and result.dtype==x.dtype)
            # The installed decoder only consumes the query suffix in standard prediction mode.
            return torch.cat((x[:,:3000],result),dim=1)
        finally:
            for a in self.items:a.empty_kv_cache()
