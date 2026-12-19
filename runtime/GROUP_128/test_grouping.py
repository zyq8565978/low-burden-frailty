"""No files. Synthetic frozen batches and a memory-only fake journal."""
import unittest,copy,hashlib
import numpy as np
from test_pointwise import sample,Toy,truth,quiet,Fault,Paused,Stopper,engine,m
from types import SimpleNamespace
class Store:
    def __init__(self):self.items={}
    def keys(self):return set(self.items)
    def read(self,k):return copy.deepcopy(self.items[k])
    def save(self,k,d,retire=()):
        assert k not in self.items
        self.items[k]=copy.deepcopy(d)
        for key in retire:del self.items[key]

class Policy:
    def __init__(self,indices=(),pause=None):
        self.control=Stopper()
        self.trace=None
        self.checked=False
        self.check_inputs=False
        self.screen_token=None
        self.base=Toy()
        self.indices=indices
        self.pause=pause
        self.calls=0
        self.start=0
    def __call__(self,batch):
        j=self.start+self.calls
        self.trace={"mode":"fast","hits":32}
        self.screen_token=hashlib.sha256(bytes([int(j in self.indices)])).hexdigest() if self.check_inputs else None
        self.calls+=1
        if self.calls==self.pause:self.control.paused=True
        return self.base(batch)

class Groups(unittest.TestCase):
    def work(self,raw,model,inputs=None,events=None):
        import group_point,audit12
        q,x,bg,b,r=inputs or sample()
        db=audit12.Audit(raw,model,"a"*64,"b"*64)
        model.start=sum(k.startswith("call") for k in raw.keys())
        out=group_point.block(20,b,q,x,bg,r,model,db,model.control,quiet if events is None else lambda *v:events.append(v))
        db.verify_total(out["calls"])
        return out
    def test_ordinary_case_retains_all_packing_and_original_numbers(self):
        import pointwise
        a=sample()
        ref=pointwise.block(20,a[3],*a[:3],a[4],truth,Store(),Stopper(),quiet)
        result=self.work(Store(),Policy(),a)
        self.assertEqual(result["prescreen"],[])
        self.assertEqual(result["fixed"],[])
        self.assertEqual(result["calls"],a[3].calls)
        for k in ref.keys()-{"seconds","protocol"}:self.assertEqual(ref[k],result[k])
    def test_endpoint_or_probe_change_goes_directly_to_full_individual_check(self):
        from test_pointwise import expected
        a=sample()
        for ix in ((1,),(5,),(1,5),(1,4,5)):
            log=[]
            item=self.work(Store(),Policy(ix),a,log)
            want=sorted(set(i%4 for i in ix))
            self.assertEqual(item["prescreen"],want)
            self.assertEqual(item["fixed"],want)
            self.assertEqual(item["rejections"],[])
            self.assertIn("screened",[z[0] for z in log])
            for k in ("phi","target","base"):np.testing.assert_array_equal(item[k],expected(a)[k])
    def test_all_different_forces_all_fixed_without_an_empty_pack(self):
        item=self.work(Store(),Policy((0,1,2,3)))
        self.assertEqual(item["fixed"],[0,1,2,3])
        self.assertEqual(item["prescreen"],[0,1,2,3])
        self.assertEqual(item["rejections"],[])
    def test_new_groups_still_discard_failed_probe_and_refit_remainder(self):
        a=sample()
        toy=Policy((0,))
        toy.base.perturb(a,"PACKED_PROBE",who=0,which=np.array([1,2,3]))
        item=self.work(Store(),toy,a)
        self.assertEqual(item["prescreen"],[0])
        self.assertEqual(item["fixed"],[0,1])
        self.assertEqual(item["rejections"][0]["removed"],[1])
        self.assertEqual(item["rejections"][0]["reason"],"PACKED_PROBE")
    def test_pause_inside_selection_and_inside_individual_paths(self):
        raw=Store()
        for count in (3,19):
            with self.assertRaises(Paused):self.work(raw,Policy((1,5),pause=count))
        self.assertEqual(len(raw.items),22)
        self.assertTrue(all(raw.read("call%03d"%i)["kv12"]["input_class"] is not None for i in range(8)))
        self.assertIsNone(raw.read("call008")["kv12"]["input_class"])
        rest=Policy()
        out=self.work(raw,rest)
        self.assertEqual(out["prescreen"],[1])
        self.assertEqual(rest.calls+22,out["calls"])
        self.assertEqual(set(raw.keys()),{"block020"})
        self.assertNotIn("input_class",repr(raw.read("block020")))
        reread=self.work(raw,Policy())
        self.assertEqual(out["phi"],reread["phi"])
        raw.items["block020"]["prescreen"]=[]
        with self.assertRaises(Fault):self.work(raw,Policy())
    def test_invalid_missing_or_changed_records_stop(self):
        raw=Store()
        with self.assertRaises(Paused):self.work(raw,Policy((1,5),pause=4))
        stored=raw.read("call002")
        for k,v in [("release","c"*64),("input_class",None),("hits",33)]:
            raw.items["call002"]=copy.deepcopy(stored)
            raw.items["call002"]["kv12"][k]=v
            with self.assertRaises(Fault):self.work(raw,Policy())
