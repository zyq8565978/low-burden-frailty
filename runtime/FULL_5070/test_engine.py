"""Deterministic fabricated rows and classifiers, using the installed frozen SHAP implementation."""
from pathlib import Path
import sys,tempfile,unittest,os,io,contextlib
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/"algo")]
import numpy as np
import pandas as pd
import aggregate as agg
import fastengine,fastmath as mathlib,bench5070
from vault import Fault,Vault
from pausecontrol import Paused

SOURCES=("HRS","ELSA","SHARE","MHAS","CHARLS")

def survey(sizes=(33,34,35,47,48)):
    rows=[]
    for db,size in zip(SOURCES,sizes):
        split="China" if db=="CHARLS" else "test"
        for i in range(size):
            rows.append([db,db+str(i),"H"+str(i),agg.FORMS[db],split])
        rows.append([db,db+"F","hf","other",split])
        rows.append([db,db+"V","hv",agg.FORMS[db],"validation"])
    q=pd.DataFrame(rows,columns=["db","person","household","family","split"])
    x=np.random.default_rng(13).normal(size=(len(q),58))
    x[::3,25:36]=np.nan
    bg=np.random.default_rng(29).normal(size=(2,58))
    return q,x,bg

def formula(x):
    y=.31+.08*np.tanh(np.nan_to_num(x[:,0])+.5*np.nan_to_num(x[:,1]))
    return np.column_stack([.72-y,np.full(len(y),.28),y])

class Stopper:
    def __init__(self):self.paused=False
    def check(self):
        if self.paused:raise Paused()

class Model:
    def __init__(self,pause_at=None):
        self.log=[]
        self.stop=Stopper()
        self.pause_at=pause_at
    def __call__(self,x):
        self.log.append(x.copy())
        if self.pause_at==len(self.log):self.stop.paused=True
        return formula(x)

def quiet(*args,**kwargs):pass

class EngineTests(unittest.TestCase):
    def setUp(self):
        import engine_full as eng
        self.e=eng
        tmp=tempfile.TemporaryDirectory(dir=ROOT,prefix="synthetic_")
        self.addCleanup(tmp.cleanup)
        self.vault=lambda:Vault(Path(tmp.name),"3"*64)

    def test_eligible_exactly_once_with_tail_and_first_charls(self):
        q,x,bg=survey()
        order=self.e.population(q)
        expected=sum((33,34,35,47,48))
        self.assertEqual(sum(map(len,order.values())),expected)
        sel=np.concatenate(list(order.values()))
        self.assertEqual(len(set(sel)),expected)
        self.assertTrue(q.iloc[sel].split.isin(["test","China"]).all())
        self.assertFalse(q.iloc[sel].family.eq("other").any())
        blocks=self.e.plan(q,x,bg,order,Stopper())
        self.assertEqual(len(blocks),15)
        self.assertEqual([len(b.rows) for b in blocks if b.db=="HRS"],[16,16,1])
        self.assertEqual([len(b.rows) for b in blocks if b.db=="MHAS"],[16,16,15])
        for db in SOURCES:
            np.testing.assert_array_equal(np.concatenate([b.rows for b in blocks if b.db==db]),order[db])
        idx=np.flatnonzero(q.split.isin(["test","China"]) & q.family.eq(q.db.map(agg.FORMS)))
        frozen=fastengine.frozen_order(q,idx,agg.FORMS)
        np.testing.assert_array_equal(order["CHARLS"][:32],frozen["CHARLS"][:32])
        self.assertEqual(sum(4*59*len(b.rows) for b in blocks),46492)
        q.loc[q.index[1],"person"]=q.iloc[0].person
        with self.assertRaises((Fault,ValueError)):self.e.population(q)

    def test_binding_detects_sub_rounding_change_order_and_runtime(self):
        q,x,bg=survey()
        order=self.e.population(q)
        def bind(runtime="first"):
            return self.e.bind("a"*64,runtime,order,bg,x,np.array([1,0]),[0,1])
        key=bind()
        self.assertEqual(len(key),64)
        self.assertNotEqual(key,bind("second"))
        x[0,0]=np.nextafter(x[0,0],np.inf)
        self.assertNotEqual(key,bind())
        x[0,0]=np.nextafter(x[0,0],-np.inf)
        self.assertEqual(key,bind())
        order["HRS"][:2]=order["HRS"][:2][::-1]
        self.assertNotEqual(key,bind())

    def test_native_uses_release_geometry_and_resume(self):
        x=np.column_stack([np.arange(52*1536+1379,dtype=float),np.arange(52*1536+1379,dtype=float)%11])
        x[7,1]=np.nan
        x=np.vstack([x,x[7:8]])
        idx=np.r_[np.arange(29),1536,1537,30000,len(x)-2,len(x)-1]
        with contextlib.redirect_stdout(io.StringIO()):
            ref=bench5070.native_scores(x,idx,formula)
        m=Model(2)
        with self.vault() as v:
            with self.assertRaises(Paused):self.e.native(x,idx,m,v,m.stop,quiet)
            self.assertEqual(v.keys(),{"native000","native001"})
        m=Model()
        with self.vault() as v:
            raw=self.e.native(x,idx,m,v,m.stop,quiet)
            np.testing.assert_array_equal(raw,ref)
            self.assertEqual([len(z) for z in m.log],[1536,1536,1379])
            self.assertEqual(len(v.keys()),4)
            with self.assertRaises(Fault):self.e.native(x,idx,lambda z:formula(-z),v,m.stop,quiet)
        with self.vault() as v:
            with self.assertRaises(Fault):self.e.native(x[:-3],idx[:-2],m,v,m.stop,quiet)

    def test_partial_block_replays_only_saved_calls_and_matches_uninterrupted(self):
        q,x,bg=survey()
        b=self.e.plan(q,x,bg,self.e.population(q),Stopper())[0]
        raw=formula(x[b.rows])[:,2]
        ref=Model()
        with tempfile.TemporaryDirectory(dir=ROOT,prefix="synthetic_") as tmp:
            with Vault(Path(tmp),"1"*64) as v:
                whole=self.e.block(0,b,q,x,bg,raw,ref,v,ref.stop,quiet)
        with self.vault() as v:
            part=Model(7)
            with self.assertRaises(Paused):self.e.block(0,b,q,x,bg,raw,part,v,part.stop,quiet)
            self.assertEqual(len(part.log),7)
            self.assertEqual(len(v.keys()),7)
        with self.vault() as v:
            after=Model()
            resumed=self.e.block(0,b,q,x,bg,raw,after,v,after.stop,quiet)
            self.assertEqual(v.keys(),{"block000"})
            self.assertEqual(len(after.log),len(ref.log)-7)
            np.testing.assert_array_equal(np.stack(part.log+after.log),np.stack(ref.log))
            self.assertEqual(resumed["calls"],len(ref.log))
            self.assertAlmostEqual(np.abs(np.array(resumed["phi"])[:,2:]).sum(),0.)
            for k in ("base","target","phi","donor7","endpoint"):
                np.testing.assert_array_equal(resumed[k],whole[k])
            # Independent hand calculation for this two-variable, two-donor game.
            phi=np.array(resumed["phi"])
            for j,row in enumerate(x[b.rows]):
                expected=[]
                for donor in bg:
                    a=donor.copy();a[0]=row[0]
                    c=donor.copy();c[1]=row[1]
                    y0,y1,y2,y12=formula(np.stack([donor,a,c,row]))[:,2]
                    expected.append([(y1-y0+y12-y2)/2,(y2-y0+y12-y1)/2])
                np.testing.assert_allclose(phi[j,:2],np.mean(expected,axis=0),atol=1e-14,rtol=0)
        with self.vault() as v:
            last=Model()
            done=self.e.block(0,b,q,x,bg,raw,last,v,last.stop,quiet)
            self.assertEqual(len(last.log),0)
            self.assertEqual(done["phi"],whole["phi"])

    def test_poisoned_partial_or_wrong_batch_cannot_be_reused(self):
        q,x,bg=survey()
        b=self.e.plan(q,x,bg,self.e.population(q),Stopper())[0]
        raw=formula(x[b.rows])[:,2]
        part=Model(1)
        with self.vault() as v:
            with self.assertRaises(Paused):self.e.block(0,b,q,x,bg,raw,part,v,part.stop,quiet)
            x[b.rows[0],20]+=1
            part.stop.paused=False
            with self.assertRaises(Fault):self.e.block(0,b,q,x,bg,raw,part,v,part.stop,quiet)
            self.assertEqual(len(part.log),1)
            self.assertNotIn("block000",v.keys())

    def test_exact_native_algorithm_matches_original_16_person_block(self):
        import four
        q,x,bg=survey()
        q=q.assign(age=62,sex=1.,education=2.)
        b=self.e.plan(q,x,bg,self.e.population(q),Stopper())[0]
        raw=formula(x[b.rows])[:,2]
        class Counter(Model):
            def n(self):return len(self.log)
        old=Counter()
        example=four.calculate(old,x[b.rows],q.person.to_numpy()[b.rows],bg,raw,list(agg.SEVEN),q.iloc[b.rows])
        new=Counter()
        with self.vault() as v:
            item=self.e.block(0,b,q,x,bg,raw,new,v,new.stop,quiet)
        self.assertEqual(new.n(),old.n())
        np.testing.assert_array_equal(np.stack(old.log),np.stack(new.log))
        self.assertEqual(example["totals"],agg.block(item["phi"],item["donor7"],agg.SEVEN))
        for name in ("calls","mid","repeat","add"):
            self.assertEqual(item[name],example[name])

    def test_valid_one_person_tail_never_pads_roster(self):
        q,x,bg=survey()
        b=next(b for b in self.e.plan(q,x,bg,self.e.population(q),Stopper()) if len(b.rows)==1)
        raw=formula(x[b.rows])[:,2]
        m=Model()
        with self.vault() as v:
            out=self.e.block(0,b,q,x,bg,raw,m,v,m.stop,quiet)
            self.assertEqual(np.shape(out["phi"]),(1,58))
            self.assertTrue(all(v.shape==(128,58) for v in m.log))
            self.assertLess(len(m.log),52)
            self.assertEqual(len(m.log),b.calls)
            damaged=dict(out,base=[.99999])
            with self.assertRaises(Fault):self.e.validate_block(damaged,b,raw)

    def test_local_qc_still_stops(self):
        q,x,bg=survey()
        b=self.e.plan(q,x,bg,self.e.population(q),Stopper())[0]
        raw=formula(x[b.rows])[:,2]
        m=Model()
        with self.vault() as v:
            with self.assertRaises(Fault):
                self.e.block(0,b,q,x,bg,raw+.021,m,v,m.stop,quiet)
            self.assertNotIn("block000",v.keys())

    def test_invalid_probabilities_never_checkpointed(self):
        q,x,bg=survey()
        b=self.e.plan(q,x,bg,self.e.population(q),Stopper())[0]
        raw=formula(x[b.rows])[:,2]
        with self.vault() as v:
            with self.assertRaises(Fault):
                self.e.block(0,b,q,x,bg,raw,lambda x:np.zeros((128,3)),v,Stopper(),quiet)
            self.assertEqual(v.keys(),set())
