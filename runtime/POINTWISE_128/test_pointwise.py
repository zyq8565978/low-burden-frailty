"""Reproduce the packed-state failure using only invented rows and a deterministic fake classifier."""
import os,sys,tempfile,unittest,io,contextlib,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"FULL_5070"))
from test_engine import survey,Stopper,quiet
import numpy as np
import engine_full as engine
import fastmath as m
from pausecontrol import Paused
from vault import Vault,Fault

def truth(x):
    p=.31+.05*np.tanh(np.nan_to_num(x[:,0])+.4*np.nan_to_num(x[:,1]))+.04*np.tanh(np.nan_to_num(x[:,11]))
    return np.column_stack([.75-p,np.full(len(p),.25),p])

def sample(n=4):
    q,x,bg=survey()
    idx=engine.population(q)["HRS"][:n]
    rows=x[idx]
    people=q.person.to_numpy()[idx]
    cost=m.work_rows(rows,people,bg,np.arange(58),128)
    b=engine.Block("HRS",1,idx,2*n+1+cost["native_calls"])
    return q,x,bg,b,truth(rows)[:,2]

class Toy:
    def __init__(self,stop_at=None):
        self.effects={}
        self.stop=Stopper()
        self.pause=stop_at
        self.log=[]
        self.fixed_fault=False
        self.hits=0
    def __call__(self,batch):
        code=engine.array_id(batch)
        self.log.append(code)
        if self.pause==len(self.log):self.stop.paused=True
        p=truth(batch)
        for j in self.effects.get(code,()):
            p[j,0]-=.002
            p[j,2]+=.002
        if code==self.fixed_fault:
            self.hits+=1
            if self.hits>1:
                p[0,0]-=.005
                p[0,2]+=.005
        return p

    def perturb(self,inputs,case,who=1,which=None):
        q,x,bg,b,raw=inputs
        ids=b.rows if which is None else b.rows[which]
        D=x[ids]
        people=q.person.to_numpy()[ids]
        cols=np.arange(58)
        z=np.stack([m.probe_states(a,p,bg,cols)[0] for a,p in zip(D,people)])
        pool,paths,mid=m._plan(D,people,bg,cols)
        if case=="PACKED_PROBE":X,reverse,want=z,True,z[who]
        elif case=="mid_repeat_max":X,reverse,want=pool[mid],True,z[who]
        elif case=="endpoint_repeat_max":X,reverse,want=D,False,D[who]
        elif case=="pool_terminal_max":X,reverse,want=pool,False,D[who]
        else:raise ValueError(case)
        seen=0
        def capture(batch):
            nonlocal seen
            pos=np.flatnonzero(np.all((batch==want)|(np.isnan(batch)&np.isnan(want)),axis=1))
            if len(pos):
                self.effects.setdefault(engine.array_id(batch),[]).extend(pos.tolist())
                seen+=len(pos)
            return truth(batch)
        m.score_rows(capture,X,128,bg,"packed",reverse=reverse)
        assert seen>=1
        pads=bg[np.arange(128)%2].copy()
        pads[0]=z[who]
        return engine.array_id(pads)

def expected(inputs):
    q,x,bg,b,raw=inputs
    return m.explain_block(truth,x[b.rows],q.person.to_numpy()[b.rows],bg,np.arange(58),raw,
                           width=128,scheme="fixed",anchors=bg)

class RouteTests(unittest.TestCase):
    def setUp(self):
        import pointwise
        self.mod=pointwise
        temp=tempfile.TemporaryDirectory(dir=HERE,prefix="synthetic_")
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
    def vault(self):
        return Vault(self.root,"a"*64)

    def calc(self,db,inputs,toy,notify=quiet,i=0):
        q,x,bg,b,raw=inputs
        return self.mod.block(i,b,q,x,bg,raw,toy,db,toy.stop,notify)

    def check_result(self,d,inputs):
        ref=expected(inputs)
        for k in ("phi","base","target"):
            np.testing.assert_array_equal(d[k],ref[k])
        np.testing.assert_array_equal(d["donor7"],ref["donor_phi"][:,:,engine.SEVEN])
        self.assertLessEqual(d["mid"],1.e-4)
        self.assertLessEqual(d["repeat"],1.e-4)
        self.assertLess(d["add"],1.e-8)

    def test_original_failure_33_calls_and_pause_resume(self):
        inputs=sample(16)
        q,x,bg,b,raw=inputs
        old=Toy()
        old.perturb(inputs,"PACKED_PROBE",who=11)
        with self.vault() as db:
            with self.assertRaisesRegex(Fault,"PACKED_PROBE"):
                engine.block(16,b,q,x,bg,raw,old,db,old.stop,quiet)
            self.assertEqual(len(old.log),33)
            self.assertEqual(len(db.keys()),33)
        partial=Toy(stop_at=33)
        partial.effects=old.effects
        with self.vault() as db:
            with self.assertRaises(Paused):self.calc(db,inputs,partial,i=16)
            self.assertEqual(len(db.keys()),66)
        resume=Toy()
        resume.effects=old.effects
        with self.vault() as db:
            d=self.calc(db,inputs,resume,i=16)
            self.assertEqual(d["fixed"],[11])
            self.assertEqual(d["rejections"][0]["reason"],"PACKED_PROBE")
            self.assertGreater(d["rejections"][0]["maximum"],m.TOL)
            self.assertEqual(d["calls"],len(old.log+partial.log+resume.log))
            self.assertGreater(d["calls"],b.calls)
            self.assertEqual(db.keys(),{"block016"})
            self.check_result(d,inputs)
        with self.vault() as db:
            done=Toy()
            self.assertEqual(self.calc(db,inputs,done,i=16),d)
            self.assertFalse(done.log)

    def test_false_batch_cannot_survive_repeated_mid_or_endpoint_checks(self):
        for kind in ("mid_repeat_max","endpoint_repeat_max","pool_terminal_max"):
            with self.subTest(case=kind),Vault(self.root/kind,"b"*64) as db:
                inp=sample()
                toy=Toy()
                toy.perturb(inp,kind,who=2)
                d=self.calc(db,inp,toy)
                self.assertEqual(d["fixed"],[2])
                self.assertEqual(d["rejections"][0]["reason"],kind)
                self.assertEqual(d["calls"],len(toy.log))
                self.check_result(d,inp)

    def test_rejected_people_never_return_and_remaining_people_are_rechecked(self):
        inp=sample()
        toy=Toy()
        toy.perturb(inp,"PACKED_PROBE",who=0)
        toy.perturb(inp,"PACKED_PROBE",who=1,which=[1,2,3])
        with self.vault() as db:
            d=self.calc(db,inp,toy)
            self.assertEqual(d["fixed"],[0,2])
            self.assertEqual([e["removed"] for e in d["rejections"]],[[0],[2]])
            self.check_result(d,inp)
            for key,value in (("calls",d["calls"]-1),("fixed",[0]),("packed_plan",44)):
                fake=dict(d,**{key:value})
                with self.assertRaises(Fault):self.mod.validate(fake,inp[3],inp[0],inp[1],inp[2],inp[4])

    def test_every_person_can_route_to_the_original_point_function(self):
        inp=sample(3)
        toy=Toy()
        for who in range(3):toy.perturb(inp,"PACKED_PROBE",who=who)
        with self.vault() as db:
            d=self.calc(db,inp,toy)
            self.assertEqual(d["fixed"],[0,1,2])
            self.check_result(d,inp)

    def test_pointwise_repeat_failure_and_native_failures_are_hard_stops(self):
        inp=sample()
        toy=Toy()
        toy.fixed_fault=toy.perturb(inp,"PACKED_PROBE",who=1)
        with self.vault() as db:
            with self.assertRaisesRegex(Fault,"FIXED_PROBE_REPEAT"):
                self.calc(db,inp,toy)
            self.assertNotIn("block000",db.keys())
        with Vault(self.root/"other","c"*64) as db:
            with self.assertRaisesRegex(Fault,"NATIVE_VS_SHORT_MAX"):
                self.calc(db,(*inp[:-1],inp[-1]+.021),Toy())
            self.assertNotIn("block000",db.keys())

    def test_normal_model_matches_old_entry_call_for_call(self):
        inp=sample(16)
        q,x,bg,b,raw=inp
        a,c=Toy(),Toy()
        with self.vault() as db:
            old=engine.block(0,b,q,x,bg,raw,a,db,a.stop,quiet)
        with Vault(self.root/"new","b"*64) as db:
            new=self.calc(db,inp,c)
        self.assertEqual(a.log,c.log)
        self.assertEqual(new["calls"],b.calls)
        self.assertEqual(new["fixed"],[])
        self.assertEqual(new["rejections"],[])
        for k in old:
            if k!="seconds":self.assertEqual(old[k],new[k])

    def test_precision_failure_outside_context_checks_is_never_downgraded(self):
        inp=sample(2)
        toy=Toy()
        def problem(batch):
            if len(toy.log)==5:
                raise m.ParityError("path_add_max",1.e-6)
            return toy(batch)
        q,x,bg,b,raw=inp
        with self.vault() as db:
            with self.assertRaises(m.ParityError):
                self.mod.block(0,b,q,x,bg,raw,problem,db,toy.stop,quiet)
            self.assertEqual(db.keys(),{engine.key("call",i) for i in range(5)})
        def invalid(batch):
            p=truth(batch)
            p[0,1]=np.nan
            return p
        with self.vault() as db:
            with self.assertRaisesRegex(Fault,"CLASS_PROBABILITY"):
                self.mod.block(0,b,q,x,bg,raw,invalid,db,toy.stop,quiet)
            self.assertNotIn("block000",db.keys())

    def test_only_the_canonical_function_may_resolve_a_rejection(self):
        inp=sample(1)
        toy=Toy()
        toy.perturb(inp,"PACKED_PROBE",who=0)
        with self.vault() as db:
            d=self.calc(db,inp,toy)
            self.assertEqual(d["fixed"],[0])
            self.assertEqual(len(d["rejections"]),1)
            self.check_result(d,inp)
            self.assertEqual(d["mask_states"],236)

    def test_more_than_one_thousand_calls_are_resumable(self):
        inp=sample(6)
        toy=Toy(stop_at=1024)
        for i in range(6):toy.perturb(inp,"PACKED_PROBE",who=i)
        with self.vault() as db:
            with self.assertRaises(Paused):self.calc(db,inp,toy)
            self.assertEqual(len(db.keys()),1024)
            self.assertIn("call1023",db.keys())
        after=Toy()
        after.effects=toy.effects
        with self.vault() as db:
            d=self.calc(db,inp,after)
            self.assertEqual(d["calls"],1024+len(after.log))
            self.assertEqual(d["fixed"],list(range(6)))
            self.assertEqual(db.keys(),{"block000"})
            self.check_result(d,inp)
