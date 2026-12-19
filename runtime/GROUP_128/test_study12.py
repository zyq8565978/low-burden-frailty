"""Five fictitious cohorts. Exercise a legacy K=16+33 STOP, strict recovery and reviewed aggregate design."""
from test_pointwise import *
del RouteTests
import csv,json,zipfile,io
import pandas as pd
import pair5070,full_flow

def fixture():
    q,x,bg=survey((80,64,64,64,80))
    q["person"]="SYNTHETIC_DO_NOT_RELEASE_"+q.person
    N=52*1536+1379
    extra=pd.DataFrame(dict(db="HRS",person="extra",family="not_eligible",split="validation",household="hm"),
                       index=np.arange(N-len(q)))
    q=pd.concat([q,extra],ignore_index=True)
    data=np.zeros((N,58))
    data[:len(x)]=x
    order=engine.population(q)
    ix=np.concatenate(list(order.values()))
    rank=np.arange(len(ix))
    ranks=np.empty(N,dtype=int)
    ranks[ix]=(rank%53)*1536+rank//53
    ranks[np.setdiff1d(np.arange(N),ix)]=np.setdiff1d(np.arange(N),ranks[ix])
    data[:,0]=ranks*4/N-2
    blocks=engine.plan(q,data,bg,order,Stopper())
    assert len(blocks)==22 and blocks[16].db=="HRS"
    idx=order["CHARLS"][:32]
    anchor=pair5070.probability_check(np.full(32,.02))
    return q,data,bg,order,blocks,idx,anchor


from pathlib import Path
from test_grouping import Policy,Store
from test_screen import InputDecision
del InputDecision
import resume_flow,evidence11
home=Path(__file__).resolve().parent
BRANCH="2"*64
FAST="3"*64
GROUP="4"*64

class Study(unittest.TestCase):
    def test_legacy_boundary_and_pinned_group_entry(self):
        import group_flow as gf
        db=Store()
        db.items={engine.key("native",i):{} for i in range(53)}
        db.items.update({engine.key("block",i):{} for i in range(19)})
        db.items.update({engine.key("call",i):{} for i in range(47)})
        db.items[resume_flow.MARK]=dict(protocol=gf.pw.PROTOCOL,release=BRANCH,legacy_blocks=16,reason="PACKED_PROBE",blocked=[5])
        self.assertEqual(gf.plan(db,840,BRANCH,GROUP),20)
        self.assertEqual(gf.plan(db,840,BRANCH,GROUP),20)
        db.items["block019"]={}
        for i in range(47):db.items.pop(engine.key("call",i))
        self.assertEqual(gf.plan(db,840,BRANCH,GROUP),20)
        db.items["call000"]={}
        self.assertEqual(gf.plan(db,840,BRANCH,GROUP),21)
        db.items[gf.MARK]=gf.commitment(20,BRANCH,GROUP)
        self.assertEqual(gf.plan(db,840,BRANCH,GROUP),20)
        with self.assertRaises(Fault):resume_flow.progress(db.keys(),840)
        with self.assertRaises(Fault):gf.plan(db,840,BRANCH,"5"*64)
        for name,value in (("start",19),("start",21),("start",True),("release","0"*64),("bad",1)):
            db.items[gf.MARK]=dict(gf.commitment(20,BRANCH,GROUP),**{name:value})
            with self.assertRaises(Fault):gf.plan(db,840,BRANCH,GROUP)
    def test_encrypted_11_to_12_partial_and_reviewed_aggregate(self):
        import audit12,group_flow as gf,group_report
        data=fixture()
        q,x,bg,order,blocks,anchor,old=data
        b=blocks[16]
        toy=Toy()
        toy.perturb((q,x,bg,b,truth(x[b.rows])[:,2]),"PACKED_PROBE",who=5)
        with tempfile.TemporaryDirectory(dir=home,prefix="synthetic_") as tmp:
            def conn():return Vault(Path(tmp),"7"*64)
            with conn() as db:
                with self.assertRaisesRegex(Fault,"PACKED_PROBE"):full_flow.calculate(*data,toy,db,toy.stop,quiet)
                m11=Policy()
                m11.base.effects=toy.effects
                audit=evidence11.Audit(db,m11,FAST)
                def wait20(kind,*vals):
                    if kind=="call" and vals[:2]==(19,5):m11.control.paused=True
                with self.assertRaises(Paused):
                    resume_flow.calculate(*data,m11,audit,m11.control,wait20,BRANCH)
                self.assertEqual(resume_flow.progress(db.keys(),22),(19,5))
                saved={k:db.read(k) for k in db.keys() if k.startswith("block")}
                self.assertEqual(len(saved),19)
                first=db.read("call002")
                self.assertIn("kv11",first)
            def run(db,stop=None):
                m12=Policy()
                m12.base.effects=toy.effects
                audited=audit12.Audit(db,m12,FAST,GROUP)
                tasks=[]
                def predict(batch):
                    p=m12(batch)
                    if len(batch)==128:
                        tasks.append(1)
                        if m12.check_inputs:
                            j=len(audited.record)
                            m12.screen_token=("a" if j in (3,19) else "b")*64
                    return p
                def show(kind,*vals):
                    if kind=="call" and vals[:2]==stop:m12.control.paused=True
                def check(n):
                    self.assertEqual(len(tasks),n)
                d=gf.calculate(*data,predict,audited,m12.control,show,BRANCH,GROUP,before_commit=check)
                audited.verify_total(d["summary"]["calls"])
                return d
            with conn() as db:
                with self.assertRaises(Paused):run(db,(19,8))
                self.assertEqual(db.read("call002"),first)
                self.assertNotIn(gf.MARK,db.keys())
                self.assertEqual(gf.plan(db,22,BRANCH,GROUP),20)
            with conn() as db:
                with self.assertRaises(Paused):run(db,(20,4))
                self.assertIn(gf.MARK,db.keys())
                self.assertEqual(gf.plan(db,22,BRANCH,GROUP),20)
                self.assertNotIn("prescreen",db.read("block019"))
                self.assertEqual(db.read("block019")["calls"],blocks[19].calls)
                with self.assertRaises(Fault):gf.plan(db,22,BRANCH,"c"*64)
            with conn() as db:
                d=run(db)
                self.assertEqual(gf.progress(db.keys(),22),(22,0))
                self.assertEqual(db.read("block020")["prescreen"],[3])
                self.assertEqual(db.read("block021")["fixed"],[3])
                self.assertEqual(saved,{k:db.read(k) for k in saved})
                self.assertEqual(d,run(db))
            summary=d["summary"]
            self.assertEqual(summary["first_screened_block"],21)
            self.assertEqual(summary["prescreen_fixed_band"],"1-9")
            self.assertEqual(summary["fixed_people_band"],"1-9")
            self.assertFalse(summary["cross_machine_equivalence_claimed"])
            self.assertEqual(summary["native_32_vs_old"],"INCONCLUSIVE")
            blob=group_report.export_bytes(d)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                self.assertEqual(len(z.namelist()),5)
                self.assertEqual(json.loads(z.read("SUMMARY.json")),summary)
                self.assertIn("预检",z.read("README_CN.txt").decode("utf-8-sig"))
                for name in z.namelist():
                    raw=z.read(name)
                    self.assertNotIn(b"SYNTHETIC_DO_NOT_RELEASE",raw)
                    self.assertNotIn(b"input_class",raw)
                    self.assertNotIn(b"input_groups",raw)
                    self.assertNotIn(b"kv12",raw)
            for k,v in (("first_screened_block",20),("first_screened_block",23),("prescreen_fixed_band","1"),("unexpected",2)):
                altered=copy.deepcopy(d)
                altered["summary"][k]=v
                with self.assertRaises(Fault):group_report.export_bytes(altered)
