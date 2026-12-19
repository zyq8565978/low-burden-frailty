"""Researcher-only local full study entry. Never accept a file, flag or pipe as approval."""
import gc,json,math,os,re,shutil,sys,tempfile,traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import release_full
from vault import Fault,need,digest,encode,safe,Vault,Exclusive
from pausecontrol import Paused,Signal,compute_power

EXPORT=HERE/"G18_NEW_PC_AGGREGATES_ONLY.zip"
STAGE="START"
EXIT=1

def software():
    release=release_full.check()
    need("numpy" not in sys.modules and Path(sys.prefix).resolve()==ROOT/".venv5070","ORIGINAL_PROCESS")
    sys.path.insert(0,str(ROOT/"ESTIMATE_ONLY"))
    import estimate_only as gate
    pair=gate.software()
    receipt=json.loads(gate.EXPORT.read_bytes())
    gate.valid_estimate(pair,receipt)
    approved=json.loads(gate.APPROVED.read_bytes())
    gate.valid_input(pair,approved)
    need(pair.VERSION==gate.SCOPE and gate.HERE==ROOT/"ESTIMATE_ONLY","SOFTWARE_SCOPE")
    return release,gate,pair,receipt,approved

def say(*vals):
    print(*vals,flush=True)

class Reporter:
    def __init__(self,blocks,seconds):
        self.blocks=blocks
        self.total=sum(d.calls for d in blocks)
        self.prefix=[0]
        for b in blocks:self.prefix.append(self.prefix[-1]+b.calls)
        self.done=0
        self.seconds=seconds
        self.recent=[]
    def remaining(self):
        sample=self.recent
        rate=sum(sample)/len(sample) if sample else self.seconds
        return (self.total-self.done)*rate
    def status(self):
        return f"调用 {self.done}/{self.total}  {100*self.done/self.total:.2f}%  |  剩余短批推理约 {self.remaining()/3600:.2f} 小时"
    def __call__(self,kind,*args):
        global STAGE
        if kind=="progress":
            n,self.done=args
            need(0<=n<=len(self.blocks) and self.prefix[n]<=self.done<=self.total,"PROGRESS")
            say("RESUME" if self.done else "NEW_RUN",f"| 完整块 {n}/{len(self.blocks)} |",self.status())
            if self.done==self.total:say("所有短批次已保存，正在复核本机结果。")
            else:say("已保存的调用将按原顺序复用。剩余时间不含暂停、输入复核及原生核对。")
        elif kind in ("native","native_resume"):
            STAGE="LOCAL_NATIVE"
            say("NATIVE_SAVED" if kind=="native" else "NATIVE_RESUMED",f"| 原生批次 {args[0]}/{args[1]}")
        elif kind=="cross":
            STAGE="SHORT_128"
            say("CROSS_MACHINE",args[0],"| 原 32 人跨机分箱单列。五库结果按本机独立报告。")
        elif kind=="replay":
            i,n,total=args
            need(self.prefix[i]+n==self.done and total==self.blocks[i].calls,"RESUME_COUNT")
            say("PARTIAL_RESUME",f"| 第 {i+1} 块恢复 {n}/{total} 次调用，校验后继续。")
        elif kind=="call":
            i,n,total,delta=args
            b=self.blocks[i]
            need(n+self.prefix[i]==self.done+1 and total==b.calls and 1<=n<=total and
                 math.isfinite(delta) and delta>0,"CALL_SEQUENCE")
            self.done+=1
            self.recent=(self.recent+[delta])[-104:]
            if n==1 or n%5==0 or n==total or len(self.recent)==1:
                say("CALL_SAVED",f"| 块 {i+1}/{len(self.blocks)}  {b.db}  块内 {n}/{total}  |",self.status())
        elif kind=="saved":
            i,n=args
            need(self.done==self.prefix[i+1] and n==self.blocks[i].calls,"SAVED_COUNT")
            say("BLOCK_SAVED",f"| 已加密提交 {i+1}/{len(self.blocks)} 块  |",self.status())
        elif kind=="cohort":
            say("COHORT_QC_PASS",args[0])
        else:raise Fault("UNKNOWN_PROGRESS")

def publish(destination,data):
    destination=safe(destination)
    if destination.exists():
        need(destination.read_bytes()==data,"EXISTING_EXPORT_DIFFERS")
        return False
    with tempfile.NamedTemporaryFile(prefix="g18_public_",suffix=".tmp",dir=destination.parent,
                                     mode="wb",delete=False) as f:
        tmp=Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    need(safe(tmp).read_bytes()==data,"PUBLIC_WRITE")
    tmp.rename(destination)    # Windows refuses replacement, even for a concurrent writer.
    need(safe(destination).read_bytes()==data,"PUBLIC_READBACK")
    return True

def failure(stage,exc):
    info=dict(stage=stage,error=type(exc).__name__,code="CHECK_STOP",
              lines=[Path(f.filename).name+":"+str(f.lineno)
                     for f in traceback.extract_tb(exc.__traceback__)[-7:]])
    if isinstance(exc,Fault) and re.fullmatch("[A-Z_0-9]{3,50}",str(exc)):
        info["code"]=str(exc)
    return info

def review(pair,report,control):
    import full_flow
    files=full_flow.contents(report)
    data=full_flow.export_bytes(report)
    control.check()
    if os.path.lexists(EXPORT):
        need(safe(EXPORT).read_bytes()==data,"EXISTING_EXPORT_DIFFERS")
        say("AGGREGATES_ALREADY_EXPORTED",EXPORT)
        return
    say("FULL_LOCAL_COMPLETE | 五库本机复核通过。已保存加密结果。以下仅为可审核的统计汇总。")
    for name,content in files.items():
        control.check()
        say("\n---",name,"---")
        say(content.decode("utf-8-sig"))
    say("审核上方汇总后，按 Y 仅导出本机统计压缩包。按 N 保留加密结果并退出。")
    say("跨机一致性未作整体验收。原始个体与断点不会随包导出。")
    control.check()
    if pair.confirm("Export reviewed five-cohort aggregates only?"):
        control.check()
        publish(EXPORT,data)
        say("AGGREGATES_EXPORTED",EXPORT)
    else:
        say("没有导出。重新打开 08 并完成输入复核可再次审核，已保存的推理无需重算。")

def compute(pair,ref,path,verified,folder,release,receipt,control):
    global STAGE
    import numpy as np
    import torch,setup5070,aggregate as agg,fastengine
    import engine_full as eng
    import full_flow
    from importlib.metadata import version
    from bench5070 import recover_model
    t,q,xt,xq,y,cats,names=verified
    STAGE="ROSTER"
    need(tuple(names)==agg.NAMES and version("tabpfn")=="2.0.9" and
         setup5070.GPU_TORCH==torch.__version__=="2.7.1+cu128" and
         torch.cuda.get_device_name(0)=="NVIDIA GeForce RTX 5070","MODEL_OR_COLUMNS")
    idx,pick=pair.select(t,q)
    actual=pair.fingerprint(t,q,xt,xq,y,cats,idx,pick)
    need(actual==ref["checks"],"EIGHT_CHECKS")
    order=eng.population(q)
    need(np.array_equal(order["CHARLS"][:32],idx),"FIRST_32_ORDER")
    control.check()
    STAGE="PLAN"
    bg=xt[pick]
    blocks=eng.plan(q,xq,bg,order,control)
    need([b.calls for b in blocks if b.db=="CHARLS"][:2]==[52,52],"FIRST_32_GEOMETRY")
    observer=Reporter(blocks,sum(receipt["seconds"])/receipt["calls"])
    say("FULL_PLAN",f"| 5 库，共 {sum(map(len,order.values()))} 人，{len(blocks)} 块，{observer.total} 次短批推理。")
    say("本机加密保存逐人结果和进度。按 Ctrl+C 一次或双击 09 后请等主窗口提示可以关机。")
    runtime=dict(software=release,reference=digest(encode(ref)),inputs=actual,background=pair.ah(pick),
                 device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
                 python=list(sys.version_info[:3]),tabpfn=version("tabpfn"),backend="RTX5070_DEFAULT",
                 numpy=np.__version__,blas="Haswell",policy="AVX2_MEAS_24_2",plan=[b.calls for b in blocks])
    tag=eng.bind(release,runtime,order,xt,xq,y,cats)
    STAGE="OPEN_CHECKPOINT"
    with Vault(folder,tag) as db:
        control.check()
        stored=db.keys()
        saved,left=full_flow.progress(stored,len(blocks))
        if "complete" in stored:
            def scores(_):
                raise Fault("UNEXPECTED_RECOMPUTE")
            say("RECHECK_COMPLETE | 结果已加密保存，重新核验汇总，无需 GPU 推理。")
        else:
            STAGE="RESTORE"
            say("4/5  恢复冻结的 32 个集成成员与原支持集，核对原生预测。")
            model=recover_model(path,ref,xt,y,cats)
            control.check()
            scores=fastengine.Calls(model,float("inf"),torch)
        STAGE="LOCAL_NATIVE"
        say("5/5  五库全量。每次推理后保存，整块通过检查后合并进度。")
        def account():
            need(observer.done==observer.total,"TOTAL_CALLS")
            if "complete" not in stored:
                need(scores.oom==0 and scores.attempts==scores.n() and set(scores.times)<={128,1379,1536}
                     and len(scores.times.get(128,[]))==observer.total-observer.prefix[saved]-left and
                     scores.rows==sum(n*len(vals) for n,vals in scores.times.items()),"SESSION_ACCOUNTING")
        report=full_flow.calculate(q,xq,bg,order,blocks,idx,ref["native"],scores,db,control,observer,
                                   before_commit=account)
        need(observer.total==report["summary"]["calls"],"TOTAL_CALLS")
        control.check()
        return report

def evaluate(gate,pair,diag,ref,columns,old,path,site,skill,approved,folder,release,receipt,control):
    global STAGE
    import cpu_check
    from threadpoolctl import threadpool_limits
    report=dict(status=cpu_check.STOP,stage="START",blocks=0,forms={},attempts=[],tool=cpu_check.RELEASE)
    STAGE="INPUTS"
    say("1/5  正在核验本机数据及原始输入。准备阶段收到暂停请求时，需等当前复核步骤结束。")
    verified=cpu_check.verify_local(pair,diag,ref,columns,old,site,skill,report)
    gate.valid_input(pair,report)
    need(approved==report,"CPU_RESULT_CHANGED")
    control.check()
    STAGE="STRICT_MEASUREMENTS"
    say("2/5  原 8 项通过，正在复核五库当次与历史问卷。")
    import strict_math
    verified=strict_math.stricter(pair,ref,old,site,verified)
    state=strict_math.STATE
    need(state["all_eight"] is True and state["all_current"] is True and state["history"] is True
         and state["exact_fits"]==state["reference_fits"]==37 and state["retained_missing"]==1
         and state["stage"]=="STRICT_INPUTS_OK","STRICT_MEASUREMENTS")
    control.check()
    say("3/5  输入复核通过，正在按冻结名单规划全部计算块。")
    gc.collect()
    os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="2")
    with threadpool_limits(limits=1,user_api="blas"):
        return compute(pair,ref,path,verified,folder,release,receipt,control)

def run(release,gate,pair,receipt,approved,control):
    global STAGE
    STAGE="OPERATOR"
    control.check()
    say("G18  |  五库独立全量。仅供获准研究者在原 Windows 账户、本机离线运行。")
    say("请先断开网络，确认工作区、数据目录和本机缓存不共享、不同步且排除自动索引。")
    say("缓存位置为 %LOCALAPPDATA% 下的 LQR_G18_5070_TIMING 与 LQR_G18_5070_FULL_V1。")
    say("范围为 HRS、ELSA、SHARE、MHAS、CHARLS 的原代表问卷，限留出测试集和中国外部集。")
    say("原模型 A4/BDR、58 列、两个背景、每人四条路径。五库均在本机独立计算，测速不计进度。")
    say("沿用原始输入、CPU 兼容复核、支持集及本机数值检查。跨机 32 人分箱只作单列报告。")
    say("仅在本机用当前账户加密保存逐人结果和断点。完成后由你另行审核汇总，程序不会联网发送。")
    say("确认上述范围和离线条件后按 Y 开始或续跑。按 N 取消。")
    control.check()
    if not pair.confirm("Start or resume the independent local five-cohort run?"):return 3
    control.check()
    STAGE="RELEASE"
    import integrity,repair_core as rc
    need(integrity.console(ROOT) is pair,"CONSOLE_BINDING")
    say("正在检查原始套件、固定软件版本及本机显卡。")
    integrity.verify_kit(ROOT)
    integrity.check(ROOT/"CHECK")
    old=integrity.verify_repair(ROOT/"IRT")
    integrity.validate_report(json.loads((ROOT/"CHECK/COLUMN_RESULT_ONLY.json").read_bytes()))
    sys.path.insert(0,str(ROOT/"CHECK"))
    import compare_new as diag,setup5070
    ref,columns=diag.check_package()
    pair.validate_config(ref)
    need(ref["checkpoint_sha256"]==setup5070.SHA and
         (setup5070.ENV/"G18_READY").read_text("ascii")=="GPU_SMOKE_PASS","GPU_ENVIRONMENT")
    control.check()
    STAGE="RUNTIME"
    path=setup5070.verify_runtime()
    skill=Path(os.environ.get("PIG_SKILL_DIR",Path.home()/".codex/skills/seven-aging-pig-skill")).resolve()
    home=safe(Path(os.environ["LOCALAPPDATA"]))
    site=safe(home/"LQR_G18_5070_TIMING")
    folder=safe(home/"LQR_G18_5070_FULL_V1")
    need(site.is_dir() and (site/"bench.lock").is_file(),"PRIOR_WORKSPACE")
    need(shutil.disk_usage(home).free>3*1024**3,"LOCAL_SPACE")
    for k,v in os.environ.items():
        if k.lower().startswith("onedrive") and v:
            need(not folder.is_relative_to(Path(v)) and not HERE.is_relative_to(Path(v)),"SYNC_LOCATION")
    sys.path.insert(0,str(ROOT/"algo"))
    control.check()
    with Exclusive(site/"bench.lock",existing=True):
        with compute_power():
            cpu=ROOT/"IRT/cpu251"
            need(cpu.resolve()==cpu and (cpu/"torch/__init__.py").is_file(),"CPU_ENVIRONMENT")
            rc.fit_isolated({},ROOT/"sources/lqr_fi_v3/src",cpu)
            control.check()
            report=evaluate(gate,pair,diag,ref,columns,old,path,site,skill,approved,folder,release,receipt,control)
        control.check()
        STAGE="REVIEW"
        review(pair,report,control)
        return 0

def entry():
    global STAGE,EXIT
    STAGE="SOFTWARE"
    try:
        with Signal() as control:
            control.check()
            say("正在校验全量入口与已有软件，请稍候。")
            release,gate,pair,receipt,approved=software()
            def main():
                global EXIT
                try:
                    EXIT=run(release,gate,pair,receipt,approved,control)
                except Paused:
                    EXIT=22
                except Exception as e:
                    say("STOP | 已停止，未自动重试。请保留停止码和行号。")
                    say(json.dumps(failure(STAGE,e),ensure_ascii=False,indent=2))
                    EXIT=1
            return pair.guarded(main) or EXIT
    except Paused:return 22
    except Exception as exc:
        say("STOP",json.dumps(failure(STAGE,exc),ensure_ascii=False,indent=2))
        return 1

if __name__=="__main__":
    raise SystemExit(entry())
