"""Researcher-only local full study entry. Never accept a file, flag or pipe as approval."""
import gc,json,math,os,re,shutil,sys,tempfile,traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import integrity12
import run_full as previous
from vault import Fault,need,digest,encode,safe,Vault,Exclusive
from pausecontrol import Paused,Signal,compute_power

EXPORT=HERE/"G18_NEW_PC_GROUP_AGGREGATES_ONLY.zip"
STAGE="START"
EXIT=1
BRANCH=ACCEL_RELEASE=GROUP_RELEASE=None

def software():
    global BRANCH,ACCEL_RELEASE,GROUP_RELEASE
    GROUP_RELEASE,ACCEL_RELEASE,BRANCH=integrity12.check()
    # Keep the original checks and release identity for protected input binding.
    return previous.software()

def say(*vals):
    print(*vals,flush=True)

class Reporter:
    """Progress = committed blocks. Unlike the original budget, physical call counts can expand."""
    def __init__(self,blocks):
        self.blocks=blocks
        self.size=len(blocks)
        self.committed=self.current=self.total_done=0
        self.expected=None
        self.ready=False
        self.extra=0
        self.accel=None
        self.durations=[]
        self.total_committed=0
        self.boundary=self.legacy_cost=None
        self.base=[0]
        for b in blocks:self.base.append(self.base[-1]+b.calls)
    def forecast(self):
        if not self.durations:return None
        n=self.committed
        cost=sum(self.durations)/len(self.durations)
        baseline=self.base[-1]-self.base[n]
        overhead=0.
        if self.legacy_cost is not None and n>self.boundary:
            excess=self.total_committed-self.legacy_cost-(self.base[n]-self.base[self.boundary])
            overhead=max(0,excess)/(n-self.boundary)
        return (baseline*cost/3600,(baseline+(self.size-n)*overhead)*cost/3600)
    def speed(self):
        if not self.durations:return
        avg=sum(self.durations)/len(self.durations)
        left=""
        if self.expected is not None:
            left=f" | 本块余约 {(self.expected-self.current)*avg/60:.1f} 分钟"
        say("FAST_RATE",f"| 近期含抽检 {avg:.3f} 秒/次 | 计入 {len(self.durations)} 次{left}")
    def __call__(self,kind,*args):
        global STAGE
        if kind=="boundary":
            (self.boundary,)=args
            need(20<=self.boundary<self.size,"SCREEN_START")
            say("GROUP_START",f"| 从第 {self.boundary+1} 块启用输入预检，之前的块保持原方案。")
        elif kind=="baseline":
            start,cost=args
            need(self.boundary==start and type(cost) is int and cost>0,"SCREEN_COST")
            self.legacy_cost=cost
        elif kind=="activated":
            need(args==(self.boundary,) and self.committed==self.boundary and self.current==0,"SCREEN_SWITCH")
            say("GROUP_BOUND",f"| 第 {self.boundary+1} 块开始使用新分组。暂停或关机后请用 12 续跑。")
        elif kind=="screened":
            i,different=args
            need(i==self.committed and self.boundary<=i<self.size and type(different) is bool,"SCREEN_BLOCK")
            if different:say("INPUT_SPLIT",f"| 第 {i+1} 块检测到训练输入差异，相关人员逐人精算。")
            else:say("INPUT_ALIGNED",f"| 第 {i+1} 块固定端点和探针的训练输入一致，继续原合批核验。")
        elif kind=="native_resume":
            need(args==(53,53),"NATIVE_COUNT")
            say("NATIVE_RESUMED | 原生批次 53/53，已复测并核验。")
        elif kind=="cross":
            STAGE="RESUME_CHECK"
            say("CROSS_MACHINE",args[0],"| 跨机分箱单列，保持新机独立口径。")
        elif kind=="verified":
            say("PRIOR_STOP_VERIFIED | 第 17 块原停止原因已确认。保留前 16 块和全部有效断点。")
        elif kind=="progress":
            n,c,pending,seconds=args
            need(not self.ready and 0<=n<=self.size and c>0 and pending>=0 and seconds>0,"PROGRESS")
            self.committed=n
            self.total_committed=c
            self.total_done=c+pending
            self.current=pending
            self.ready=True
            STAGE="SHORT_128"
            say("RESUME",f"| 已核验 {n}/{self.size} 块 | 完整块累计调用 {c} | 待合并调用 {pending}")
        elif kind=="replay":
            i,n=args
            need(i==self.committed and n==self.current,"RESUME_COUNT")
            say("PARTIAL_RESUME",f"| 第 {i+1} 块重放 {n} 次已保存调用，核对输入后继续。")
        elif kind=="rejected":
            i,reason=args
            need(self.ready and i==self.committed,"REJECT_COUNT")
            STAGE="RECHECK_PACKING"
            say("PACKED_DISCARDED",f"| 第 {i+1} 块 | {reason} | 该合批结果作废，其余人重新核验。")
        elif kind=="pointwise":
            i,expected=args
            need(i==self.committed and type(expected) is int and 1<=expected<=8192,"POINT_PLAN")
            self.expected=expected
            if self.accel is not None:self.accel.challenge()
            STAGE="POINTWISE_128"
            say("POINTWISE",f"| 第 {i+1} 块按原固定 128 行逐人精算，本块共需 {expected} 次调用，已保存 {self.current} 次。")
        elif kind=="call":
            i,n,delta=args
            need(self.ready and i==self.committed and n==self.current+1 and
                 math.isfinite(delta) and delta>0,"CALL_SEQUENCE")
            self.current=n
            self.total_done+=1
            self.extra+=1
            # Exclude cold setup and startup shadows, retain recurring control checks.
            if self.extra>3:
                self.durations.append(delta)
                if len(self.durations)>512:del self.durations[0]
            if self.extra in (10,25) or self.extra%50==0:self.speed()
            if n==1 or n%5==0 or self.extra==1 or n==self.expected:
                shown=str(n) if self.expected is None else f"{n}/{self.expected}"
                say("CALL_SAVED",f"| 块 {i+1}/{self.size}  {self.blocks[i].db}  块内 {shown} | 实际累计 {self.total_done} 次 | 已加密保存")
        elif kind=="saved":
            i,n=args
            need(i==self.committed and n==self.current and (self.expected is None or self.expected==n),"BLOCK_COUNT")
        elif kind=="committed":
            done,total,seconds=args
            need(done==self.committed+1 and total==self.total_done and 0<seconds and math.isfinite(seconds),
                 "COMMIT_COUNT")
            self.committed=done
            self.current=0
            self.expected=None
            STAGE="SHORT_128"
            self.total_committed=total
            if self.accel is not None:self.accel.challenge()
            say("BLOCK_SAVED",f"| 已提交 {done}/{self.size} 块 {100*done/self.size:.2f}% | 实际累计 {total} 次")
            self.speed()
            if len(self.durations)>=8 and done<self.size:
                base,hist=self.forecast()
                if self.legacy_cost is not None and done-self.boundary>=5:
                    say("ETA_SCENARIOS",f"| 无新增精算约 {base:.1f} 小时 | 按新分组 {done-self.boundary} 块均值约 {hist:.1f} 小时")
                else:
                    say("ETA_EARLY",f"| 无新增精算约 {base:.1f} 小时 | 新分组尚不足 5 块，暂不外推返工时间。")
                say("仅估短批推理，精算频率可能变化，不含暂停和重启准备。")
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
    if getattr(exc,"check",None) in ("endpoint_repeat_max","mid_repeat_max","pool_terminal_max","path_add_max","additivity_max"):
        info["code"]=exc.check.upper()
    return info

def review(pair,report,control):
    import group_report as full_flow
    files=full_flow.contents(report)
    data=full_flow.export_bytes(report)
    control.check()
    if os.path.lexists(EXPORT):
        need(safe(EXPORT).read_bytes()==data,"EXISTING_EXPORT_DIFFERS")
        say("AGGREGATES_ALREADY_EXPORTED",EXPORT)
        return
    say("FULL_LOCAL_COMPLETE | 最终采纳结果已通过本机复核。已拒绝的合批结果单列。请审核以下统计汇总。")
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
        say("没有导出。重新打开 12 并完成输入复核可再次审核，已保存的推理无需重算。")

def compute(pair,ref,path,verified,folder,release,receipt,control):
    global STAGE
    import numpy as np
    import torch,setup5070,aggregate as agg,fastengine
    import engine_full as eng
    import group_flow,audit12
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
    need(len(blocks)==840 and sum(b.calls for b in blocks)==45095 and
         sum(b.calls for b in blocks[:16])==869 and blocks[16].calls==56 and
         blocks[16].db=="HRS" and blocks[16].part==4,"LEGACY_COVERAGE")
    observer=Reporter(blocks)
    say("FULL_PLAN | 原 840 块与名单一致。逐人精算会增加调用，实际进度按完整块计算。")
    say("本机加密保存逐人结果和进度。按 Ctrl+C 一次或双击 09 后请等主窗口提示可以关机。")
    runtime=dict(software=release,reference=digest(encode(ref)),inputs=actual,background=pair.ah(pick),
                 device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
                 python=list(sys.version_info[:3]),tabpfn=version("tabpfn"),backend="RTX5070_DEFAULT",
                 numpy=np.__version__,blas="Haswell",policy="AVX2_MEAS_24_2",plan=[b.calls for b in blocks])
    tag=eng.bind(release,runtime,order,xt,xq,y,cats)
    STAGE="OPEN_CHECKPOINT"
    need(folder.is_dir() and safe(folder/"state.db").is_file() and
         safe(folder/"initialized.v1").is_file(),"REQUIRE_ORIGINAL_CHECKPOINT")
    with Vault(folder,tag) as db:
        control.check()
        stored=db.keys()
        group_flow.plan(db,len(blocks),BRANCH,GROUP_RELEASE)
        accelerator=None
        if "complete" in stored:
            def scores(_):
                raise Fault("UNEXPECTED_RECOMPUTE")
            say("RECHECK_COMPLETE | 结果已加密保存，重新核验汇总，无需 GPU 推理。")
        else:
            STAGE="RESTORE"
            say("4/5  恢复冻结的 32 个集成成员与原支持集，核对原生预测。")
            model=recover_model(path,ref,xt,y,cats)
            control.check()
            from score12 import Accelerated
            accelerator=Accelerated(model,bg,control,say)
            observer.accel=accelerator
            scores=fastengine.Calls(accelerator,float("inf"),torch)
        STAGE="LOCAL_NATIVE"
        say("5/5  五库全量。每次推理后保存，整块通过检查后合并进度。")
        tracked=audit12.Audit(db,accelerator,ACCEL_RELEASE,GROUP_RELEASE)
        def account(new_calls):
            tracked.verify_total(observer.total_done)
            need(observer.ready and observer.committed==len(blocks) and
                 observer.extra==new_calls,"TOTAL_CALLS")
            if "complete" not in stored:
                need(accelerator.calls==new_calls and scores.oom==0 and scores.attempts==scores.n() and set(scores.times)<={128,1379,1536}
                     and len(scores.times.get(128,[]))==new_calls and scores.n()==new_calls+1 and
                     scores.rows==sum(n*len(vals) for n,vals in scores.times.items()),"SESSION_ACCOUNTING")
        try:
            report=group_flow.calculate(q,xq,bg,order,blocks,idx,ref["native"],scores,tracked,control,observer,
                                        BRANCH,GROUP_RELEASE,before_commit=account)
        finally:
            if accelerator is not None:accelerator.close()
        totals=tracked.totals
        say("ENGINE_TOTALS",f"| 既有调用 {totals['old']} | 加速调用 {totals['fast']} | 双算核对 {totals['check']} | 原算法 {totals['revert']+totals['raw']}")
        say("调用按原方案逻辑批次统计，额外对照计入用时。本机加密记录各块推理方式。")
        need(observer.total_done==report["summary"]["calls"],"TOTAL_CALLS")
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
    say("G18 GROUP 12  |  五库独立全量续跑。仅供获准研究者在原 Windows 账户、本机离线运行。")
    say("请先断开网络，确认工作区、数据目录和本机缓存不共享、不同步且排除自动索引。")
    say("缓存位置为 %LOCALAPPDATA% 下的 LQR_G18_5070_TIMING 与 LQR_G18_5070_FULL_V1。")
    say("范围为 HRS、ELSA、SHARE、MHAS、CHARLS 的原代表问卷，限留出测试集和中国外部集。")
    say("原模型 A4/BDR、58 列、两个背景、每人四条路径。五库均在本机独立计算，测速不计进度。")
    say("沿用原始输入、CPU 兼容复核、支持集及本机数值检查。跨机 32 人分箱只作单列报告。")
    say("先核对原版已提交的块、当前断点和原生批次，按原顺序继续。")
    say("整批拒用超差的合批结果。超差者全部 58 项逐人固定 128 行重算，其余人重新核验。")
    say("本机阈值保持原值。仅对最终采纳结果判定通过，失败合批单列。")
    say("仅从未开始的新块预检。前 20 块及正在计算的原版分组不变。以后请使用 12 续跑。")
    say("只看原固定端点和探针的训练输入。两次均属于最常见稳定类型的人进入原合批核验，")
    say("平局取冻结顺序靠前的稳定类型。其余人直接逐人精算。分组改变可能引起数值细微变化。")
    say("12 版只在内存中复用训练编码逐字节相同的计算。加密断点记录分组和引擎版本。")
    say("首次三次、首次不同布局、每块首个新调用及之后每 128 次与原模型对照。原始复核保留。")
    say("不匹配时弃用该次加速结果，退回原算法。已加速后发现严重偏差则停止。")
    say("仅在本机用当前账户加密保存逐人结果和断点。完成后由你另行审核汇总，程序不会联网发送。")
    say("确认上述范围和离线条件后按 Y 开始或续跑。按 N 取消。")
    control.check()
    if not pair.confirm("Resume with checked training K/V reuse and input screening only for new blocks?"):return 3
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
            say("正在校验新旧入口和已有软件，请稍候。")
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
