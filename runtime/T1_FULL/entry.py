"""Interactive, fixed-context entry. Never treats an environment flag as approval."""
import sys,os,hashlib,json,traceback,msvcrt,socket,re
from pathlib import Path
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
EVENT=r'Local\LQR_T1_ALL_3589_OFFLINE_v1'
FLAGS='HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY TRANSFORMERS_OFFLINE TABPFN_DISABLE_TELEMETRY DO_NOT_TRACK'.split()
def manifest():
    if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.flags.utf8_mode and
            os.name=='nt' and all(os.environ.get(k)=='1' for k in FLAGS)):
        raise RuntimeError('OFFLINE_ENVIRONMENT')
    hashes=json.loads((HOME/'manifest_t1.json').read_bytes())
    if set(hashes)!={p.name for p in HOME.glob('*.py') if not p.name.startswith('test_') and p.name!='synthetic_gpu.py'}:
        raise RuntimeError('SOURCE_LIST')
    for name,checksum in hashes.items():
        f=HOME/name
        if f.resolve()!=f or f.stat().st_nlink!=1 or hashlib.sha256(f.read_bytes()).hexdigest()!=checksum:
            raise RuntimeError('SOURCE_CHANGED')
def offline(*a,**k):raise PermissionError('OFFLINE_MODE')

def confirm(text):
    import ctypes as c
    c.windll.kernel32.FlushConsoleInputBuffer(c.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno())))
    print(text,'按 Y 确认，其他键退出。',flush=True)
    return msvcrt.getwch().lower()=='y'

def old_mode(mode,control):
    import old_source
    phase=Path(os.environ['LQR_ORIGINAL_PHASE']).resolve(strict=True)
    if mode in ('receipt','receipt_curves'):
        print('旧机 T1 核验 | 只读取原始锁、经授权的名单、冻结预测与结局。无推理，不保存逐人值。')
        if mode=='receipt_curves':
            print('确认后先生成可供新机核验的 T1_REFERENCE.json，再补四层 ROC、PR 和 AP。无需模型推理。')
            print('凭据仅含整表与分组校验码、版本、随机盐和模型校验信息，无个人标识和预测值。')
            print('完整曲线坐标仅在旧机加密保存，内部审核图表保存在本机，不自动发送。')
    else:
        print('旧机直接运行 | 先在原授权环境逐行对照，再重算 3589 人全部 SHAP。此入口不会生成跨机凭据。')
    print('请确认已断网，当前为原研究账户，数据和计算目录不共享、不同步。',flush=True)
    if not confirm('授权当前操作。'):return 3
    os.chdir(phase)
    with old_source.frozen(phase) as old:
        control.check()
        import bridge
        bridge.layout(old['cn'])
        if mode in ('receipt','receipt_curves'):
            ref=bridge.make(old)
            bridge.verify_fit(ref,old['cn'],old['fit'],old['weight'])
            bridge.verify_labels(ref,old['cn'],old['labels'])
            bridge.verify_values(ref,old['cn'],old['pred'])
            data=bridge.code_bytes(ref)
            f=HOME/'T1_REFERENCE.json'
            if f.exists():
                ref=json.loads(f.read_bytes())
                bridge.verify_fit(ref,old['cn'],old['fit'],old['weight'])
                bridge.verify_labels(ref,old['cn'],old['labels'])
                bridge.verify_values(ref,old['cn'],old['pred'])
                data=f.read_bytes()
                bridge.need(data==bridge.code_bytes(ref),'REFERENCE_NOT_CANONICAL')
            print('已通过原 T1 锁、逐人名单、结局及五项 AUROC 核验。')
            print('仅含格式版本、随机盐、模型和权重校验码、整表名单和结局校验码、各评分分组校验码、文件校验码。')
            print('无受访者标识、特征、个人预测、标签值或逐人校验码。凭据仅限在获准的两台电脑间离线使用。')
            if not f.exists():
                if mode=='receipt' and not confirm('审核以上内容后保存凭据。'):return 3
                with f.open('xb') as z:z.write(data)
            bridge.need(f.read_bytes()==data,'REFERENCE_WRITE')
            print('REFERENCE_READY',f,flush=True)
            print('SHA-256',hashlib.sha256(data).hexdigest(),flush=True)
            if mode=='receipt_curves':
                control.check()
                print('现在可把核验文件交给新机。旧机继续计算四层 ROC、PR。',flush=True)
                sys.path.insert(0,str(HOME))
                import old_local_outputs
                old_local_outputs.save(old,control)
        else:
            sys.path.insert(0,str(HOME))
            import study
            from pausecontrol import compute_power
            with compute_power():
                tr,xt,xq,names,offset,predict=old_source.native(old)
                raw=predict(xq)
                study.compare_direct(old['cn'],study.score_frame(old['cn'],raw,offset),old['pred'])
                study.study(old['cn'],tr,xt,xq,names,offset,predict,raw,old['labels'],old['fit'],'ORIGINAL',control)
    return 0

def failure(e):
    msg=str(e)
    code=msg if re.fullmatch('[A-Z][A-Z0-9_]{2,65}',msg) and type(e).__name__ in ('Stop','Fault','ValueError','RuntimeError','AuditStop') else 'CHECK_LOCATION'
    frames=[Path(x.filename).name+'@'+str(x.lineno) for x in traceback.extract_tb(e.__traceback__) if x.filename.endswith('.py')]
    print('STOP',type(e).__name__,code,' / '.join(frames[-8:]),flush=True)
    if code in ('T1_FITTED_CORE_MISMATCH','T1_PREDICTION_BOUNDS_NOT_PROVEN'):
        print('无法证明旧机模型与逐人预测一致。未启动 T1 SHAP。可在原机使用 02 入口直接复核。')
    return 1

def worker():
    manifest()
    if not (sys.stdin.isatty() and sys.stdout.isatty() and sys.stderr.isatty() and not sys.argv[1:]):return 3
    import pausecontrol as pc
    socket.socket.connect=socket.socket.connect_ex=socket.create_connection=offline
    mode=os.environ['LQR_TASK_MODE']
    with pc.Signal(EVENT) as control:
        try:
            if mode in ('receipt','receipt_curves','original'):return old_mode(mode,control)
            if mode not in ('primary','companion','both','recover'):return 3
            import new_run
            return new_run.run_mode(mode,control)
        except pc.Paused:return 22

def console():
    manifest()
    import pausecontrol as pc
    if not (sys.stdin.isatty() and sys.stdout.isatty() and not sys.argv[1:]):return 3
    print('按一次 Ctrl+C 可请求暂停。请等待 SAFE_TO_SHUT_DOWN。',flush=True)
    try:
        code=pc.supervise([sys.executable,'-I','-B','-X','utf8',str(HOME/'entry.py')],EVENT)
    except pc.Running:
        print('请勿重复启动，请查看原控制台。');return 4
    if code==22:print('SAFE_TO_SHUT_DOWN | 已暂停。再次运行原入口会先复核模型和预测，再从已保存的块继续。')
    elif code==0:print('SAFE_TO_SHUT_DOWN | 当前操作完成。')
    elif code==5:print('T1 图表已完成，A4 附图仍有问题。请查看本次 status.txt。')
    elif code==3:print('未确认启动或缺少核验凭据。')
    else:print('当前任务未通过，请保留错误码和行号。未自动更改模型或阈值。')
    return code

if __name__=='__main__':
    try:rc=worker()
    except KeyboardInterrupt:rc=3
    except Exception as e:rc=failure(e)
    raise SystemExit(rc)
