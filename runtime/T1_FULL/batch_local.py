"""Unattended between steps, one interactive confirmation for local review outputs."""
import hashlib,json,os,time,traceback
from pathlib import Path
from pausecontrol import Paused
from vault import private_dir, safe, need
HOME=Path(__file__).resolve().parent
FILE=HOME/'T1_REFERENCE.json'
COMMON={'Figure3.pdf','Figure3.png','Figure4.pdf','Figure4.png','SHAP_58.csv','Figure4_SHAP.csv','analysis.json'}
T1_ONLY={'T1_auroc.csv','T1_subgroups.csv'}

def write_bundle(folder,files):
    need(not folder.exists(),'OUTPUT_EXISTS')
    target=private_dir(folder)
    for name,data in files.items():
        need(Path(name).name==name and type(data)==bytes and len(data)>0,'LOCAL_FILE')
        f=safe(target/name)
        with f.open('xb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        need(hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(data).digest(),'REVIEW_WRITE')
    return target

class ReviewRun:
    def __init__(self,control,prefix='BOTH'):
        need(prefix in ('BOTH','T1_REPLAY'),'REVIEW_SCOPE')
        self.control=control
        root=private_dir(Path(os.environ['LOCALAPPDATA'])/'LQR_T1_FIGURES')
        self.folder=private_dir(root/(prefix+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())))
        self.ready=[]
        print('本次内部审核图表目录', self.folder,flush=True)
    def check(self):self.control.check()
    def save_review(self,kind,files):
        need(kind in ('A4','T1') and kind not in self.ready,'OUTPUT_SCOPE')
        need(set(files)==(COMMON if kind=='A4' else COMMON|T1_ONLY),'LOCAL_OUTPUT_LIST')
        self.check()
        out=write_bundle(self.folder/kind,files)
        self.ready.append(kind)
        print('LOCAL_FIGURES_READY',out,flush=True)
    def status(self,text):
        with safe(self.folder/'status.txt').open('a',encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S')+'  '+text+'\n')
        print(text,flush=True)

def receive(control,file=FILE,delay=time.sleep):
    import bridge
    # Accept only a complete stable version from the dedicated handoff path.
    previous=None
    announced=False
    stable=0
    while True:
        control.check()
        data=None
        try:
            path=safe(file)
            if path.is_file():
                need(path.stat().st_size<5_000_000,'REFERENCE_SIZE')
                data=path.read_bytes()
        except (FileNotFoundError,PermissionError):
            data=None
        if data is not None and data==previous:
            stable+=1
            try:
                obj=json.loads(data)
                bridge.validate(obj)
                need(data==bridge.code_bytes(obj),'REFERENCE_ENCODING')
            except (ValueError,bridge.Stop):
                if stable>=5:raise
            else:
                control.status('REFERENCE_LOADED | SHA-256 '+hashlib.sha256(data).hexdigest())
                return obj
        else:stable=0
        previous=data
        if not announced and data is None:
            control.status('WAITING_FOR_REFERENCE | A4 阶段结束。请保持断网，将本人从旧机取回并核对的 T1_REFERENCE.json 放入 '+str(file.parent)+'。检测到完整文件会自动继续，无需按键。')
            announced=True
        delay(1.)

def chain(control,figures,model,file=FILE,delay=time.sleep):
    from entry import failure
    control.status('1/2 | A4 五队列共 13,396 人，读取已完成的 840 块，生成独立图表。')
    error=False
    try:
        figures()
        need('A4' in control.ready,'A4_OUTPUT_MISSING')
        control.status('A4_READY | 五队列审核图表已保存。')
    except (Paused,KeyboardInterrupt):raise
    except Exception as e:
        # No result is inferred from a failed companion run. Strict T1 uses
        # the independently verified primary training and external rosters.
        error=True
        failure(e)
        control.status('A4_INCOMPLETE | 五队列附图未完成。T1 仍须独立通过全部原有校验。')
    control.check()
    token=receive(control,file,delay)
    control.check()
    control.status('2/2 | 复原 18 国 T1，核对全部旧机预测后才进入 898 块。')
    model(token)
    need('T1' in control.ready,'T1_OUTPUT_MISSING')
    control.status('T1_READY | 主模型结果已保存。' if error else 'BOTH_READY | A4 和 T1 两套图表已分别保存。')
    return 5 if error else 0

def run_all(args,verified,now,hist,path,control,figures,model):
    job=ReviewRun(control)
    try:
        return chain(job,lambda:figures(args,verified,job),lambda ref:model(args,now,hist,path,ref,job))
    except (Paused,KeyboardInterrupt):
        job.status('PAUSED | 已提交部分保留。')
        raise
    except Exception as e:
        lines=[Path(x.filename).name+'@'+str(x.lineno) for x in traceback.extract_tb(e.__traceback__) if x.filename.endswith('.py')]
        job.status('STOP | '+type(e).__name__+' '+' / '.join(lines[-6:])+' | 已保存 '+','.join(job.ready))
        raise
