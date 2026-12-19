"""A bounded T1 replay under recorded numerical settings only.

No evaluation scores, participant records or test labels are used to choose a fit.
All 32 members must match the original SHA-256 before any prediction.
"""
from contextlib import contextmanager,ExitStack
from pathlib import Path
import gc
from pausecontrol import Paused
from vault import need

# Existing reference and workstation settings. NumPy and SciPy each have
# a separate OpenBLAS DLL. Values are limits on the active library, not
# process environment settings, which can be silently capped at startup.
PROFILES=((1,1),(2,2),(24,2),(24,24),(16,2),(16,16),(24,1),(1,2),(2,1))

@contextmanager
def libraries(profile):
    from threadpoolctl import ThreadpoolController
    ctrl=ThreadpoolController()
    with ExitStack() as stack:
        selected=[]
        for folder,requested in zip(('numpy.libs','scipy.libs'),profile,strict=True):
            paths=[i['filepath'] for i in ctrl.info() if i['internal_api']=='openblas'
                   and Path(i['filepath']).parent.name.lower()==folder]
            need(len(paths)==1,'T1_BLAS_PATH')
            selection=ctrl.select(filepath=paths)
            stack.enter_context(selection.limit(limits=requested,user_api='blas'))
            selected.append((selection,requested))
        for selection,requested in selected:
            meta,=selection.info()
            need(meta['architecture']=='Haswell' and meta['version']=='0.3.28'
                 and meta['num_threads']==requested,'T1_BLAS_SETTINGS')
        yield

@contextmanager
def matched(control,proof,cn,weight,build):
    import bridge
    bridge.validate(proof)
    bridge.need(proof['weight']==weight,'T1_WEIGHT_CHANGED')
    bridge.need(proof['roster']==bridge.roster(cn,bytes.fromhex(proof['salt'])),'T1_KEY_MISMATCH')
    for index,profile in enumerate(PROFILES,1):
        control.check()
        label='NumPy %d / SciPy %d'%profile
        control.status('T1_FIT_CHECK | %d/%d | %s'%(index,len(PROFILES),label))
        with libraries(profile):
            model,fit=build()
            control.check()
            if fit==proof['fit']:
                bridge.verify_fit(proof,cn,fit,weight)
                control.status('T1_FIT_EXACT | '+label+' | 32 个成员的联合指纹与原机完全一致。开始逐人核对。')
                # Keep this same model and context through prediction and
                # explanation. Any downstream failure propagates immediately.
                yield model,fit
                return
            del model
            gc.collect()
            control.status('T1_FIT_DIFFERENT | '+label+' | 未使用该模型预测。')
    control.status('NO_EXACT_FIT | 本轮所有配置均未匹配。未核对预测，未开始 SHAP。请勿重复同一轮。')
    raise bridge.Stop('T1_FITTED_CORE_MISMATCH')

def run(control,primary,args,now,hist,path,proof):
    from batch_local import ReviewRun
    from entry import failure
    job=ReviewRun(control,'T1_REPLAY')
    try:
        job.status('T1_ONLY | 复用旧机凭据，保留已保存的 A4 图表。')
        primary(args,now,hist,path,proof,job,recovery=True)
        need(job.ready==['T1'],'T1_OUTPUT_MISSING')
        job.status('T1_READY | 全部 898 块通过。已保存主模型图表。')
        return 0
    except (Paused,KeyboardInterrupt):
        job.status('PAUSED | 已提交的块保留。')
        raise
    except Exception as exc:
        import re
        code=str(exc)
        if type(exc).__name__ not in ('Stop','Fault','RuntimeError','ValueError') or not re.fullmatch('[A-Z][A-Z_0-9]{2,65}',code):
            code='CHECK_LOCATION'
        job.status('STOP | '+code)
        return failure(exc)
