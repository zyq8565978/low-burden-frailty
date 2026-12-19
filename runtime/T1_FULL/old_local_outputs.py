"""Old computer only. Keep exact ROC and PR coordinates protected by Windows DPAPI."""
import os,time,hashlib
from pathlib import Path
from vault import safe,private_dir,protect,need
from batch_local import write_bundle

def save(old,control):
    import old_curves
    control.check()
    complete,review=old_curves.build(old)
    base='T1_frozen_roc_pr'
    need(set(complete)=={base+'_points.csv'} and set(review)=={base+'_summary.csv',base+'.png',base+'.pdf'},'CURVE_SCHEMA')
    content=complete[base+'_points.csv']
    control.check()
    parent=private_dir(Path(os.environ['LOCALAPPDATA'])/'LQR_T1_ORIGINAL_CURVES')
    out=private_dir(parent/(time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())))
    path=safe(out/(base+'_points.csv.dpapi'))
    sealed=protect(content)
    with path.open('xb') as f:
        f.write(sealed)
        f.flush()
        os.fsync(f.fileno())
    need(protect(path.read_bytes(),True)==content,'CURVE_ENCRYPTION')
    print('LOCAL_POINTS_VERIFIED | 四层精确坐标仅在本机加密保存。',flush=True)
    control.check()
    local=write_bundle(out/'review_only',review)
    print('CURVES_READY | 旧机内部审核图表目录',local,flush=True)
    print('请仅在审核并获得披露许可后使用 review_only 中的汇总。完整加密坐标请留在原机。',flush=True)
    return local
