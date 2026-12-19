"""Offline researcher stage: rebuild current-wave features and V4-R1 roles, not models."""
import ctypes
import importlib.metadata
import json
import os
import sys
from pathlib import Path

OPERATOR_CONFIRMED = False  # set only by the interactive entry point after its local Y
V3, V4 = 'lqr_fi_v3', 'lqr_fi_v4'
R1 = V4 + '/mhas_family_repair_v1'
DBS = ('CHARLS', 'HRS', 'ELSA', 'SHARE', 'MHAS')
CODE = {
    V3+'/src': 'bindings cohort_data private_cache missing_types measurement lqr features',
    V4+'/src': 'human_train budget native_development_roles hrs_scope_asof europe_scope_asof',
    V4+'/dictionary': 'mhas_human_scope',
    V4+'/charls': 'charls_scope native_disjoint native_development',
    V4+'/questionnaires': 'simple_summary',
    V4+'/account_rebuild': 'prepare',
    V4+'/mhas_family_overlap': 'audit',
    R1: 'repair_mhas revision run_researcher',
}
QA = [f'{V3}/outputs/{stem}_{db}.csv' for db in DBS for stem in ('roles','lqr_coverage')]
QA += [f'{V4}/dictionary/{db}_{stem}.json' for db in DBS[1:4]
       for stem in ('as_of_eligibility_audit','native_roles_receipt')]
QA += [V4+'/charls/'+name for name in ('CHARLS_2015_native_role_QA.json',
        'CHARLS_2015_native_developer_QA.json','CHARLS_scope_counts.csv')]
FILES = [f'{d}/{n}.py' for d,names in CODE.items() for n in names.split()]
FILES += [V3+'/manifests/environment.json', V4+'/V4_analysis_contract.json',
          V4+'/mhas_family_overlap/MHAS_family_overlap_shareable.json', R1+'/AMENDMENT_CN.md',
          V4+'/charls/CHARLS_SCOPE_LOCK.md', V4+'/charls/CHARLS_2015_native_role_addendum.md',
          V4+'/charls/CHARLS_2015_native_development_addendum.md', *QA]


def _versions():
    # The migration allows a CPython patch update, not changes to the measurement libraries.
    if sys.version_info[:2] != (3,12):
        raise RuntimeError('Requires Python 3.12 x64')
    for name,expected in [('numpy','2.2.2'), ('scipy','1.15.1'), ('pandas','2.2.3'),
                          ('scikit-learn','1.6.1'), ('pyarrow','18.1.0')]:
        if importlib.metadata.version(name) != expected:
            raise RuntimeError('Measurement library version mismatch: '+name)


def _private_dir(d):
    d.mkdir(parents=True, exist_ok=True)
    k = ctypes.windll.kernel32
    flags = k.GetFileAttributesW(str(d))
    if d.resolve() != d or flags == -1 or not k.SetFileAttributesW(str(d),flags | 0x2000):
        raise RuntimeError('Private directory redirected or indexing exclusion unavailable')


def _roles(root, prep):
    """Recreate only the R1 branch needed by records/labels. No training or release."""
    import revision as rev
    import run_researcher as rr
    old = root/V4
    new = root/rev.BRANCH
    rr.SITE,rr.OLD,rr.NEW = root,old,new
    _private_dir(new/'private')
    for rel in ('src/budget.py','questionnaires/simple_summary.py'):
        rr.fixed(new/rel,(old/rel).read_bytes())
    rr.fixed(new/'src/human_train.py',rev.revised(old/'src/human_train.py','human_train'))
    rr.fixed(new/'src/repair_mhas.py',(root/R1/'repair_mhas.py').read_bytes())
    rr.fixed(new/'src/overlap_audit.py',rev.checked_bytes(old/'mhas_family_overlap/audit.py',rev.AUDIT_SHA))
    rr.fixed(new/'dictionary/MHAS_family_overlap_shareable.json',
             (old/'mhas_family_overlap/MHAS_family_overlap_shareable.json').read_bytes())
    contract = 'V4_analysis_contract.json'
    cfg = json.loads(rev.checked_bytes(old/contract,rev.PINS[contract]).decode('utf-8-sig'))
    cfg['mhas_family_amendment'] = dict(
        version='MHAS_ORIGIN_REF_CAL_TRAIN_R1', original_contract_sha256=rev.PINS[contract],
        group='2012 CUNICAH (=UNHHID)', priority=['measurement_reference','calibrate','train'],
        operation='exclude lower-priority original members only; no reassignment, no outcome used',
        freeze_before_new_performance=True,
        reference_policy='preserve exact previous per-scale contributors, input/order, raw codes and donor pool',
        specification_sha256=prep.digest(root/R1/'AMENDMENT_CN.md'))
    rr.fixed(new/contract,json.dumps(cfg,indent=2,ensure_ascii=False).encode())
    rr.carry_verified_inputs()
    sys.path.insert(0,str(new/'src'))
    import overlap_audit,repair_mhas,human_train as h
    if h.ROOT != new or h.V3 != root/V3:
        raise RuntimeError('Not using the isolated R1 source')
    overlap_audit.SITE = repair_mhas.SITE = root
    repair_mhas.V3 = root/V3
    repair_mhas.run_local(new)
    # Same frozen scientific decisions as V4. Operator consent is never inferred from a file.
    gate = dict(operator_confirmed_local_only=OPERATOR_CONFIRMED, scope_mapping_frozen=True,
                mhas_scope_compatible=True, eligibility_changed=True, charls2018_eligible=False)
    h.put_json(h.PRIVATE/'human_execution_gate.json', gate)
    h.initialize()
    h.provision(h.DEVS)
    for db in DBS:
        h.records(db)
    return h


def run(root,skill):
    from pair5070 import Stop
    if not (OPERATOR_CONFIRMED is True and os.name=='nt' and sys.stdin.isatty() and __debug__):
        raise PermissionError('Requires a fresh local researcher confirmation and enabled checks')
    root,skill = Path(root).resolve(),Path(skill).resolve()
    required = ('scripts/data.py','scripts/platform_runtime.py',
                'data-store/collection.json','data-store/catalog/catalog.sqlite')
    if not all((skill/name).is_file() for name in required):
        raise Stop('Missing local seven-aging-pig-skill data store: '+', '.join(n for n in required if not (skill/n).is_file()))
    os.environ['PIG_SKILL_DIR'] = str(skill)
    sys.path[:0] = [str(root/d) for d in (V3+'/src',V4+'/account_rebuild',V4+'/dictionary',R1)]
    import prepare as prep
    prep.SITE = root
    prep.TOP = Path(__file__).resolve().parent/'sources'
    if prep.TOP.resolve()==root or not all((prep.TOP/name).is_file() for name in QA):
        raise RuntimeError('Need immutable aggregate checks separate from the new private workspace')
    prep.validate_version = _versions
    _versions()
    for rel in (V3+'/private',V4+'/private'):
        _private_dir(root/rel)
    for rel in (V3+'/outputs','reconstruction_receipts'):
        (root/rel).mkdir(parents=True,exist_ok=True)
    from cohort_data import isolate
    isolate()
    import data,measurement
    if Path(data.__file__).resolve() != (skill/'scripts/data.py').resolve() or measurement.ROOT != root/V3:
        raise RuntimeError('Unexpected source or cache path')
    # Fail before any fitting if a migrated installation has only the catalogue.
    from bindings import HARM,NATIVE
    ids = {mapping[db] for db in DBS for mapping in (HARM,NATIVE)}
    ids.update('F13415 F12621 F11760 F13061 F11762 F13393 F08884'.split())
    ids.update('F11763 F11377 F11393 F10976 F10992 F09165 F09158 F13352 F13319 F08831 F08791'.split())
    for fid in sorted(ids):
        print('Checking local source: '+fid,flush=True)
        table = data.table_info(fid)
        for key in ('parquet','missing_tags'):
            if table.get(key) and not data.inside(table[key]).is_file():
                raise Stop('Incomplete local data store: '+fid+' '+key)
    for db in DBS:
        print('Reconstructing and verifying current measurements: '+db,flush=True)
        prep.base(db)
        if db!='MHAS':
            prep.overlays(db)
    import mhas_human_scope
    verdict = root/V4/'dictionary/MHAS_human_eligibility_verdict.json'
    if not verdict.exists():
        mhas_human_scope.human_local_run()
    return _roles(root,prep)
