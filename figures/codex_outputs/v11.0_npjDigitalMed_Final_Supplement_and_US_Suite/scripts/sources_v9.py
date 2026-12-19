"""Figure 1, v9. Read only local, released aggregate tables.

The chart called Overall uses the overseas pool only. An observation is
a questionnaire row. A participant may have multiple questionnaire rows.
"""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import csv
import hashlib
import io
import math
import openpyxl

BASE = Path(__file__).resolve().parents[3]
DATA = (BASE / 'data').resolve()
PINS = {
    "06_角色总表.csv": [
        "data/Fig1_Architecture_Refs/06_角色总表.csv",
        "51c3aa12b256c8c7f33e6b9d81599ba57d30b8337c3fb763f19f8015334c356b"
    ],
    "08_样本与定义.csv": [
        "data/Fig1_Architecture_Refs/08_样本与定义.csv",
        "65733169c1a54b9e714dbaf07d89f19d880a6ad8106fb4946cc1f37f516d89a6"
    ],
    "10_题组与原题.csv": [
        "data/Fig1_Architecture_Refs/10_题组与原题.csv",
        "4fc49508cc54cf6b1af431b62246e8f5a2e8debf44225c6da206bfd0c1607c21"
    ],
    "16_复现口径.md": [
        "data/Fig1_Architecture_Refs/16_复现口径.md",
        "f68eec40f6757bb95823a9aa09892eaf60d71e43c610d7ffd31875b4172c327b"
    ],
    "A4_subgroups.csv": [
        "data/Companion_5Cohort_S3_S5/A4_subgroups.csv",
        "a170149e53ade72ce9358a1b77826e8c0b9bc48a8149183a4a6bc81ba87e8a13"
    ],
    "A_contribution.csv": [
        "data/Fig6_GameTheory_and_Innovations/A_contribution.csv",
        "92b58da78ebffb92addeb3da6514a796ddc62ba71a5f251c44ed4d246d29f454"
    ],
    "B_MHAS_timing.csv": [
        "data/Supplementary_Suite/20_前访预测/B_MHAS_timing.csv",
        "3014b950b2c7ed714f0f402dd4bfc34f01ffc536b8589c19df1f5a30952d9213"
    ],
    "C9_bins.csv": [
        "data/Supplementary_Suite/C9_bins.csv",
        "173ddd92e0b09fa43534509fce71586ff65794145926f604913cfb81d01fbe69"
    ],
    "C9_local10_comparison.csv": [
        "data/Supplementary_Suite/30_配套实验/C9_local10_comparison.csv",
        "255cbfdf3e471645a51234f7f0e6bb5ec434b5eef72fe8d624a8fa2a1c35d36b"
    ],
    "C_budget.csv": [
        "data/Fig6_GameTheory_and_Innovations/C_budget.csv",
        "776d1a410529cf424ffc8e7552125b85601eca6406106835307b2702b7b97786"
    ],
    "C_paired.csv": [
        "data/Fig6_GameTheory_and_Innovations/C_paired.csv",
        "db9d6fc4fc653fb7d649de9e5ffbe67f7dff8cf24cf847b1fbb7990d917e4f8e"
    ],
    "C_selection.csv": [
        "data/Fig6_GameTheory_and_Innovations/C_selection.csv",
        "2911f9987c6f7f38cd6faa0ab9d92c1c9691c4d90c02b192aa52461ded4b0b9b"
    ],
    "ELSA_time.csv": [
        "data/Supplementary_Suite/20_前访预测/ELSA_time.csv",
        "dc3ff7c6f2e9832e977dcd6a5cd096ed17473c00166a1a0c5d21ae85a3e9336d"
    ],
    "FINAL_T1_METHOD_LOCK.md": [
        "data/Supplementary_Suite/10_T1主模型/FINAL_T1_METHOD_LOCK.md",
        "bb32d15ddebff694f5c108e650b82b7b7300233bf6744f3e4b4fd2666ce36a83"
    ],
    "HRS_time.csv": [
        "data/Supplementary_Suite/20_前访预测/HRS_time.csv",
        "5e3a13f68cc8f4c42f2368be4c11ebff04b7f88a56cc2cd204d90cf3329bd1f7"
    ],
    "S1_training_and_calibration_roles.csv": [
        "data/Supplementary_Suite/10_T1主模型/S1_training_and_calibration_roles.csv",
        "137ab196311d17157bcfb979017e00fabcff9134205256600b1a0e247bbf1af5"
    ],
    "SHARE_verified_time.csv": [
        "data/Supplementary_Suite/20_前访预测/SHARE_verified_time.csv",
        "b1db003789e0d3180de26577ed637de2974eabd3c8caa450405522f472da0475"
    ],
    "T1_capacity.csv": [
        "data/Supplementary_Suite/12_个人校准与复评/T1_capacity.csv",
        "65e417b43618297bbf1115d398b0aa7762bab59808b05d596fdbb51f5088bc0a"
    ],
    "T1_development_miss_tolerance.csv": [
        "data/Supplementary_Suite/12_个人校准与复评/T1_development_miss_tolerance.csv",
        "fb1cea2d1db22d0fbdb68c6c8a5563726c19bc366d3d32ec377e249553aa5057"
    ],
    "T1_roles.csv": [
        "data/Supplementary_Suite/11_问卷与测量/T1_roles.csv",
        "790b2292ad5164303bc0b89dfa81fc26de379b85393c0abe7a571624fe2eb063"
    ],
    "T1_training_source_CIs.csv": [
        "data/Supplementary_Suite/12_个人校准与复评/T1_training_source_CIs.csv",
        "7abdb50eb80191f535a58c40281883f59366aad2b26a15b292d8d7d7b5fa7599"
    ],
    "fig_03_data.xlsx": [
        "data/FiveCohort_Main_Fig3_4_5/fig_03_data.xlsx",
        "5165a35785531af9d5aa06851295346f55a2c73b9cc09a10b1473dd2100ddb97"
    ],
    "game_coalition_performance.csv": [
        "data/Fig6_GameTheory_and_Innovations/game_coalition_performance.csv",
        "dab8967632d83b1a974f92e21e464dae862993370d894dd05459a7dae125ced0"
    ],
    "prospective_increment.csv": [
        "data/Supplementary_Suite/20_前访预测/prospective_increment.csv",
        "b2c468e7d2f8433840b2c37f7b3c295246cebce7946f3044ad6a0ca5df480ab5"
    ],
    "prospective_vs_concurrent.csv": [
        "data/Supplementary_Suite/20_前访预测/prospective_vs_concurrent.csv",
        "d1cbdacfad21ebff890d22520edf7d42280a85df2887dcb1f1e4d968b3315bd3"
    ],
    "published_FI30_crosswalk.csv": [
        "data/Fig1_Architecture_Refs/published_FI30_crosswalk.csv",
        "149713513af014d1d7169edf23a9707b44375d317752d75156ab2a45151ca698"
    ]
}
COHORTS = ('HRS','ELSA','SHARE','MHAS','CHARLS')
UNIT = 'equal_questionnaire_raw'

def require(condition, label):
    if not condition:
        raise ValueError('Figure 1 source audit: ' + label)

def one(rows, **fields):
    selected = [r for r in rows if all(r[k] == v for k,v in fields.items())]
    require(len(selected) == 1, 'unique selection for ' + str(fields))
    return selected[0]

def interval(row):
    v = [float(row[k]) for k in ('estimate','lower95','upper95')]
    require(v[1] <= v[0] <= v[2] and int(row.get('valid', row.get('valid_draws'))) == 1000, 'interval, 1,000 resamples')
    return v

def band(text):
    lo,hi = map(int,text.split('-'))
    require(hi - lo == 99, 'hundred-person reporting band')
    return [lo,hi]

def fmt(v, dp=3):
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-dp),rounding=ROUND_HALF_UP))

def load():
    hashes = {}
    def fetch(name):
        rel, pin = PINS[name]
        path = (BASE/rel).resolve()
        require(path.is_relative_to(DATA) and path.name == name, 'source location')
        buf = path.read_bytes()
        hashes[rel] = hashlib.sha256(buf).hexdigest()
        require(hashes[rel] == pin, 'SHA-256 ' + rel)
        return buf
    def table(name):
        return list(csv.DictReader(io.StringIO(fetch(name).decode('utf-8-sig'))))

    # One scale for each unique cohort/family pair, including shared
    # families. The pooled national role bands are independent releases.
    form_map = table('10_题组与原题.csv')
    counts = Counter(r['source'] for r in form_map)
    require(len({(r['source'],r['family']) for r in form_map}) == len(form_map) == 27, 'unique forms')
    require([counts[k] for k in COHORTS] == [13,6,3,3,2], 'five form counts')
    roles = table('T1_roles.csv')
    arm = table('S1_training_and_calibration_roles.csv')
    require(len(arm)==19 and len({r['arm'] for r in arm})==19 and
            sum(r['arm'].startswith('SHARE-') for r in arm)==15 and
            all(r['input']=='BDR' and r['scenario']=='A_country_matched' and
                r['status']=='ok' and r['representation']=='T1' for r in arm), '18 countries and pooled')
    ledger, by_role = [], {}
    for k in COHORTS:
        by_role[k] = {}
        for role in (('external',) if k=='CHARLS' else ('train','calibrate')):
            s = one(roles, source=k, T1_role=role, unit='unique_people_any_form')['denominator_band']
            by_role[k][role] = band(s)
            if k in ('HRS','ELSA','MHAS'):
                field = 'train_people_band' if role=='train' else 'development_calibration_people_band'
                require(one(arm, arm=k)[field]==s, 'country and source bands agree')
        ledger.append([k,sum(v[0] for v in by_role[k].values())/1000,counts[k]])
    require([v[1] for v in ledger] == [3.,2.7,18.3,3.6,3.5], 'five source lower endpoint totals')
    roles_all = table('06_角色总表.csv')
    names = ('train','calibrate','CHARLS')
    ppl, rows = ({k:band(one(roles_all,role=k)[field]) for k in names}
                 for field in ('unique_people_band','form_rows_band'))
    pooled = one(arm,arm='pooled')
    require(band(pooled['train_people_band'])==ppl['train'] and
            band(pooled['development_calibration_people_band'])==ppl['calibrate'] and
            band(pooled['train_form_rows_band'])==rows['train'], 'pooled totals')
    require(ppl['CHARLS']==by_role['CHARLS']['external'] and
            rows['CHARLS']==band(one(roles,source='CHARLS',T1_role='external',unit='person_form_rows')['denominator_band']),
            'China evaluation counts')
    people_bounds, row_bounds = ([sum(r[j] for r in mapping.values()) for j in [0,1]] for mapping in [ppl,rows])
    require(people_bounds==[31500,31797] and row_bounds==[129300,129597], 'combined released bands')
    people_approx = 31600  # Rounded display supplied by the design brief. Do not estimate exact counts from bands.
    require(people_bounds[0] <= people_approx <= people_bounds[1] and [ppl[k][0] for k in names]==[22200,5800,3500], 'approximation and role labels')

    # Only aggregate sheets. Rebuild the seven-indicator denominator from
    # the unnormalised mean absolute SHAP values in the 58-feature table.
    wb = openpyxl.load_workbook(io.BytesIO(fetch('fig_03_data.xlsx')),read_only=True,data_only=True)
    try:
        def sheet(name):
            it = iter(wb[name].values)
            fields = next(it)
            return [dict(zip(fields,r,strict=True)) for r in it]
        labels = {a['feature']:a['graph_label'] for a in sheet('Variables')}
        all58 = sheet('five_cohorts')
        seven = sheet('five_cohorts_7')
    finally:
        wb.close()
    pool = 'Overseas pooled'
    n = {k:one(seven,panel=k,feature='lz')['n'] for k in (*COHORTS,pool)}
    require(n[pool]==9810==sum(n[c] for c in COHORTS[:-1]) and n['CHARLS']==3586,'pool excludes China')
    require(all(r['n']==n[r['panel']] for r in all58+seven),'consistent panel denominator')
    expect = ['Aberrant response','Extreme response','Person-fit (lz)','Response inconsistency',
              'Guttman errors','Person-fit (U3)','Item non-response']
    require(len(labels)==7 and set(expect)==set(labels.values()),'response labels')
    cols = [r['feature'] for r in all58 if r['panel']==pool]
    require(len(cols)==len(set(cols))==58 and cols[:4]==['age','sex','education','language'] and
            cols[4:11]=='hypertension diabetes cancer lung heart stroke arthritis'.split() and
            set(cols[11:18])==set(labels) and all(k.startswith('hx_') for k in cols[18:]) and
            {'hx_available','hx_gap_months'}<=set(cols),'4 + 7 + 7 + 40 columns')
    blocks = [len(cols[:4]),len(cols[4:11]),len(cols[11:18]),len(cols[18:])]
    matrix = [[1,0,0,0],[1,1,0,0],[1,0,1,1],[1,1,1,1]]
    dims = [sum(a*b for a,b in zip(mask,blocks)) for mask in matrix]
    require(dims==[4,11,51,58],'predictor specification matrix')
    raw = {k:one(all58,panel=pool,feature=k)['mean_abs'] for k in labels}
    total = math.fsum(raw.values())
    require(min(raw.values())>0 and math.isfinite(total),'finite raw SHAP')
    shares = []
    for i, k in enumerate(sorted(raw,key=raw.get,reverse=True),start=1):
        r = one(seven,panel=pool,feature=k)
        pc = 100*raw[k]/total
        require(r['mean_abs']==raw[k] and r['rank']==i and abs(pc-100*r['share_7'])<1e-12,'rank and share '+k)
        shares.append([labels[k],pc])
    shares_total = math.fsum(v for _,v in shares)
    shown = [fmt(v,1) for _,v in shares]
    require([k for k,_ in shares]==expect and abs(shares_total-100)<1e-12 and
            sum(map(Decimal,shown))==Decimal('100.0'),'seven indicators, raw and one-decimal totals')

    # Eligibility, denominator and calibration definitions are checked
    # against the released specification in addition to workbook metadata.
    definitions = table('08_样本与定义.csv')
    methods = fetch('FINAL_T1_METHOD_LOCK.md').decode('utf-8-sig')
    reproducibility = fetch('16_复现口径.md').decode('utf-8-sig')
    require('确认至少两类' in one(definitions,环节='资格')['核对口径'] and
            '已知至少27项取已知缺损均值' in one(definitions,环节='结局')['未观测与限制'] and
            '低缺损FI<0.10；前衰弱0.10≤FI<0.20；衰弱FI≥0.20' in one(definitions,环节='三类学习')['核对口径'],
            'multimorbidity, endpoint, three outcome classes')
    require(all(s in methods for s in ['年龄≥50','FI30至少27项已知，用实际已知项作分母','模型Ⅱ32成员','温度0.8',
            '3,000行上下文上限','种子13','softmax之前集成','1,000次中国家庭配对重抽样']) and
            '两个截距，第一类为参照' in reproducibility,'model parameters and calibration')
    f30 = table('published_FI30_crosswalk.csv')
    require(all(len({r['deficit'] for r in f30 if r['source']==k})==30 for k in COHORTS),'30-item index')

    # Native external source contributions and pilot-based sample allocation
    # are distinct analyses. Only pilot scores guide the budget allocation.
    coal = [r for r in table('game_coalition_performance.csv') if
            r['unit']==UNIT and r['setting']=='A' and r['budget']=='native' and r['seed']=='13']
    require(len(coal)==48 and {(int(r['mask']),r['game']) for r in coal}==
            {(j,k) for j in range(16) for k in ('BD','BDR','w')},'15 non-empty coalitions and empty set')
    value = interval(one(coal,mask='15',game='w'))
    phi = table('A_contribution.csv')
    require(len(phi)==4 and set(r['source'] for r in phi)==set(COHORTS[:-1]) and
            all(r['setting']=='A' and r['unit']==UNIT and r['budget']=='native' and r['game']=='w' for r in phi)
            and sum(Decimal(r['estimate']) for r in phi)==Decimal('0.047') and value==[.047,.041,.053],
            'source contribution sum')
    budget_rows = table('C_budget.csv')
    require(len(budget_rows)==10,'paired allocation policies at five budgets')
    budgets = []
    for x in [20,40,60,80,100]:
        pair = [one(budget_rows,budget_pct=str(x),policy=k) for k in ('guided','random')]
        require(pair[0]['train_people_band']==pair[1]['train_people_band'] and
                all(int(a['nominal_saved_pct'])==100-x for a in pair),'same label budget')
        budgets.append([x]+[interval(a)[0] for a in pair])
    require(budgets==[[20,.797,.791],[40,.817,.809],[60,.814,.812],[80,.816,.813],[100,.817,.817]],
            'external budget AUROC chart')
    selection = [r for r in table('C_selection.csv') if r['policy']=='guided']
    require({(s['selection'].split()[0],s['training_budget_pct']) for s in selection} >=
            {('development-nominated,','40'),('prespecified','60')}, 'selection vs prespecification')
    paired = interval(one(table('C_paired.csv'),budget_pct='40',contrast='guided minus random'))
    require(paired==[.008,.005,.011],'paired external contrast at 40% training labels')

    # Display paired estimates from their source, not arithmetic on rounded arms.
    country = [r for r in table('T1_training_source_CIs.csv') if
               r['layer']==UNIT and r['input']=='BDR' and r['source_table']=='matched_country']
    gain = interval(one(country,measure='delta'))
    require(gain==[.078,.072,.084] and interval(one(country,measure='pooled'))[0]==.817 and
            interval(one(country,measure='mean_single'))[0]==.739,'cross-national gain')
    comparison = one(table('C9_local10_comparison.csv'),arm='BDR',
                     questionnaire='PERSON: local mean raw; frozen international calibrated')
    local = [float(comparison[k]) for k in ['international_AUC','local_AUC','local_minus_international','lower','upper']]
    require(local==[.7965,.8016,.0051,-.0161,.0252] and [fmt(x) for x in local[:2]]==['0.797','0.802'],
            'paired local comparison, descriptive only')
    early = dict(evaluation='China',unit='equal weight across supported source/questionnaires',level='raw',people_band='2000-2099')
    earlier_auc = interval(one(table('prospective_vs_concurrent.csv'),arm='early_BDR',**early))
    earlier_gain = interval(one(table('prospective_increment.csv'),comparison='early_BDR minus early_BD',**early))
    require(fmt(earlier_auc[0])=='0.748' and fmt(earlier_gain[0])=='0.035','earlier CHARLS wave')
    months = {}
    for f in ('HRS_time.csv','ELSA_time.csv','SHARE_verified_time.csv','B_MHAS_timing.csv'):
        row = one(table(f))
        months[row['source']] = int(float(row.get('median_months',row.get('median'))))
    require(months=={'HRS':49,'ELSA':23,'SHARE':24,'MHAS':36}, 'prior-visit intervals')
    strata = [r for r in table('A4_subgroups.csv') if r['stratum'] in ('age','sex_code','education_code')
              and r['status']=='estimated' and r['estimate']]
    bins = [r for r in table('C9_bins.csv') if r['primary_panel']=='True' and
            r['scope']=='source' and r['observed'] and r['predicted']]
    require(len(strata)==len({(r['source'],r['stratum'],r['level']) for r in strata})==43 and
            len(bins)==len({(r['source'],r['bin']) for r in bins})==35 and
            {r['source'] for r in strata}=={r['source'] for r in bins}==set(COHORTS),
            'five-cohort reportable strata and bins')
    levels = lambda name:sorted(int(r['level']) for r in table(name) if r['input']=='BDR')
    capacity = levels('T1_capacity.csv')
    targets = levels('T1_development_miss_tolerance.csv')
    require(capacity==[200,300,500] and targets==[5,10,15,20,25],'fixed quotas and miss targets')
    require(set(hashes)=={rel for rel,_ in PINS.values()},'all pinned inputs consumed')
    return dict(shares=shares, budgets=budgets, ledger=ledger, inputs_sha256=hashes,
        panel=pool, overall_n=n[pool], panel_n=n, mean_abs_shap=raw, share_total=shares_total,
        share_denominator='Sum of mean absolute SHAP for the seven concurrent indicators in the pooled overseas test sets',
        shown_shares_pct=shown, people_by_source=by_role, role_people_bands=ppl, role_form_row_bands=rows,
        total_people_interval=people_bounds, total_form_row_interval=row_bounds, approximate_people=int(people_approx),
        counting_note='Per-cohort figures use lower band endpoints. The pooled role counts use independently released bands. The brief supplies the approximate total, checked for compatibility with released ranges. It is not an exact count.',
        feature_groups=blocks, predictor_matrix=matrix, model_columns=dims,
        FI='Mean of observed deficit scores, with 27 to 30 items available. The denominator is 30 for complete forms.',
        budget_selection=dict(development_nominated_pct=40,prespecified_pct=60,nominal_training_labels_saved_pct=60,
                              guided_minus_random_at_40=paired),
        valuation=dict(nonempty_coalitions=15,external_gain=value,source_effects={r['source']:interval(r) for r in phi}),
        comparisons=dict(pool_minus_single_country_mean=gain,international_local_delta_and_limits=local,
            local_note='International calibrated versus local uncalibrated person-level scores. The paired interval describes local minus international. No equivalence claim.',
            earlier_auc=earlier_auc,earlier_gain=earlier_gain,earlier_n_band=early['people_band'],overseas_months=months),
        domains=dict(five_cohort_subgroups=len(strata),five_cohort_bins=len(bins),quotas_per_1000=capacity,miss_targets_pct=targets))
