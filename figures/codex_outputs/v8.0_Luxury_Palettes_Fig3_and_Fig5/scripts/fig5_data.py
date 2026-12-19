"""Checked, aggregate-only coordinates for Figure 5. Numeric constants serve as independent tests."""
from types import SimpleNamespace
from common_v8 import table, check, np, pd, itertools

ORDER=['HRS','SHARE','ELSA','MHAS']
ROWS=['SHARE','HRS','ELSA','MHAS']
CI=['estimate','lower95','upper95']
UNIT='equal_questionnaire_raw'

def expect(values,target,label):
    v=np.asarray(values,float)
    check(v.shape==np.shape(target) and np.allclose(v,target,rtol=0,atol=1e-13),'Figure 5: '+label,actual=v)

def valid(t,name):
    pts=t[CI].to_numpy(float)
    check(np.isfinite(pts).all() and (pts[:,1]<=pts[:,0]).all() and (pts[:,0]<=pts[:,2]).all()
          and t.valid.eq(1000).all(),'Figure 5: all released intervals ordered and complete for '+name)

def load():
    t=SimpleNamespace()
    phi=table('A_contribution.csv')
    raw=table('game_source_shapley.csv')
    shap=raw[(raw.unit==UNIT)&(raw.game=='w')&(raw.setting=='A')].copy()

    cg=table('game_coalition_performance.csv')
    coal=cg[(cg.setting=='A')&(cg.unit==UNIT)&(cg['mask']>0)&cg.game.isin(['BD','BDR','w'])].copy()
    pilot=table('C_development_value.csv').sort_values('shapley_dev_AUROC',ascending=False)
    budget=table('C_budget.csv')
    paired=table('C_paired.csv')
    selection=table('C_selection.csv')
    arms=table('S1_training_and_calibration_roles.csv').set_index('arm',verify_integrity=True)
    roles=table('T1_roles.csv')
    for name,df in [('native contributions',phi),('primary',shap),
                    ('coalition scores',coal),('budget scores',budget),('budget contrasts',paired)]:
        valid(df,name)
    check(phi.unit.eq(UNIT).all() and phi.game.eq('w').all() and phi.setting.eq('A').all() and phi.seed.eq(13).all()
          and phi.budget.eq('native').all() and phi.status.eq('estimated').all() and len(phi)==4,'Native source definition')
    check(len(shap)==4 and shap.status.eq('estimated').all(),'Four primary source values')
    t.s={}
    for kind,seed,b in [('A',13,'native')]:
        r=shap[shap.setting==kind].set_index('source',verify_integrity=True).loc[ORDER]
        check(r.seed.eq(seed).all() and r.budget.eq(b).all(),'Source design and seed '+kind)
        t.s[kind]=r[CI]
    expect(t.s['A'],phi.set_index('source',verify_integrity=True).loc[ORDER,CI].to_numpy(),'Native estimates and limits agree across both releases')
    expect(t.s['A'].estimate,[.017,.015,.013,.002],'Native contributions')
    check(len(coal)==45 and coal.seed.eq(13).all() and coal.budget.eq('native').all() and coal.status.eq('available').all(),
          'All 15 coalitions with all three quantities')
    cset=coal.set_index(['mask','game'],verify_integrity=True)
    t.q=[]
    for m in range(1,16):
        names=[v for j,v in enumerate(['HRS','ELSA','MHAS','SHARE']) if m&(1<<j)]
        check(cset.loc[m].coalition.eq('+'.join(names)).all(),'Consistent coalition membership '+str(m))
        # Use released paired estimates, not differences of rounded probabilities.
        lines={k:cset.loc[(m,k),CI].to_numpy(float) for k in ['BD','BDR','w']}
        check(abs(lines['BDR'][0]-lines['BD'][0]-lines['w'][0])<.00101,'Rounding consistency '+str(m))
        t.q.append(dict(mask=m,members=names,**lines))
    t.q.sort(key=lambda k:(len(k['members']),k['BDR'][0],k['mask']))
    expect([q['mask'] for q in t.q],[2,1,4,8,5,6,3,12,9,10,7,13,14,11,15],'Coalition order by size, full score and stable tiebreak')
    t.x=np.arange(len(t.q))
    t.base,t.full,t.gain=[np.array([q[g] for q in t.q]) for g in ['BD','BDR','w']]
    expect(t.base[:,0],[.706,.732,.760,.767,.755,.753,.740,.770,.766,.763,.755,.764,.771,.765,.770],'Baseline AUROCs')
    expect(t.full[:,0],[.736,.775,.781,.811,.791,.797,.800,.804,.814,.818,.805,.815,.815,.817,.817],'Full-model AUROCs')
    expect(t.gain[:,0],[.030,.043,.020,.044,.035,.044,.060,.034,.048,.055,.050,.051,.044,.052,.047],'Paired response gains')
    expect(t.full[-1],[.817,.802,.832],'All-cohort AUROC and interval')
    t.total=t.gain[-1]
    expect(t.total,[.047,.041,.053],'All-cohort gain and interval')
    expect(t.s['A'].estimate.sum(),t.total[0],'Efficiency identity')
    check((t.full[:,0]>t.base[:,0]).all() and t.full.min()>.692 and t.full.max()<.842
          and t.base[:,0].min()>.692 and t.gain.min()>0 and t.gain.max()<.072,'All plotted coalition coordinates inside bounds')

    # The training-role table partitions SHARE into country arms. Use the reported
    # combined SHARE band from T1_roles, without summing or inferring a headcount.
    pools=roles[(roles.T1_role=='train')&(roles.unit=='unique_people_any_form')].set_index('source',verify_integrity=True)
    check(arms.scenario.eq('A_country_matched').all() and arms.input.eq('BDR').all() and arms.status.eq('ok').all() and
          sum(arms.index.str.startswith('SHARE-'))==15 and len(arms)==19,'15 SHARE country arms and three national cohorts')
    t.size_bands={n:pools.at[n,'denominator_band'] for n in ROWS}
    check(all(t.size_bands[n]==arms.at[n,'train_people_band'] for n in ROWS[1:]),'National training bands agree across tables')
    t.size=np.array([int(t.size_bands[n].split('-')[0])/1000 for n in ROWS])
    expect(t.size,[14.5,2.4,2.2,2.9],'Thousands use the disclosed lower endpoints')
    t.pilot=pilot.set_index('source',verify_integrity=True).shapley_dev_AUROC
    check(list(t.pilot.index)==['SHARE','MHAS','ELSA','HRS'],'Development pilot only')
    expect(t.pilot,[.121,.049,.046,.034],'Raw pilot weights')

    check(len(budget)==10 and (budget.nominal_saved_pct+budget.budget_pct).eq(100).all(),'Ten aligned policy budgets')
    t.g,t.r=[budget[budget.policy==k].set_index('budget_pct',verify_integrity=True).sort_index() for k in ['guided','random']]
    check(t.g.index.equals(t.r.index) and t.g.train_people_band.equals(t.r.train_people_band)
          and t.g.at[100,'train_people_band']==arms.at['pooled','train_people_band'],'Equal training pools in both policies')
    t.b=t.g.index.to_numpy()
    expect(t.b,[20,40,60,80,100],'Training budgets')
    expect(t.g.estimate,[.797,.817,.814,.816,.817],'Guided training')
    expect(t.r.estimate,[.791,.809,.812,.813,.817],'Random training')
    for g in [t.g,t.r]:
        expect(g.loc[100,CI],t.full[-1],'100% budget matches the full model')
    t.p,t.f=[paired[paired.contrast==k].set_index('budget_pct',verify_integrity=True).sort_index()[CI]
             for k in ['guided minus random','full minus guided']]
    for frame,delta in [(t.p,t.g.estimate-t.r.estimate),(t.f,t.full[-1,0]-t.g.estimate)]:
        check(frame.index.equals(t.g.index) and (frame.estimate-delta).abs().max()<.00101 and frame.loc[100].eq(0).all(),'Paired contrasts within rounding')
    expect(t.p.loc[40],[.008,.005,.011],'40% guided minus random')
    expect(t.f.loc[40],[0,-.003,.003],'40% full minus guided')
    intent=selection[selection.policy=='guided']
    t.chosen,t.planned=[int(intent[intent.selection.str.startswith(label)].training_budget_pct.item())
                        for label in ['development-nominated','prespecified']]
    expect([t.chosen,t.planned],[40,60],'Selected budget and planned comparator')
    check(all((t.g if z.policy=='guided' else t.r).at[z.training_budget_pct,'estimate']==z.observed_AUROC
              and z.training_budget_pct+z.nominal_saved_pct==100 for z in selection.itertuples()),'Budget selection audit')
    t.evidence=dict(estimate_order=CI,source_order=ORDER,source_values={k:s.to_dict('index') for k,s in t.s.items()},
        coalition_scores=t.q,training_people_bands=t.size_bands,training_thousands=t.size,training_order=ROWS,
        training_band_source='The SHARE total uses the published combined training band. Each bar uses the lower endpoint in thousands.',
        development_weights=t.pilot.to_dict(),
        budgets=t.b,guided=t.g[CI].to_numpy(),random=t.r[CI].to_numpy(),paired_budget_pct=t.b[:-1],
        guided_minus_random=t.p.iloc[:-1].to_numpy(),full_minus_guided=t.f.iloc[:-1].to_numpy(),
        chosen_budget_pct=t.chosen,planned_budget_pct=t.planned,nominal_saved_pct=t.g.at[t.chosen,'nominal_saved_pct'],
        paired_source='Paired estimates and both limits are taken directly from the paired analysis.')
    return t
