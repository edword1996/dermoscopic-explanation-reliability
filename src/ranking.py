"""Reliability ranking is primary; single-policy calibration is secondary and exploratory."""
from study_core import *

POLICIES=['Adaptive audited','Adaptive no interventions','Adaptive no spatial','Adaptive no prior_overlap','Adaptive no numeric screen',
 'Adaptive includes Grad-CAM++','Grad-CAM confidence','Integrated Gradients confidence',
 'Fixed + learned gate','Gaussian adaptive control','Grad-CAM++ confidence','Probability-retention heuristic']
def partition(pool,seed):
    rows=np.random.default_rng(seed).permutation(pool);nf=int(.4*len(rows));nd=int(.2*len(rows))
    return np.sort(rows[:nf]),np.sort(rows[nf:nf+nd]),np.sort(rows[nf+nd:])
def forest(train,features):
    if train.failure.nunique()==1:
        return DummyClassifier(strategy='constant',constant=int(train.failure.iloc[0])).fit(train[features],train.failure.astype(int))
    return RandomForestClassifier(n_estimators=200,max_depth=7,min_samples_leaf=12,max_features=.8,
        random_state=83,n_jobs=1).fit(train[features],train.failure.astype(int))
def score_model(model,df,features):
    if len(df)==0:return np.empty(0,dtype=float)
    if len(model.classes_)==1:return np.full(len(df),float(model.classes_[0]))
    return model.predict_proba(df[features])[:,list(model.classes_).index(1)]
def select(df,score):
    out=df.copy();out['score']=score
    return out.sort_values(['row','score','candidate'],kind='stable').groupby('row',sort=True).head(1).copy()
def auc_risk(df):
    if len(df)==0:return np.nan
    _,risk=risk_curve(df);return float(risk.mean())
def risk_curve(df):
    sorted_df=df.sort_values(['score','row'],kind='stable');n=len(sorted_df)
    return np.arange(1,n+1)/n,np.cumsum(sorted_df.failure.to_numpy(dtype=float))/np.arange(1,n+1)
def fit_policies(candidates,trainrows,devrows):
    from policy_bundles import fit_bundle, apply_bundle
    return apply_bundle(candidates,fit_bundle(candidates,trainrows,devrows))
def cp_upper(k,n,delta):
    return 1. if n==0 or k==n else float(beta.ppf(1-delta,k+1,n-k))
def single_policy_calibration(policy,devrows,calrows,testrows):
    dev=policy[policy.row.isin(devrows)];cal=policy[policy.row.isin(calrows)];test=policy[policy.row.isin(testrows)].copy()
    thresholds=np.unique(np.quantile(dev.score,CONFIG['threshold_quantiles']))
    # Only 11 potential thresholds of ONE preselected primary policy and ONE primary seed.
    family=len(CONFIG['threshold_quantiles']);delta=CONFIG['confidence_delta']/family;bounds=[]
    for threshold in thresholds:
        admitted=cal[cal.score<=threshold];n=len(admitted);k=int(admitted.failure.sum())
        bounds.append({'threshold':threshold,'calibration_n':n,'calibration_errors':k,
           'upper_risk_bound':cp_upper(k,n,delta),'family_size':family,'per_threshold_delta':delta})
    table=pd.DataFrame(bounds);table.to_csv(R/'primary_calibration_thresholds.csv',index=False)
    possible=table[table.calibration_n>0];alpha_star=float(possible.upper_risk_bound.min()) if len(possible) else np.nan
    reports=[]
    for alpha in CONFIG['risk_budgets']:
        eligible=table[(table.calibration_n>0)&(table.upper_risk_bound<=alpha)]
        chosen=eligible.sort_values(['calibration_n','threshold']).iloc[-1] if len(eligible) else None
        threshold=float(chosen.threshold) if chosen is not None else -np.inf
        accepted=test[test.score<=threshold];test[f'accepted_{alpha}']=test.score<=threshold
        reports.append({'risk_budget':alpha,'accepted_n':len(accepted),'test_n':len(test),
           'coverage':len(accepted)/len(test),'test_risk':accepted.failure.mean() if len(accepted) else np.nan,
           'calibration_bound':float(chosen.upper_risk_bound) if chosen is not None else np.nan,
           'calibration_admitted_n':int(chosen.calibration_n) if chosen is not None else 0,
           'threshold':threshold if chosen is not None else np.nan,
           'status':'nonzero nominal reference bound' if chosen is not None else 'no nonzero admission'} )
    summary=pd.DataFrame(reports);summary.to_csv(R/'primary_calibration_summary.csv',index=False)
    test.to_csv(R/'primary_gated_test.csv',index=False)
    savejson({'alpha_star':alpha_star,'family_size':family,'policy':CONFIG['primary_policy'],'seed':CONFIG['primary_seed'],
      'primary_budget':.2,'interpretation':'Minimum nominal calibration upper bound across the development-fixed threshold family; not the minimum clinical risk.',
      'limitation':'Post-review re-analysis of previously used data. Treat as exploratory; prospective 95% validity requires new independent calibration/evaluation.'},R/'minimum_calibratable_risk.json')
    return summary,test
def run_ranking(state):
    d=state['candidates'];roles=state['roles'];pool=roles['selector_pool'];test=roles['locked_test']
    all_selected=[];curves=[];partitions=[];summaries=[]
    for seed in CONFIG['selector_seeds']:
        train,dev,cal=partition(pool,seed)
        from policy_bundles import apply_bundle
        assert (R/'frozen_protocol.json').exists(), 'Freeze protocol before test evaluation'
        policies,imp=apply_bundle(d,state['policy_bundles'][seed])
        for role,rr in [('selector_fit',train),('selector_validation',dev),('calibration',cal)]:
            partitions.extend({'seed':seed,'row':int(row),'role':role} for row in rr)
        if seed==CONFIG['primary_seed']:
            imp.to_csv(R/'selector_feature_importance.csv',index=False)
            single_policy_calibration(policies[CONFIG['primary_policy']],dev,cal,test)
        for name in POLICIES:
            out=policies[name][policies[name].row.isin(test)].copy();out['policy']=name;out['seed']=seed
            assert len(out)==len(test),(name,len(out),len(test))
            all_selected.append(out);coverage,risk=risk_curve(out)
            curves.extend({'seed':seed,'policy':name,'coverage':float(c),'risk':float(r)} for c,r in zip(coverage,risk))
            summaries.append({'seed':seed,'policy':name,'aurc':auc_risk(out),'mean_iou':out.iou.mean(),
               'mean_faithfulness_advantage':out.faithfulness_advantage.mean(),'joint_failure':out.failure.mean(),
               'diagnostic_accuracy':out.correct.mean(),'n_test':len(out),'ig_selected_fraction':(out.method=='Integrated Gradients').mean()})
        log('Revised reliability ranking repeat',seed,'complete')
    selected=pd.concat(all_selected,ignore_index=True);selected.to_csv(R/'selected_test_predictions.csv',index=False)
    pd.DataFrame(summaries).to_csv(R/'ranking_summary.csv',index=False);pd.DataFrame(curves).to_csv(R/'risk_coverage_curves.csv',index=False)
    pd.DataFrame(partitions).to_csv(R/'selector_partitions.csv',index=False)
    state['selected']=selected;state['ranking_summary']=pd.DataFrame(summaries)
    return state
def paired_bootstrap(state):
    selected=state['selected'];test=state['roles']['locked_test'];rng=np.random.default_rng(8128)
    names=['Fixed + learned gate','Grad-CAM confidence','Gaussian adaptive control','Probability-retention heuristic']
    result=[]
    # Fast numpy implementation, resampling the same images in every policy and partition.
    arrays={}
    for name in ['Adaptive audited',*names]:
        arrays[name]=[]
        for seed in CONFIG['selector_seeds']:
            d=selected[(selected.policy==name)&(selected.seed==seed)].set_index('row').loc[test]
            arrays[name].append((d.score.to_numpy(),d.failure.to_numpy(dtype=float)))
    def value(pair,draw=None):
        scores,loss=pair
        if draw is not None:scores=scores[draw];loss=loss[draw]
        order=np.argsort(scores,kind='stable')
        return np.mean(np.cumsum(loss[order])/np.arange(1,len(loss)+1))
    draws=rng.integers(0,len(test),(CONFIG['bootstrap_repetitions'],len(test)))
    for name in names:
        differences=[]
        observed=np.mean([value(a)-value(b) for a,b in zip(arrays['Adaptive audited'],arrays[name])])
        for draw in draws:
            differences.append(np.mean([value(a,draw)-value(b,draw) for a,b in zip(arrays['Adaptive audited'],arrays[name])]))
        lo,hi=np.quantile(differences,[.025,.975])
        result.append({'comparator':name,'delta_aurc':observed,'ci_low':lo,'ci_high':hi,'repetitions':len(draws),
          'interpretation':'Exploratory paired image-resampling interval; five selector splits are correlated; classifier is fixed.'})
    result=pd.DataFrame(result);result.to_csv(R/'paired_bootstrap.csv',index=False);state['bootstrap']=result
    return state

if __name__=='__main__':
    from run_steps_2_4 import main
    main()
