"""Train on ISIC selector-fit/dev once; apply frozen estimators to any dataset."""
from study_core import *
import ranking
import joblib

def eligible(c):
    return c[c.method.isin(['Grad-CAM','Integrated Gradients']) & c.valid_map.astype(bool) & c.numerical_pass.astype(bool)]

def fit_bundle(candidates, trainrows, devrows):
    # Explicitly discard every row outside the training/development partitions.
    c=candidates[candidates.row.isin(np.concatenate([trainrows,devrows]))].copy()
    e=eligible(c); fit=e[e.row.isin(trainrows)]
    ni=[f for f in FEATURES if f not in INTERVENTION]
    ns=[f for f in FEATURES if f not in SPATIAL]
    np_only=[f for f in FEATURES if f!='prior_overlap']
    assert 'prior_overlap' in FEATURES and 'prior_overlap' not in ns
    models={'full':ranking.forest(fit,FEATURES),
            'no_interventions':ranking.forest(fit,ni), 'no_spatial':ranking.forest(fit,ns),'no_prior_overlap':ranking.forest(fit,np_only)}
    loose=c[c.method.isin(['Grad-CAM','Integrated Gradients']) & c.valid_map.astype(bool)]
    cpp=c[(c.method!='Gaussian prior') & c.valid_map.astype(bool) & c.numerical_pass.astype(bool)]
    prior=c[c.method=='Gaussian prior']
    for key, frame in [('loose',loose),('cpp',cpp),('prior',prior)]:
        models[key]=ranking.forest(frame[frame.row.isin(trainrows)],FEATURES)
    fixed={}
    for method in ['Grad-CAM','Integrated Gradients','Grad-CAM++']:
        dev=c[(c.method==method)&c.row.isin(devrows)]
        fixed[method]=int(dev.groupby('candidate').failure.mean().idxmin())
    dev=c[c.method.isin(['Grad-CAM','Integrated Gradients']) & c.row.isin(devrows)]
    fixed['Fixed + learned gate']=int(dev.groupby('candidate').failure.mean().idxmin())
    return dict(models=models, fixed=fixed, features=list(FEATURES), no_interventions=ni,
                no_spatial=ns, no_prior_overlap=np_only, trainrows=np.asarray(trainrows), devrows=np.asarray(devrows))

def apply_bundle(c, bundle):
    assert list(FEATURES)==bundle['features']
    models=bundle['models'];e=eligible(c);policies={}
    definitions=[('Adaptive audited','full',FEATURES),
                 ('Adaptive no interventions','no_interventions',bundle['no_interventions']),
                 ('Adaptive no spatial','no_spatial',bundle['no_spatial']),
                 ('Adaptive no prior_overlap','no_prior_overlap',bundle['no_prior_overlap'])]
    for name,key,features in definitions:
        policies[name]=ranking.select(e,ranking.score_model(models[key],e,features))
    loose=c[c.method.isin(['Grad-CAM','Integrated Gradients']) & c.valid_map.astype(bool)]
    cpp=c[(c.method!='Gaussian prior') & c.valid_map.astype(bool) & c.numerical_pass.astype(bool)]
    prior=c[c.method=='Gaussian prior']
    for name,key,frame in [('Adaptive no numeric screen','loose',loose),
                           ('Adaptive includes Grad-CAM++','cpp',cpp),
                           ('Gaussian adaptive control','prior',prior)]:
        policies[name]=ranking.select(frame,ranking.score_model(models[key],frame,FEATURES))
    for method in ['Grad-CAM','Integrated Gradients','Grad-CAM++']:
        d=c[c.candidate==bundle['fixed'][method]].copy();d['score']=1-d.confidence
        policies[method+' confidence']=d
    d=c[c.candidate==bundle['fixed']['Fixed + learned gate']].copy()
    d['score']=ranking.score_model(models['full'],d,FEATURES)
    d.loc[~d.valid_map.astype(bool)|~d.numerical_pass.astype(bool),'score']=1.
    policies['Fixed + learned gate']=d
    policies['Probability-retention heuristic']=ranking.select(e,e.mean_keep_drop.abs()+.001*e.fraction)
    for name in ranking.POLICIES:
        d=policies[name];missing=set(c.row.unique())-set(d.row.unique())
        if missing:
            fallback=c[(c.method=='Grad-CAM') & c.row.isin(missing)].groupby('row').head(1).copy()
            fallback['score']=1.;d=pd.concat([d,fallback],ignore_index=True)
        assert len(d)==c.row.nunique() and not d.row.duplicated().any(), name
        policies[name]=d
    full=models['full']
    importance=pd.DataFrame({'feature':FEATURES,'importance':getattr(full,'feature_importances_',np.zeros(len(FEATURES)))})
    return policies,importance

def save_bundles(candidates,pool):
    root=R/'selectors';root.mkdir(exist_ok=True);result={}
    for seed in CONFIG['selector_seeds']:
        train,dev,_=ranking.partition(pool,seed)
        bundle=fit_bundle(candidates,train,dev)
        joblib.dump(bundle,root/f'seed_{seed}.joblib',compress=3)
        result[seed]=bundle
        log('Saved ISIC-trained selector bundle',seed)
    return result

def load_bundles():
    return {s:joblib.load(R/'selectors'/f'seed_{s}.joblib') for s in CONFIG['selector_seeds']}
