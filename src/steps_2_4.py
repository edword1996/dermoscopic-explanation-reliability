"""Steps 2-4: new explanations for the step-1 checkpoint, prior_overlap feature,
Random Forest tuning on selector-fit, frozen protocol, one ISIC test run, one PH2 run,
and failure decomposition into localization / faithfulness components."""
from study_core import *
import ranking
from explain import map_paths, top_masks, gaussian_prior, measure_candidates, run_explanations
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

NF = len(CONFIG['fractions'])
RF_GRID = [{'max_depth': d, 'min_samples_leaf': l} for d in [3, 5, 7, None] for l in [5, 12, 25]]
PH2_OFFSET = 1_000_000
MAIN_POLICIES = ['Adaptive audited', 'Fixed + learned gate', 'Gaussian adaptive control',
                 'Grad-CAM confidence', 'Probability-retention heuristic']


# ---------------------------------------------------------------- step 2: features
def ensure_feature(name, spatial=True):
    """FEATURES/SPATIAL are shared list objects, so ranking.py sees the change."""
    if name not in FEATURES:
        FEATURES.append(name)
    if spatial and name not in SPATIAL:
        SPATIAL.append(name)


def prior_overlap_frame(state, rows, prefix='clean'):
    """IoU between each candidate mask and the Gaussian mask of the same area.
    Uses only the saved attribution maps; reference lesion masks are not touched."""
    root = map_paths(state, prefix)
    ids = state['manifest'].image_id
    gmask = top_masks(gaussian_prior(CONFIG['size'])[None])[0]          # (NF,H,W)
    out = []
    for row in rows:
        heat = np.load(root / f'{ids.iloc[row]}.npz')['maps']            # (3,H,W)
        masks = top_masks(heat)                                          # (3,NF,H,W)
        for method in range(3):
            for k in range(NF):
                a, g = masks[method, k], gmask[k]
                out.append({'row': int(row), 'candidate': method * NF + k,
                            'prior_overlap': float((a & g).sum() / max((a | g).sum(), 1))})
        for k in range(NF):
            out.append({'row': int(row), 'candidate': 3 * NF + k, 'prior_overlap': 1.0})
    return pd.DataFrame(out)


def add_prior_overlap(state, candidates, rows, prefix='clean'):
    po = prior_overlap_frame(state, rows, prefix)
    merged = candidates.drop(columns=['prior_overlap'], errors='ignore').merge(
        po, on=['row', 'candidate'], how='left', validate='one_to_one')
    assert merged.prior_overlap.notna().all()
    return merged


# ---------------------------------------------------------------- step 2: RF tuning
def eligible(c):
    allowed = c.method.isin(['Grad-CAM', 'Integrated Gradients'])
    return c[allowed & c.valid_map.astype(bool) & c.numerical_pass.astype(bool)]


def tune_forest(candidates, pool, seed):
    """Pooled out-of-fold AURC, exactly one held-out choice per fit image."""
    train, _, _ = ranking.partition(pool, seed)
    c = candidates[candidates.row.isin(train)].copy()
    e = eligible(c)
    folds = list(GroupKFold(5).split(train, groups=train))
    results = []
    for params in RF_GRID:
        heldout=[]; fold_aurc=[]
        for tr, va in folds:
            a=e[e.row.isin(train[tr])]; all_b=c[c.row.isin(train[va])]
            b=eligible(all_b)
            assert set(a.row).isdisjoint(set(all_b.row))
            if a.failure.nunique() < 2:
                rf=DummyClassifier(strategy='constant',constant=int(a.failure.iloc[0])).fit(a[FEATURES],a.failure.astype(int))
            else:
                rf=RandomForestClassifier(n_estimators=200,max_features=.8,random_state=83,n_jobs=1,**params).fit(a[FEATURES],a.failure.astype(int))
            sel=ranking.select(b,ranking.score_model(rf,b,FEATURES))
            missing=set(all_b.row)-set(sel.row)
            if missing:
                fallback=all_b[(all_b.method=='Grad-CAM') & all_b.row.isin(missing)].groupby('row').head(1).copy()
                fallback['score']=1.;sel=pd.concat([sel,fallback],ignore_index=True)
            assert len(sel)==len(va)
            heldout.append(sel);fold_aurc.append(ranking.auc_risk(sel))
        oof=pd.concat(heldout,ignore_index=True)
        assert len(oof)==len(train) and not oof.row.duplicated().any()
        results.append({'max_depth':-1 if params['max_depth'] is None else params['max_depth'],
                        'min_samples_leaf':params['min_samples_leaf'],
                        'cv_aurc':ranking.auc_risk(oof),'mean_fold_aurc':float(np.mean(fold_aurc)),
                        'fold_aurc_sd':float(np.std(fold_aurc)),'oof_images':len(oof)})
        log('RF grid',params,'OOF AURC',results[-1]['cv_aurc'])
    table=pd.DataFrame(results);table['depth_rank']=table.max_depth.replace(-1,99)
    best=table.sort_values(['cv_aurc','depth_rank','min_samples_leaf'],ascending=[True,True,False],kind='stable').iloc[0]
    params={'max_depth':None if int(best.max_depth)==-1 else int(best.max_depth),'min_samples_leaf':int(best.min_samples_leaf)}
    table.drop(columns='depth_rank').to_csv(R/'step2_rf_tuning.csv',index=False)
    savejson({'selected':params,'seed':seed,'rows':'selector-fit only, GroupKFold(5) by image',
              'fit_rows':train.tolist(),'metric':'Pooled out-of-fold AURC of one selected candidate per image',
              'tie_break':'shallower depth, then larger min_samples_leaf','test_used':False},R/'step2_rf_selected.json')
    return params,table


def install_forest(params):
    def forest(train, features):
        if train.failure.nunique() == 1:
            return DummyClassifier(strategy='constant', constant=int(train.failure.iloc[0])).fit(
                train[features], train.failure.astype(int))
        return RandomForestClassifier(n_estimators=200, max_features=.8, random_state=83,
                                      n_jobs=1, **params).fit(train[features], train.failure.astype(int))
    ranking.forest = forest


def validation_report(candidates, pool):
    """Selector-validation (dev) only. Fixed + gate chooses its candidate on dev, so it is optimistic here."""
    rows = []
    for seed in CONFIG['selector_seeds']:
        train, dev, _ = ranking.partition(pool, seed)
        from policy_bundles import apply_bundle
        policies, _ = apply_bundle(candidates[candidates.row.isin(dev)], _VALIDATION_BUNDLES[seed])
        for name in MAIN_POLICIES:
            d = policies[name]
            d = d[d.row.isin(dev)]
            rows.append({'seed': seed, 'policy': name, 'dev_aurc': ranking.auc_risk(d),
                         'dev_iou': d.iou.mean(), 'dev_joint_failure': d.failure.mean()})
    t = pd.DataFrame(rows)
    t.to_csv(R / 'step2_selector_validation.csv', index=False)
    return t.groupby('policy')[['dev_aurc', 'dev_iou', 'dev_joint_failure']].agg(['mean', 'std']).round(4)


def step2(state):
    state = run_explanations(state)
    rows = state['explanation_rows']
    ensure_feature('prior_overlap', spatial=True)
    state['candidates'] = add_prior_overlap(state, state['candidates'], rows)
    state['candidates'].to_csv(R / 'step2_candidates_with_prior_overlap.csv', index=False)
    params, table = tune_forest(state['candidates'], state['roles']['selector_pool'], CONFIG['primary_seed'])
    install_forest(params)
    state['rf_params'] = params
    state['rf_tuning'] = table
    from policy_bundles import save_bundles
    global _VALIDATION_BUNDLES
    state['policy_bundles'] = _VALIDATION_BUNDLES = save_bundles(state['candidates'], state['roles']['selector_pool'])
    state['validation_report'] = validation_report(state['candidates'], state['roles']['selector_pool'])
    return state


# ---------------------------------------------------------------- step 3: freeze
def freeze_protocol(state):
    pool = state['roles']['selector_pool']
    dev_part = state['candidates'][state['candidates'].row.isin(pool)].sort_values(['row', 'candidate'])
    info = {'model_hash': model_fingerprint(state['model']),
            'features': list(FEATURES), 'spatial': list(SPATIAL),
            'rf_params': state['rf_params'],
            'rf_fixed_parameters': {'n_estimators':200,'max_features':.8,'random_state':83},
            's_star': float(json.loads((R/'prior_correction.json').read_text())['s_star']),
            'selector_pool_candidates_sha256': hashlib.sha256(
                pd.util.hash_pandas_object(dev_part, index=False).values.tobytes()).hexdigest(),
            'prior_correction': json.loads((R / 'prior_correction.json').read_text()),
            'config': CONFIG,
            'fixed_roles_sha256': hashlib.sha256((DATA/'fixed_roles_v1.csv').read_bytes()).hexdigest(),
            'all_candidate_csv_sha256': hashlib.sha256((R/'step2_candidates_with_prior_overlap.csv').read_bytes()).hexdigest(),
            'weight_file_sha256': hashlib.sha256((R/'study_model_final_corrected.pt').read_bytes()).hexdigest(),
            'selector_sha256': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((R/'selectors').glob('*.joblib'))},
            'source_sha256': {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['study_core.py','classifier_selection.py','explain.py','forward_backend.py','ranking.py','policy_bundles.py','steps_2_4.py','current_state.py']},
            'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'rule': 'Nothing changes after this file. ISIC test and PH2 are each evaluated once.'}
    path = R / 'frozen_protocol.json'
    if path.exists():
        old = json.loads(path.read_text())
        for key in ['model_hash','fixed_roles_sha256','all_candidate_csv_sha256','weight_file_sha256','rf_fixed_parameters','s_star','features','spatial','rf_params','selector_pool_candidates_sha256','prior_correction','config','selector_sha256','source_sha256']:
            assert old[key] == json.loads(json.dumps(info[key])), f'Protocol changed after freeze: {key}'
        return old
    savejson(info, path)
    return info


# ---------------------------------------------------------------- step 4: components
def components(selected, policies=MAIN_POLICIES):
    out = []
    for name in policies:
        d = selected[selected.policy == name]
        out.append({'policy': name,
                    'localization_failure': (d.iou < CONFIG['primary_iou']).mean(),
                    'faithfulness_failure': (d.faithfulness_advantage <= CONFIG['faithfulness_margin']).mean(),
                    'joint_failure': d.failure.mean(),
                    'mean_iou': d.iou.mean(),
                    'mean_faithfulness_advantage': d.faithfulness_advantage.mean()})
    return pd.DataFrame(out).round(4)


def paired_bootstrap_rows(selected, rows, comparators, seed=8128):
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)

    def pairs(name):
        return [(d.score.to_numpy(), d.failure.to_numpy(dtype=float)) for d in
                (selected[(selected.policy == name) & (selected.seed == s)].set_index('row').loc[rows]
                 for s in CONFIG['selector_seeds'])]

    def value(pair, draw=None):
        scores, loss = pair
        if draw is not None:
            scores, loss = scores[draw], loss[draw]
        order = np.argsort(scores, kind='stable')
        return np.mean(np.cumsum(loss[order]) / np.arange(1, len(loss) + 1))

    main = pairs('Adaptive audited')
    draws = rng.integers(0, len(rows), (CONFIG['bootstrap_repetitions'], len(rows)))
    result = []
    for name in comparators:
        other = pairs(name)
        observed = np.mean([value(a) - value(b) for a, b in zip(main, other)])
        diffs = [np.mean([value(a, d) - value(b, d) for a, b in zip(main, other)]) for d in draws]
        lo, hi = np.quantile(diffs, [.025, .975])
        result.append({'comparator': name, 'delta_aurc': observed, 'ci_low': lo, 'ci_high': hi})
    return pd.DataFrame(result).round(4)


def step3_isic(state):
    state = ranking.run_ranking(state)
    state = ranking.paired_bootstrap(state)
    comp = components(state['selected'])
    comp.to_csv(R / 'isic_test_components.csv', index=False)
    state['isic_components'] = comp
    return state


# ---------------------------------------------------------------- PH2
def read_ph2_labels(root):
    """Returns {image_id: 0 nevus | 1 melanoma}. Common + atypical nevus -> 0, melanoma -> 1."""
    root = Path(root)
    txt = next(iter(root.rglob('PH2_dataset.txt')), None)
    labels = {}
    if txt is not None:
        for line in txt.read_text(errors='ignore').splitlines():
            parts = [s.strip() for s in line.split('||')]
            if len(parts) > 3 and parts[1].startswith('IMD') and parts[3] in {'0', '1', '2'}:
                labels[parts[1]] = 1 if parts[3] == '2' else 0
    if len(labels) != 200:
        xlsx = next(iter(root.rglob('PH2_dataset.xlsx')), None)
        if xlsx is not None:
            raw = pd.read_excel(xlsx, header=None)
            header = raw.index[raw.apply(lambda r: r.astype(str).str.contains('Name').any(), axis=1)][0]
            df = pd.read_excel(xlsx, header=header)
            df.columns = [str(c).strip() for c in df.columns]
            name = [c for c in df.columns if 'Name' in c][0]
            mel = [c for c in df.columns if c.lower().startswith('melanoma')]
            clin = [c for c in df.columns if 'Clinical' in c]
            labels = {}
            for _, r in df.iterrows():
                iid = str(r[name]).strip()
                if not iid.startswith('IMD'):
                    continue
                if mel:
                    labels[iid] = int(str(r[mel[0]]).strip().upper() == 'X')
                elif clin:
                    labels[iid] = int(str(r[clin[0]]).strip() in {'2', '2.0'})
    counts = np.bincount(list(labels.values()), minlength=2) if labels else [0, 0]
    assert len(labels) == 200 and counts[1] == 40, \
        f'PH2 labels not parsed correctly: {len(labels)} images, {counts} (expected 200 with 40 melanoma). Check PH2_dataset.txt/xlsx.'
    return labels


def load_ph2(root, size=224):
    """Mirrors the ISIC pipeline: thumbnail to 256 px, then bilinear 224x224; masks nearest-neighbour."""
    from PIL import Image as PILImage
    root = Path(root)
    paths = sorted(root.rglob('*_Dermoscopic_Image/*.bmp'))
    assert len(paths) == 200, f'Expected 200 PH2 dermoscopic images, found {len(paths)} under {root}'
    labels = read_ph2_labels(root)
    images, masks, ids, y = [], [], [], []
    for p in paths:
        iid = p.stem
        lesion = next(p.parent.parent.glob(f'{iid}_lesion/*.bmp'))
        im = PILImage.open(p).convert('RGB')
        original_size=im.size
        im.thumbnail((256, 256), PILImage.Resampling.BILINEAR)
        images.append(np.array(im.resize((size, size), PILImage.Resampling.BILINEAR)))
        mk = PILImage.open(lesion).convert('L')
        assert mk.size==original_size, f'PH2 image/mask dimensions mismatch: {iid}'
        mk=mk.resize(im.size,PILImage.Resampling.NEAREST)
        masks.append(np.array(mk.resize((size, size), PILImage.Resampling.NEAREST)) > 127)
        ids.append(iid)
        y.append(labels[iid])
    assert len(set(ids))==200 and set(ids)==set(labels), 'PH2 image IDs must match all 200 label IDs exactly'
    assert np.bincount(y,minlength=3).tolist()==[160,40,0], 'PH2 image-level class counts must be 160/40/0'
    assert all(mask.any() for mask in masks), 'PH2 reference masks must be nonempty'
    return np.stack(images), np.stack(masks), np.array(y), ids


def step3_ph2(state, ph2_root):
    images, masks, y, ids = load_ph2(ph2_root)
    if '_forward' not in state:
        from forward_backend import FastPredictor
        state['_forward'] = FastPredictor(state)
    p = predict_images(state['model'], images, np.arange(len(images)))
    ph2 = {'model': state['model'], 'images': images, 'masks': masks, 'labels': y,
           'manifest': pd.DataFrame({'image_id': ids}), 'probabilities': p,
           '_forward': state['_forward'], 'roles': state['roles']}
    rows = np.arange(len(images))
    cand = measure_candidates(ph2, rows, prefix='ph2')
    cand = add_prior_overlap(ph2, cand, rows, prefix='ph2')
    cand['row'] = cand.row + PH2_OFFSET
    cand.to_csv(R / 'ph2_candidates.csv', index=False)

    ph2rows = np.sort(cand.row.unique())
    selected, summary = [], []
    for seed in CONFIG['selector_seeds']:
        from policy_bundles import apply_bundle
        policies, _ = apply_bundle(cand, state['policy_bundles'][seed])
        for name in ranking.POLICIES:
            d = policies[name]
            d = d[d.row.isin(ph2rows)].copy()
            d['policy'], d['seed'] = name, seed
            assert len(d) == len(ph2rows), (name, len(d))
            selected.append(d)
            summary.append({'seed': seed, 'policy': name, 'aurc': ranking.auc_risk(d),
                            'mean_iou': d.iou.mean(), 'joint_failure': d.failure.mean()})
    selected = pd.concat(selected, ignore_index=True)
    selected.to_csv(R / 'ph2_selected.csv', index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(R / 'ph2_ranking_summary.csv', index=False)
    boot = paired_bootstrap_rows(selected, ph2rows, ['Fixed + learned gate', 'Grad-CAM confidence',
                                                     'Gaussian adaptive control', 'Probability-retention heuristic'])
    boot.to_csv(R / 'ph2_paired_bootstrap.csv', index=False)
    comp = components(selected)
    comp.to_csv(R / 'ph2_components.csv', index=False)
    freeze_protocol(state) # verifies that serialized estimators and protocol stayed unchanged
    pred = p.argmax(1)
    clf = {'n': len(y), 'melanoma_n': int(y.sum()),
           'melanoma_auroc': float(roc_auc_score(y == 1, p[:, 1])),
           'melanoma_sensitivity': float((pred[y == 1] == 1).mean()),
           'melanoma_specificity_on_nevi': float((pred[y == 0] != 1).mean()),
           'nevus_recall': float((pred[y == 0] == 0).mean()),
           'three_class_accuracy_on_nv_mel': float((pred == y).mean()),
           'predicted_sk_fraction': float((pred == 2).mean()),
           'note': 'PH2 has no seborrheic keratosis; common and atypical nevi are merged into nevus.'}
    savejson(clf, R / 'ph2_classification.json')
    return {'summary': summary, 'bootstrap': boot, 'components': comp, 'classification': clf}
