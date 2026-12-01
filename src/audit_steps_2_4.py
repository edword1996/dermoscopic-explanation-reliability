"""Scientific checks independent of test-driven protocol changes."""
from study_core import *
import ranking
from explain import map_paths, encoder, cams_from_activation
from steps_2_4 import prior_overlap_frame

def audit_inputs(state):
    train,dev,cal=ranking.partition(state['roles']['selector_pool'],17)
    test=state['roles']['locked_test']
    assert len(train)==313 and len(dev)==156 and len(cal)==315 and len(test)==593
    for a,b in [(train,dev),(train,cal),(train,test),(dev,test),(cal,test)]:
        assert set(a).isdisjoint(b)
    assert not set(FEATURES)&{'iou','dice','lesion_energy','label','correct','failure','mask_area'}
    assert 'prior_overlap' in FEATURES and 'prior_overlap' in SPATIAL
    for bundle in state['policy_bundles'].values():
        assert bundle['no_prior_overlap']==[f for f in FEATURES if f!='prior_overlap']
        assert 'prior_overlap' not in bundle['no_spatial']
        assert bundle['models']['full'].get_params()==bundle['models']['no_prior_overlap'].get_params()
    c=state['candidates']
    assert c.groupby('row').size().eq(20).all() and c.row.nunique()==1377
    assert c.groupby(['row','method']).fraction.nunique().eq(5).all()
    assert c.prior_overlap.between(0,1).all()
    assert c.loc[c.method=='Gaussian prior','prior_overlap'].eq(1).all()
    # Feature function succeeds with reference masks/labels entirely absent.
    rr=train[:2]
    narrow={k:state[k] for k in ['model','manifest']}
    a=prior_overlap_frame(narrow,rr)
    b=prior_overlap_frame(state,rr)
    pd.testing.assert_frame_equal(a,b)
    files=[p for p in map_paths(state).glob('*.npz') if not p.name.endswith('.tmp.npz')]
    assert len(files)==1377
    savejson({'passed':True,'n_images':1377,'candidates_per_image':20,
              'features_exclude_ground_truth':True,'prior_overlap_without_reference_masks':True,
              'gaussian_prior_overlap_equals_one':True,'no_spatial_removes_prior_overlap':True,
              'roles_disjoint':True,'model_hash':model_fingerprint(state['model'])},R/'step2_input_audit.json')

def development_sanity(state):
    rows=ranking.partition(state['roles']['selector_pool'],17)[0][:16]
    model=state['model'];x=normalize(state['images'][rows]).requires_grad_(True)
    enc=encoder(model);a=enc(x);target=torch.tensor(state['probabilities'][rows].argmax(1))
    logits=model.fc(a.mean((2,3)))
    cache_error=float(np.max(np.abs(logits.detach().softmax(1).numpy()-state['probabilities'][rows])))
    assert cache_error<1e-5,cache_error
    assert np.array_equal(logits.detach().argmax(1).numpy(),state['probabilities'][rows].argmax(1))
    grad=torch.autograd.grad(logits.gather(1,target[:,None]).sum(),a)[0]
    explicit=(grad.mean((2,3),keepdim=True)*a).sum(1).clamp(min=0)
    explicit=F.interpolate(explicit[:,None],(224,224),mode='bilinear',align_corners=False)[:,0].detach().numpy()
    original=cams_from_activation(a.detach(),model.fc.weight.detach(),target).detach().numpy()
    analytic=original[:,0];analytic/=analytic.max((1,2),keepdims=True)+1e-12
    explicit/=explicit.max((1,2),keepdims=True)+1e-12
    error=float(np.max(np.abs(analytic-explicit)))
    assert error<1e-4,error
    generator=torch.Generator().manual_seed(17083)
    random_weight=torch.randn(model.fc.weight.shape,generator=generator)*.02
    changed=cams_from_activation(a.detach(),random_weight,target).detach().numpy()
    checks=[]
    for j,name in enumerate(['Grad-CAM','Grad-CAM++']):
        for i,row in enumerate(rows):
            rho=spearmanr(original[i,j].ravel(),changed[i,j].ravel()).statistic
            checks.append({'row':int(row),'method':name,'head_randomization_spearman':float(rho)})
    pd.DataFrame(checks).to_csv(R/'development_head_randomization.csv',index=False)
    savejson({'development_rows':rows.tolist(),'gradcam_analytic_vs_autograd_max_abs':error,'cached_classifier_probability_max_abs_error':cache_error,
              'protocol_selection_affected':False,'targets':'Original predicted class, held fixed after head randomization',
              'randomization':'One complete fc-weight randomization; no backbone randomization; diagnostic, not full Adebayo battery'},R/'development_sanity.json')

def frozen_digest():
    return hashlib.sha256((R/'frozen_protocol.json').read_bytes()).hexdigest()
