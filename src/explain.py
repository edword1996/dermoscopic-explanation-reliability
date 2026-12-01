"""Chunk-checkpointed attribution and intervention measurements for revision 2."""
from study_core import *

def encoder(model):return torch.nn.Sequential(*list(model.children())[:-2]).eval()
def cams_from_activation(a,weight,targets):
    w=weight[targets,:,None,None];g=w/(a.shape[-1]*a.shape[-2])
    cam=(w*a).sum(1).clamp(min=0)
    den=2*g.square()+a.sum((2,3),keepdim=True)*g.pow(3)
    alpha=torch.where(den.abs()>1e-12,g.square()/(den+1e-12),torch.zeros_like(den))
    cpp=((alpha*F.relu(g)).sum((2,3),keepdim=True)*a).sum(1).clamp(min=0)
    return torch.stack([F.interpolate(v[:,None],(CONFIG['size'],CONFIG['size']),mode='bilinear',align_corners=False)[:,0] for v in [cam,cpp]],1)
def integrated_gradients(model,x,targets,nodes=64,node_batch=8):
    """Gauss-Legendre integration, signed sum, and raw/stabilized completeness diagnostics."""
    abscissa,weights=np.polynomial.legendre.leggauss(nodes)
    abscissa=(abscissa+1)/2;weights=weights/2
    total=torch.zeros_like(x,dtype=torch.float64);bs=len(x)
    for start in range(0,nodes,node_batch):
        alpha=torch.tensor(abscissa[start:start+node_batch],dtype=x.dtype)
        wi=torch.tensor(weights[start:start+node_batch],dtype=torch.float64)
        xx=(alpha[:,None,None,None,None]*x[None]).reshape(-1,*x.shape[1:]).contiguous(memory_format=torch.channels_last).detach().requires_grad_(True)
        target=targets.repeat(len(alpha));score=model(xx).gather(1,target[:,None]).sum()
        grad=torch.autograd.grad(score,xx)[0].reshape(len(alpha),bs,*x.shape[1:])
        total+=(grad.double()*wi[:,None,None,None,None]).sum(0)
    signed=x.double()*total
    with torch.no_grad():
        delta=(model(x).gather(1,targets[:,None])[:,0]-model(torch.zeros_like(x)).gather(1,targets[:,None])[:,0]).double()
    absolute=(signed.sum((1,2,3))-delta).abs()
    relative=absolute/(delta.abs()+1e-6)
    stabilized=absolute/(delta.abs()+.1)
    tolerance=CONFIG['ig_absolute_tolerance']+CONFIG['ig_relative_tolerance']*delta.abs()
    ok=absolute<=tolerance
    return signed.sum(1).clamp(min=0).float().detach(),{
       'ig_absolute_error':absolute.numpy(),'ig_relative_error':relative.numpy(),
       'ig_stabilized_error':stabilized.numpy(),'ig_delta':delta.numpy(),
       'ig_numerical_pass':ok.numpy()}
def gaussian_prior(size):
    yy,xx=np.mgrid[:size,:size]
    a=np.exp(-((xx-(size-1)/2)**2+(yy-(size-1)/2)**2)/(2*(.22*size)**2))
    return a.astype(np.float32)
def map_key(state,prefix='clean'):
    return hashlib.sha256((model_fingerprint(state['model'])+json.dumps({k:CONFIG[k] for k in ['size','ig_nodes','ig_fallback_nodes','ig_quadrature','ig_absolute_tolerance','ig_relative_tolerance']},sort_keys=True)+prefix+'attribution_schema_v5.0').encode()).hexdigest()[:24]
def map_paths(state,prefix='clean'):
    root=DATA/'maps'/map_key(state,prefix);root.mkdir(parents=True,exist_ok=True)
    return root
def get_maps(state,rows,prefix='clean'):
    """Return maps from atomic per-image checkpoints; no maps depend on reference masks."""
    root=map_paths(state,prefix);model=state['model'];images=state['images'];p=state['probabilities'];m=state['manifest']
    missing=[int(row) for row in rows if not (root/f'{m.image_id.iloc[row]}.npz').exists()]
    enc=encoder(model);started=time.perf_counter()
    for begin in range(0,len(missing),4):
        rr=np.array(missing[begin:begin+4]);x=normalize(images[rr]);target=torch.tensor(p[rr].argmax(1))
        with torch.no_grad():a=enc(x);cam=cams_from_activation(a,model.fc.weight.detach(),target)
        ig,checks=integrated_gradients(model,x,target,CONFIG['ig_nodes'])
        checks['ig64_absolute_error']=checks['ig_absolute_error'].copy()
        checks['ig64_relative_error']=checks['ig_relative_error'].copy()
        checks['ig_nodes_used']=np.full(len(rr),64)
        failed=np.flatnonzero(~checks['ig_numerical_pass'])
        if len(failed):
            refined,newchecks=integrated_gradients(model,x[failed],target[failed],CONFIG['ig_fallback_nodes'])
            ig[failed]=refined
            for key,values in newchecks.items():checks[key][failed]=values
            checks['ig_nodes_used'][failed]=CONFIG['ig_fallback_nodes']
        heat=torch.cat([cam,ig[:,None]],1).numpy()
        heat=heat/(heat.max((2,3),keepdims=True)+1e-12)
        for j,row in enumerate(rr):
            dest=root/f'{m.image_id.iloc[row]}.npz';tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,maps=heat[j].astype(np.float32),target=int(target[j]),**{k:v[j] for k,v in checks.items()})
            os.replace(tmp,dest)
        if len(missing)>0:log('IG attribution checkpoint',begin+len(rr),'/',len(missing),'elapsed',round(time.perf_counter()-started,1),'seconds')
    heat=[];checks=[]
    for row in rows:
        z=np.load(root/f'{m.image_id.iloc[row]}.npz')
        assert int(z['target'])==int(p[row].argmax()),'Cached target mismatch'
        heat.append(z['maps']);checks.append({'row':int(row),**{k:z[k].item() for k in ['ig_absolute_error','ig_relative_error','ig_stabilized_error','ig_delta','ig_numerical_pass','ig64_absolute_error','ig64_relative_error','ig_nodes_used']}})
    return np.stack(heat),pd.DataFrame(checks)
def top_masks(heat):
    heat=np.asarray(heat);flat=heat.reshape(len(heat),-1);order=np.argsort(-flat,axis=1,kind='stable')
    masks=[]
    for fraction in CONFIG['fractions']:
        mask=np.zeros_like(flat,dtype=bool);k=round(fraction*flat.shape[1]);np.put_along_axis(mask,order[:,:k],True,axis=1)
        masks.append(mask.reshape(heat.shape))
    return np.stack(masks,1)
def blur_baseline(x):
    axis=torch.arange(21,dtype=x.dtype)-10;g=torch.exp(-axis.square()/(2*5.6**2));g/=g.sum()
    kernel=(g[:,None]*g[None,:]).expand(3,1,21,21)
    return F.conv2d(F.pad(x,(10,10,10,10),mode='reflect'),kernel,groups=3)
def candidate_identity(state,rows,prefix):
    h=hashlib.sha256((map_key(state,prefix)+json.dumps(CONFIG,sort_keys=True)+'candidate_schema_v5.0').encode())
    h.update(np.asarray(rows,dtype=np.int64).tobytes())
    for rr in np.array_split(np.asarray(rows),max(1,int(np.ceil(len(rows)/64)))):
        h.update(np.ascontiguousarray(state['images'][rr]).tobytes());h.update(np.ascontiguousarray(state['masks'][rr]).tobytes())
    return h.hexdigest()[:24]
def measure_candidates(state,rows,prefix='clean',worker=None,workers=1,assemble=True):
    """All 3 explainers × 5 areas plus the spatial Gaussian control × 5 areas."""
    rows=np.asarray(rows);key=candidate_identity(state,rows,prefix)
    sharddir=DATA/'candidate_shards'/key;sharddir.mkdir(parents=True,exist_ok=True)
    model=state['model'];images=state['images'];gt=state['masks'];p=state['probabilities'];m=state['manifest'];labels=state['labels']
    from forward_backend import FastPredictor
    if '_forward' not in state:state['_forward']=FastPredictor(state)
    forward=state['_forward']
    size=CONFIG['size'];nf=len(CONFIG['fractions']);nm=4;nc=nf*nm
    yy,xx=np.mgrid[:size,:size];xx=(xx+.5)/size;yy=(yy+.5)/size
    prior=gaussian_prior(size);paths=[];started=time.perf_counter()
    for start in range(0,len(rows),4):
        rr=rows[start:start+4];bs=len(rr);dest=sharddir/f'{start:05d}.csv';paths.append(dest)
        if worker is not None and (start//4)%workers!=worker:continue
        if dest.exists():continue
        original,check=get_maps(state,rr,prefix)
        heat=np.concatenate([original,np.repeat(prior[None,None],bs,axis=0)],1)
        masks=top_masks(heat.reshape(bs*nm,size,size)).reshape(bs,nc,size,size)
        x=normalize(images[rr]);blur=blur_baseline(x);target=p[rr].argmax(1);p0=p[rr].max(1)
        mt=torch.from_numpy(masks[:,:,None].astype(np.float32));xr=x[:,None].expand(-1,nc,-1,-1,-1);br=blur[:,None].expand_as(xr)
        # Mean-fill intervention features, independent blur intervention audit, and three area/shape matched controls.
        variants=torch.cat([xr*(1-mt),xr*mt,xr*(1-mt)+br*mt],1).reshape(bs*nc*3,3,size,size)
        pp=forward(variants).numpy().reshape(bs,nc*3,3)
        selected=pp[np.arange(bs)[:,None],np.arange(nc*3)[None,:],target[:,None]]
        controls=[]
        for b,row in enumerate(rr):
            rng=np.random.default_rng(7919+int(row));shifted=[]
            for _ in range(3):
                dy=int(rng.integers(size//4,3*size//4));dx=int(rng.integers(size//4,3*size//4))
                shifted.append(np.roll(masks[b],(dy,dx),axis=(1,2)))
            controls.append(np.concatenate(shifted))
        rt=torch.from_numpy(np.stack(controls)[:,:,None].astype(np.float32));nr=nc*3
        xc=x[:,None].expand(-1,nr,-1,-1,-1);bc=blur[:,None].expand_as(xc)
        control_variants=(xc*(1-rt)+bc*rt).reshape(bs,nr,3,size,size)
        pc=forward(control_variants.reshape(bs*nr,3,size,size)).numpy().reshape(bs,nr,3)
        random_p=pc[np.arange(bs)[:,None],np.arange(nr)[None,:],target[:,None]].reshape(bs,3,nc).mean(1)
        original_advantage=random_p-selected[:,2*nc:3*nc]
        records=[]
        for b,row in enumerate(rr):
            truth=gt[row];prob=p[row];confidence=float(p0[b]);ent=float(-(prob*np.log(prob+1e-12)).sum()/np.log(3))
            for j,mask in enumerate(masks[b]):
                method=j//nf;fraction=CONFIG['fractions'][j%nf];a=heat[b,method]
                inter=int((mask&truth).sum());union=int((mask|truth).sum());iou=inter/max(union,1);dice=2*inter/max(int(mask.sum()+truth.sum()),1)
                mass=a/(a.sum()+1e-12);valid=bool(a.max()-a.min()>1e-8)
                numerical=bool(check.ig_numerical_pass.iloc[b]) if method==2 else True
                perimeter=np.abs(np.diff(mask.astype(float),axis=0)).sum()+np.abs(np.diff(mask.astype(float),axis=1)).sum()
                centroid=np.sqrt(((xx*mask).sum()/mask.sum()-.5)**2+((yy*mask).sum()/mask.sum()-.5)**2)
                border=np.zeros_like(mask);width=round(.05*size);border[:width]=True;border[-width:]=True;border[:,:width]=True;border[:,-width:]=True
                advantage=float(random_p[b,j]-selected[b,2*nc+j])
                # The endpoint stays comparable to v1. Numerical eligibility is tracked separately.
                failure=(not valid) or iou<CONFIG['primary_iou'] or advantage<=CONFIG['faithfulness_margin']
                records.append({'row':int(row),'image_id':m.image_id.iloc[row],'label':int(labels[row]),'predicted':int(target[b]),
                 'correct':bool(labels[row]==target[b]),'candidate':j,'method':METHODS[method],'fraction':fraction,
                 'actual_fraction':float(mask.mean()),'iou':iou,'dice':dice,'pointing':bool(truth[np.unravel_index(a.argmax(),a.shape)]),
                 'lesion_energy':float(mass[truth].sum()),'faithfulness_advantage':advantage,'failure':bool(failure),
                 'native_torch_faithfulness_advantage':float(original_advantage[b,j]),'forward_backend':'PyTorch CPU FP32',
                 'confidence':confidence,'entropy':ent,'margin':float(np.sort(prob)[-1]-np.sort(prob)[-2]),
                 'saliency_mass':float(mass[mask].sum()),'centroid_distance':float(centroid),
                 'compactness':float(4*np.pi*mask.sum()/(perimeter**2+1e-9)),
                 'border_fraction':float((mask&border).sum()/mask.sum()),
                 'map_entropy':float(-(mass*np.log(mass+1e-12)).sum()/np.log(size*size)),
                 'mean_delete_drop':float(p0[b]-selected[b,j]),'mean_keep_drop':float(p0[b]-selected[b,nc+j]),
                 'valid_map':int(valid),'numerical_pass':int(numerical),
                 'ig_residual_scaled':float(check.ig_stabilized_error.iloc[b]) if method==2 else 0.,
                 **{f'method_{k}':int(method==k) for k in range(4)}})
        df=pd.DataFrame(records);tmp=dest.with_suffix('.tmp.csv');df.to_csv(tmp,index=False);os.replace(tmp,dest)
        if start%40==0:log('Intervention checkpoint',start+bs,'/',len(rows),'elapsed',round(time.perf_counter()-started,1),'seconds')
    if not assemble:return None
    # Read even newly written shards with round-trip floats: cold/warm runs have identical scoring inputs.
    result=pd.concat([pd.read_csv(path,float_precision='round_trip') for path in paths],ignore_index=True)
    result.to_csv(R/(prefix+'_candidate_metrics.csv'),index=False)
    savejson({'key':key,'n_images':len(rows),'n_candidates':len(result),'seconds_this_call':time.perf_counter()-started,
      'forward_variants_per_image':nc*6,'model_hash':model_fingerprint(model)},R/(prefix+'_candidate_measurements.json'))
    return result

def run_explanations(state):
    rows=np.sort(np.concatenate([state['roles']['selector_pool'],state['roles']['locked_test']]))
    state['explanation_rows']=rows
    metric_path=R/'clean_candidate_metrics.csv';meta_path=R/'clean_candidate_measurements.json'
    if metric_path.exists() and meta_path.exists() and (R/'ig_completeness.csv').exists():
        info=json.loads(meta_path.read_text())
        key=candidate_identity(state,rows,'clean')
        if info.get('key')==key and info.get('csv_sha256')==hashlib.sha256(metric_path.read_bytes()).hexdigest() and info.get('ig_checks_sha256')==hashlib.sha256((R/'ig_completeness.csv').read_bytes()).hexdigest():
            frame=pd.read_csv(metric_path,float_precision='round_trip')
            assert len(frame)==len(rows)*20 and frame.groupby('row').size().eq(20).all()
            state['candidates']=frame;log('Loaded hash-validated complete candidate measurements:',len(frame));return state
    # Attribution checkpoints complete before the more numerous forward intervention measurements.
    root=map_paths(state);missing=[r for r in rows if not (root/f'{state["manifest"].image_id.iloc[r]}.npz').exists()]
    started=time.perf_counter()
    for start in range(0,len(missing),16):
        get_maps(state,missing[start:start+16]);log('Completed attribution cases',start+len(missing[start:start+16]),'/',len(missing),'elapsed',round(time.perf_counter()-started,1))
    records=[]
    for row in rows:
        z=np.load(root/f'{state["manifest"].image_id.iloc[row]}.npz')
        records.append({'row':int(row),**{k:z[k].item() for k in z.files if k.startswith('ig')}})
    check=pd.DataFrame(records);check.to_csv(R/'ig_completeness.csv',index=False)
    savejson({'seconds_this_call':time.perf_counter()-started,'n_images':len(rows),'nodes':64,'flip_attributions':'separate small audit only'},R/'attribution_runtime.json')
    state['candidates']=measure_candidates(state,rows)
    info=json.loads(meta_path.read_text());info['csv_sha256']=hashlib.sha256(metric_path.read_bytes()).hexdigest()
    info['ig_checks_sha256']=hashlib.sha256((R/'ig_completeness.csv').read_bytes()).hexdigest();savejson(info,meta_path)
    return state

if __name__=='__main__':
    from current_state import load_state
    run_explanations(load_state())
