"""Validation-only comparison with a stronger ImageNet feature encoder."""
from study_core import *
from torchvision.models import efficientnet_b0,EfficientNet_B0_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import math

TRAINING={
 'protocol_version':3,'seed':20261121,'max_epochs':30,'min_epochs':20,
 'warmup_epochs':2,'warmup_start_factor':.1,'patience':5,'min_delta':1e-4,
 'body_learning_rate':1e-4,'head_learning_rate':1e-3,'final_lr_factor':.01,
 'weight_decay':1e-4,'label_smoothing':.05,'gradient_clip':5.,'batch_size':32,
 'class_balance':'CrossEntropyLoss weight = n_fit / (3 * class_count_fit)',
 'selection_metric':'official_two_task_mean_auroc',
 'augmentation':'RandomResizedCrop(.85–1), horizontal/vertical flips, discrete rotations 0/90/180/270 degrees, light colour jitter',
 'batchnorm':'running statistics frozen; affine parameters trained',
 'test_used_for_selection':False}

def atomic_torch_save(obj,path):
    path=Path(path);tmp=path.with_suffix('.tmp.pt');torch.save(obj,tmp);os.replace(tmp,path)

def lr_factor(step,total_steps,warmup_steps):
    low=TRAINING['warmup_start_factor'];floor=TRAINING['final_lr_factor']
    if step<warmup_steps:return low+(1-low)*(step+1)/warmup_steps
    progress=(step-warmup_steps)/max(total_steps-warmup_steps-1,1)
    return floor+(1-floor)*.5*(1+math.cos(math.pi*min(progress,1.)))

class EfficientClassifier(torch.nn.Module):
    def __init__(self,pretrained=True):
        super().__init__();base=efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features=base.features;self.avgpool=torch.nn.AdaptiveAvgPool2d(1);self.fc=torch.nn.Linear(1280,3)
    def forward(self,x):return self.fc(self.avgpool(self.features(x)).flatten(1))

def efficient_candidate(state):
    model=EfficientClassifier().eval()
    for p in model.parameters():p.requires_grad_(False)
    fpath=DATA/'efficientnet_b0_224_features.npy'
    if fpath.exists():features=np.load(fpath)
    else:
        out=[];start=time.perf_counter()
        with torch.no_grad():
            for rr in np.array_split(np.arange(len(state['images'])),int(np.ceil(len(state['images'])/32))):
                out.append(model.avgpool(model.features(normalize(state['images'][rr]))).flatten(1).contiguous().numpy())
        features=np.ascontiguousarray(np.concatenate(out));np.save(fpath,features)
        log('EfficientNet-B0 frozen feature seconds:',round(time.perf_counter()-start,1))
    fit=state['roles']['classifier_fit'];val=state['roles']['classifier_validation'];labels=state['labels']
    scaler=StandardScaler().fit(features[fit]);prior=np.bincount(labels[fit],minlength=3)/len(fit);offset=np.log(prior);offset-=offset.mean()
    trials=[];models=[]
    for C in [.01,.1,1.]:
        clf=LogisticRegression(C=C,class_weight='balanced',max_iter=3000,solver='lbfgs',random_state=41)
        clf.fit(scaler.transform(features[fit]),labels[fit]);W=clf.coef_/scaler.scale_[None,:];b=clf.intercept_-(W*scaler.mean_[None,:]).sum(1)
        for strength in CONFIG['operating_point_grid']:
            logits=features[val]@W.T+b+strength*offset
            logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True)
            trials.append({'C':C,'prior_strength':strength,**metrics(labels[val],p)});models.append((W,b+strength*offset))
    best=max(range(len(trials)),key=lambda i:(trials[i]['official_two_task_mean_auroc'],-trials[i]['log_loss'],-trials[i]['C'],-trials[i]['prior_strength']))
    W,b=models[best]
    with torch.no_grad():model.fc.weight.copy_(torch.tensor(W,dtype=torch.float32));model.fc.bias.copy_(torch.tensor(b,dtype=torch.float32))
    pd.DataFrame(trials).to_csv(R/'efficientnet_validation_grid.csv',index=False)
    measured=metrics(labels[val],predict_images(model,state['images'],val))
    log('EfficientNet-B0 candidate validation:',measured)
    return model,measured,trials[best]

def finetune_efficient(model,state):
    path=R/'efficientnet_refined_auroc.pt';meta=R/'efficientnet_refinement_auroc_complete.json';resume=R/'efficientnet_auroc_resume.pt'
    fit=state['roles']['classifier_fit'];val=state['roles']['classifier_validation'];y=state['labels']
    identity=hashlib.sha256((model_fingerprint(model)+json.dumps(TRAINING,sort_keys=True)).encode())
    for rr in [fit,val]:
        identity.update(np.asarray(rr,dtype=np.int64).tobytes());identity.update(y[rr].tobytes());identity.update(np.ascontiguousarray(state['images'][rr]).tobytes())
    signature=identity.hexdigest()
    if path.exists() and meta.exists():
        info=json.loads(meta.read_text())
        if info.get('signature')==signature:
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return model.eval(),info
    seed_everything(TRAINING['seed']);model=model.to(memory_format=torch.channels_last).eval()
    initial=metrics(y[val],predict_images(model,state['images'],val));best=initial[TRAINING['selection_metric']];best_epoch=0;stale=0;start_epoch=0;history=[]
    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    for p in model.parameters():p.requires_grad_(True)
    optimizer=torch.optim.AdamW([{'params':model.features.parameters(),'lr':TRAINING['body_learning_rate']},
       {'params':model.fc.parameters(),'lr':TRAINING['head_learning_rate']}],weight_decay=TRAINING['weight_decay'])
    loader=DataLoader(ImageSet(state['images'],y,fit,True),batch_size=TRAINING['batch_size'],shuffle=True,num_workers=0)
    counts=np.bincount(y[fit],minlength=3);weights=len(fit)/(3*counts)
    criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32),label_smoothing=TRAINING['label_smoothing'])
    if resume.exists():
        checkpoint=torch.load(resume,map_location='cpu',weights_only=True)
        if checkpoint.get('signature')==signature:
            model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
            best_state=checkpoint['best_model'];best=checkpoint['best'];best_epoch=checkpoint['best_epoch'];stale=checkpoint['stale'];start_epoch=checkpoint['epoch'];history=checkpoint['history']
            torch.set_rng_state(checkpoint['torch_rng']);random.setstate(checkpoint['python_rng'])
            nr=checkpoint['numpy_rng'];np.random.set_state((nr[0],np.array(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]))
            log('Resumed complete training epoch',start_epoch,'best official validation AUROC',best)
    total_steps=len(loader)*TRAINING['max_epochs'];warmup_steps=len(loader)*TRAINING['warmup_epochs']
    for epoch in range(start_epoch,TRAINING['max_epochs']):
        started=time.perf_counter();model.train()
        for layer in model.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
        loss_total=0.;n=0;lr_start=None
        for batch_index,(x,target) in enumerate(loader):
            factor=lr_factor(epoch*len(loader)+batch_index,total_steps,warmup_steps)
            for group,base_lr in zip(optimizer.param_groups,[TRAINING['body_learning_rate'],TRAINING['head_learning_rate']]):group['lr']=base_lr*factor
            if lr_start is None:lr_start=[g['lr'] for g in optimizer.param_groups]
            x=x.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True);loss=criterion(model(x),target);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),TRAINING['gradient_clip']);optimizer.step()
            loss_total+=loss.item()*len(x);n+=len(x)
        model.eval();vm=metrics(y[val],predict_images(model,state['images'],val))
        rec={'epoch':epoch+1,'loss':loss_total/n,'body_lr_start':lr_start[0],'body_lr_end':optimizer.param_groups[0]['lr'],
          'head_lr_start':lr_start[1],'head_lr_end':optimizer.param_groups[1]['lr'],**vm,'seconds':time.perf_counter()-started}
        rec=json.loads(json.dumps(rec,default=lambda v:v.item()));history.append(rec)
        value=vm[TRAINING['selection_metric']]
        if value>best+TRAINING['min_delta']:
            best=float(value);best_epoch=epoch+1;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elif epoch+1>TRAINING['warmup_epochs']:stale+=1
        nr=np.random.get_state();rng=[nr[0],nr[1].tolist(),int(nr[2]),int(nr[3]),float(nr[4])]
        atomic_torch_save({'signature':signature,'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
           'best_model':best_state,'best':best,'best_epoch':best_epoch,'stale':stale,'history':history,
           'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':rng},resume)
        pd.DataFrame(history).to_csv(R/'efficientnet_refinement_auroc_history.csv',index=False)
        log('EfficientNet AUROC fine-tuning',rec,'best epoch',best_epoch,'stale',stale)
        if epoch+1>=TRAINING['min_epochs'] and stale>=TRAINING['patience']:
            log('Early stopping at epoch',epoch+1);break
    model.load_state_dict(best_state);model.eval();atomic_torch_save(best_state,path)
    info={'signature':signature,'training':TRAINING,'epochs_run':len(history),'best_epoch':best_epoch,
       'best_validation_official_two_task_auroc':best,'initial_validation':initial,'class_counts_classifier_fit':counts.tolist(),
       'class_weights':weights.tolist(),'selection':'Mean validation AUROC MEL and SK; epoch zero is an explicit fallback; no test outcomes used',
       'best_checkpoint_hash':model_fingerprint(model),'stopping_reason':'patience 5 after minimum 20 epochs' if len(history)<30 else 'maximum 30 epochs'}
    savejson(info,meta);return model,info

def prepare_final_state():
    # Both candidate models and all operating-point choices use development/validation only.
    meta=R/'backbone_selection_step1_auroc.json';checkpoint=R/'study_model_step1_auroc.pt'
    cached=json.loads(meta.read_text()) if meta.exists() else None
    if cached is not None and checkpoint.exists() and cached.get('protocol_version')==3 and cached.get('training')==TRAINING:
        m,images,masks,labels,roles=load_data()
        state={'manifest':m,'images':images,'masks':masks,'labels':labels,'roles':roles}
        info=cached
        if info['selected_backbone']=='EfficientNet-B0':model=EfficientClassifier(pretrained=False).eval()
        else:
            model=resnet18(weights=None);model.fc=torch.nn.Linear(512,3);model.eval()
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    else:
        if (R/'analysis_refined.pt').exists():
            m,images,masks,labels,roles=load_data();r18=resnet18(weights=None);r18.fc=torch.nn.Linear(512,3)
            r18.load_state_dict(torch.load(R/'analysis_refined.pt',map_location='cpu',weights_only=True));r18.eval()
            state={'manifest':m,'images':images,'masks':masks,'labels':labels,'roles':roles,'model':r18}
        else:state=prepare_training(evaluate=False);r18=state['model']
        val=state['roles']['classifier_validation'];labels=state['labels']
        r18m=metrics(labels[val],predict_images(r18,state['images'],val))
        eff,initial,hyper=efficient_candidate(state)
        eff,refinement=finetune_efficient(eff,state)
        effm=metrics(labels[val],predict_images(eff,state['images'],val))
        choose_eff=effm['official_two_task_mean_auroc']>r18m['official_two_task_mean_auroc']+1e-6
        model=eff if choose_eff else r18
        info={'selected_backbone':'EfficientNet-B0' if choose_eff else 'ResNet18',
          'protocol_version':3,'training':TRAINING,
          'selected_training':'ImageNet initialization, official-AUROC-selected logistic head, weighted full-backbone fine-tuning with warmup and early stopping' if choose_eff else 'Previously refined ResNet18 retained by official two-task validation AUROC',
          'selection_rule':'Choose the higher mean validation AUROC MEL and SK; retain ResNet18 on a numerical tie. Test is not used.',
          'validation_resnet18':r18m,'validation_efficientnet_b0':effm,'efficientnet_hyperparameters':hyper,'efficientnet_refinement':refinement,
          'test_used_for_selection':False,'selection_status':'Post-review exploratory source study; no fresh confirmatory holdout.'}
        savejson(info,meta);torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},checkpoint)
    for p in model.parameters():p.requires_grad_(False)
    model.eval();state['model']=model;state['backbone_selection']=info
    state['probabilities']=evaluate_classifier(model,state['images'],labels,state['roles'])
    return state

def apply_prior_correction(model,state):
    """Validation-F1 bias correction of a freshly loaded, uncorrected checkpoint.

    Call prepare_final_state() first on every rerun to avoid cumulative bias shifts.
    Neither test labels nor test predictions enter selection of s.
    """
    fit=state['roles']['classifier_fit'];val=state['roles']['classifier_validation']
    y=state['labels'];model.eval()
    log_prior=np.log(np.bincount(y[fit],minlength=3)/len(fit))
    log_prior-=log_prior.mean()
    with torch.no_grad():
        logits=torch.cat([model(normalize(state['images'][rr]))
            for rr in np.array_split(val,int(np.ceil(len(val)/32)))]).cpu().numpy()
    rows=[]
    for s in [0.,.25,.5,.75,1.]:
        z=logits+s*log_prior;z-=z.max(1,keepdims=True)
        p=np.exp(z);p/=p.sum(1,keepdims=True)
        rows.append({'s':s,**metrics(y[val],p)})
    table=pd.DataFrame(rows);table.to_csv(R/'prior_correction_validation.csv',index=False)
    s_star=float(table.sort_values(['macro_f1','s'],ascending=[False,True],kind='stable').iloc[0].s)
    with torch.no_grad():
        model.fc.bias.add_(torch.tensor(s_star*log_prior,dtype=model.fc.bias.dtype,device=model.fc.bias.device))
    savejson({'s_star':s_star,'log_prior':log_prior.tolist(),
        'selection':'validation macro-F1; test not used'},R/'prior_correction.json')
    return model,s_star,table

if __name__=='__main__':
    raise SystemExit('Steps 2-4 use the frozen corrected checkpoint. Run python run_steps_2_4.py; classifier retraining is disabled in this entry point.')
