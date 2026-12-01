"""Revision protocol: fine-tuned classifier and reliability ranking, with measured audits."""
from pathlib import Path
import hashlib,json,os,random,time,platform
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from torchvision.models import resnet18,ResNet18_Weights
from PIL import Image
from scipy.stats import beta,spearmanr
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,log_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA=ROOT/'data';R=ROOT/'results';R.mkdir(exist_ok=True)
CONFIG={
 'revision':5,'size':224,'classifier_seed':20261119,'selector_seeds':[17,29,43,59,71],
 'classifier_max_epochs':18,'minimum_epochs':12,'patience':4,'batch_size':32,
 'operating_point_grid':[0.,.25,.5,.75,1.],
 'full_refinement_epochs':6,'refinement_selection':'validation macro F1',
 'fractions':[.05,.10,.20,.40,.60],'ig_nodes':64,'ig_fallback_nodes':128,'ig_quadrature':'Gauss-Legendre',
 'ig_absolute_tolerance':.02,'ig_relative_tolerance':.05,'threads':4,
 'primary_iou':.30,'faithfulness_margin':0.,'random_controls':3,
 'primary_policy':'Adaptive audited','primary_seed':17,'primary_risk_budget':.20,
 'risk_budgets':[.1,.2,.3,.4,.5,.6,.7,.8,.9],
 'confidence_delta':.05,'threshold_quantiles':list(np.linspace(0,.95,11)),
 'bootstrap_repetitions':1000,'test_status':'Previously inspected ISIC2017 test: exploratory re-analysis; not a new confirmatory holdout.',
 'primary_claim':'Reliability ranking, not certified clinical deployment or state-of-the-art classification.',
 'primary_explainers':['Grad-CAM','Integrated Gradients'],
 'gradcam_plusplus_status':'Diagnostic baseline; excluded from the main selector because of prior head-randomization failure.',
 'feature_policy':'No per-case flip feature; equivariance is audited separately to keep equal definitions across methods.'}
CONFIG['intervention_backend']='Local PyTorch CPU FP32 for all interventions; no ONNX Runtime, no approximate forward backend, no external telemetry'
CONFIG['rf_tuning']='Seed 17 selector-fit only; GroupKFold(5) by image; pooled OOF selected-candidate AURC; ties shallow depth then larger leaf'
CONFIG['ph2_resize']='RGB max dimension 256 then 224x224 bilinear; masks same intermediate size then nearest 224x224'
CONFIG['prior_overlap']='Candidate vs Gaussian same-area binary IoU; no reference lesion mask'
CONFIG['external_evaluation']='Apply serialized ISIC-fitted policy bundles; no PH2 fitting or threshold selection'
CONFIG['classifier_checkpoint']='study_model_final_corrected.pt'
CONFIG['preplanned_feature_ablation']='Adaptive no prior_overlap; all other features, screening and selected RF hyperparameters unchanged'
CONFIG['gradient_memory_format']='channels_last FP32; float64 accumulation of quadrature gradients'
METHODS=['Grad-CAM','Grad-CAM++','Integrated Gradients','Gaussian prior']
CLASS_NAMES=['Nevus','Melanoma','Seborrheic keratosis']
MEAN=torch.tensor([.485,.456,.406]).reshape(1,3,1,1)
STD=torch.tensor([.229,.224,.225]).reshape(1,3,1,1)
FEATURES=['method_0','method_1','method_2','method_3','fraction','confidence','entropy','margin',
 'saliency_mass','centroid_distance','compactness','border_fraction','map_entropy',
 'mean_delete_drop','mean_keep_drop','valid_map','numerical_pass','ig_residual_scaled','prior_overlap']
SPATIAL=['fraction','saliency_mass','centroid_distance','compactness','border_fraction','map_entropy','prior_overlap']
INTERVENTION=['mean_delete_drop','mean_keep_drop']
torch.set_num_threads(CONFIG['threads'])

def log(*x):print(*x,flush=True)
def savejson(obj,path):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def seed_everything(seed):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
def normalize(images):
    x=torch.from_numpy(np.ascontiguousarray(images)).permute(0,3,1,2).float()/255
    return (x-MEAN)/STD
def load_data():
    m=pd.read_csv(DATA/'manifest.csv');fixed=pd.read_csv(DATA/'fixed_roles_v1.csv')
    assert np.array_equal(m.image_id,fixed.image_id),'Image order changed.'
    for col in ['role','include','group']:m[col]=fixed[col].to_numpy()
    z=np.load(DATA/'isic2017_224.npz');images=z['images'];masks=z['masks'];labels=z['labels']
    m['mask_area']=masks.mean((1,2));m.to_csv(R/'data_manifest.csv',index=False)
    roles={name:np.flatnonzero(m.role==name) for name in ['classifier_fit','classifier_validation','selector_pool','locked_test']}
    assert set(roles['classifier_fit']).isdisjoint(roles['locked_test'])
    assert len(set().union(*[set(v) for v in roles.values()]))==sum(map(len,roles.values()))
    return m,images,masks,labels,roles

class ImageSet(Dataset):
    def __init__(self,images,labels,rows,augment=False,right_angle_rotations=True):
        self.images=images;self.labels=labels;self.rows=np.asarray(rows)
        self.transform=T.Compose([T.RandomResizedCrop(224,scale=(.85,1.),ratio=(.9,1.1)),
          T.RandomHorizontalFlip(),T.RandomVerticalFlip(),
          T.RandomChoice([T.RandomRotation((angle,angle)) for angle in [0,90,180,270]]) if right_angle_rotations else T.RandomRotation(20),
          T.ColorJitter(brightness=.1,contrast=.1,saturation=.05),T.ToTensor(),
          T.Normalize([.485,.456,.406],[.229,.224,.225])]) if augment else None
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        x=self.transform(Image.fromarray(self.images[row])) if self.transform else normalize(self.images[row:row+1])[0]
        return x,int(self.labels[row])

@torch.no_grad()
def predict_tensor(model,x,batch=32):
    return torch.cat([model(b.contiguous(memory_format=torch.channels_last)).softmax(1).cpu() for b in x.split(batch)])
@torch.no_grad()
def predict_images(model,images,rows):
    return np.concatenate([predict_tensor(model,normalize(images[rr])).numpy() for rr in np.array_split(np.asarray(rows),max(1,int(np.ceil(len(rows)/32))))])
def metrics(y,p):
    pred=p.argmax(1);aucs=[roc_auc_score(y==c,p[:,c]) for c in range(3)]
    return {'n':len(y),'accuracy':accuracy_score(y,pred),'balanced_accuracy':balanced_accuracy_score(y,pred),
      'macro_f1':f1_score(y,pred,average='macro'),'macro_auroc':float(np.mean(aucs)),
      'melanoma_auroc':aucs[1],'seborrheic_keratosis_auroc':aucs[2],
      'official_two_task_mean_auroc':float(np.mean([aucs[1],aucs[2]])),
      'log_loss':log_loss(y,p,labels=[0,1,2]),'brier':float(np.mean(np.sum((p-np.eye(3)[y])**2,1)))}
def model_fingerprint(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def create_model():
    model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1);model.fc=torch.nn.Linear(512,3)
    return model
def set_phase(model,phase):
    for p in model.parameters():p.requires_grad_(False)
    for p in model.fc.parameters():p.requires_grad_(True)
    if phase>=1:
        for p in model.layer4.parameters():p.requires_grad_(True)
    if phase>=2:
        for p in model.layer3.parameters():p.requires_grad_(True)
    groups=[{'params':list(model.fc.parameters()),'lr':1e-3 if phase==0 else (5e-4 if phase==1 else 2e-4)}]
    if phase>=1:groups.append({'params':list(model.layer4.parameters()),'lr':1e-4})
    if phase>=2:groups.append({'params':list(model.layer3.parameters()),'lr':5e-5})
    return torch.optim.AdamW(groups,weight_decay=1e-4)
def train_classifier(images,labels,roles):
    path=R/'finetuned_resnet18.pt';meta=R/'training_complete.json'
    seed_everything(CONFIG['classifier_seed']);model=create_model()
    if path.exists() and meta.exists():
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
        log('Loaded completed fine-tuned checkpoint:',meta)
        return model
    fit=roles['classifier_fit'];val=roles['classifier_validation']
    # Preserve the historical ResNet baseline augmentation; new EfficientNet uses the default 90-degree policy.
    loader=DataLoader(ImageSet(images,labels,fit,True,right_angle_rotations=False),batch_size=CONFIG['batch_size'],shuffle=True,num_workers=0)
    weights=len(fit)/(3*np.bincount(labels[fit],minlength=3));criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32),label_smoothing=.05)
    history=[];best=-np.inf;stale=0;phase_old=-1;start=time.perf_counter()
    # Schedule and stopping use validation only. Previously inspected test is not read here.
    for epoch in range(CONFIG['classifier_max_epochs']):
        phase=0 if epoch<2 else (1 if epoch<10 else 2)
        if phase!=phase_old:
            optimizer=set_phase(model,phase);phase_old=phase
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=2 if phase==0 else 8,eta_min=1e-6)
        model.train()
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
        total=0.;correct=0;n=0;epstart=time.perf_counter()
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True);out=model(x);loss=criterion(out,y);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
            optimizer.step();total+=float(loss.detach())*len(y);correct+=int((out.argmax(1)==y).sum());n+=len(y)
        scheduler.step();model.eval();v=metrics(labels[val],predict_images(model,images,val))
        rec={'epoch':epoch+1,'phase':phase,'train_loss':total/n,'augmented_train_accuracy':correct/n,
            'validation_macro_f1':v['macro_f1'],'validation_macro_auroc':v['macro_auroc'],'validation_accuracy':v['accuracy'],
            'epoch_seconds':time.perf_counter()-epstart}
        history.append(rec);pd.DataFrame(history).to_csv(R/'training_history.csv',index=False)
        improved=v['macro_auroc']>best+1e-5
        if improved:
            best=v['macro_auroc'];stale=0
            torch.save({k:t.detach().cpu() for k,t in model.state_dict().items()},path)
            savejson({'best_epoch':epoch+1,'validation':v,'selection_metric':'validation macro AUROC','test_used_for_selection':False},R/'checkpoint_selection.json')
        else:stale+=1
        log('Fine-tuning',rec,'best=',round(best,4))
        if epoch+1>=CONFIG['minimum_epochs'] and stale>=CONFIG['patience']:break
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
    savejson({'seconds':time.perf_counter()-start,'epochs_executed':len(history),'model_hash':model_fingerprint(model),
      'training_scope':'fc warmup; layer4; layer3+4; all batchnorm running statistics frozen','selection':'validation only'},meta)
    return model
def evaluate_classifier(model,images,labels,roles):
    predfile=R/'diagnostic_predictions.csv';identity=model_fingerprint(model)
    if predfile.exists() and (R/'classifier_evaluation_complete.json').exists():
        if json.loads((R/'classifier_evaluation_complete.json').read_text())['model_hash']==identity:
            return pd.read_csv(predfile)[['p_0','p_1','p_2']].to_numpy()
    p=predict_images(model,images,np.arange(len(images)))
    result={name:metrics(labels[rows],p[rows]) for name,rows in roles.items() if name!='selector_pool'}
    savejson(result,R/'classification_metrics.json')
    pd.DataFrame({'row':np.arange(len(images)),'label':labels,'predicted':p.argmax(1),**{f'p_{i}':p[:,i] for i in range(3)}}).to_csv(predfile,index=False)
    savejson({'model_hash':identity,'test_status':CONFIG['test_status']},R/'classifier_evaluation_complete.json')
    log('Measured revised classifier:',result)
    return p

def adjust_operating_point(model,images,labels,roles):
    """Validation-only class-prior correction for an inverse-frequency-weighted loss.

    Weighted CE estimates a class-reweighted posterior. Adding lambda*log(training
    prior) to logits partially reverses that weighting. Lambda is selected using
    validation macro F1, never test outcomes. The resulting bias is part of the
    exact model subsequently explained.
    """
    val=roles['classifier_validation'];fit=roles['classifier_fit']
    p=predict_images(model,images,val);prior=np.bincount(labels[fit],minlength=3)/len(fit)
    offset=np.log(prior);offset-=offset.mean();trials=[]
    for strength in CONFIG['operating_point_grid']:
        logits=np.log(p+1e-12)+strength*offset[None]
        logits-=logits.max(1,keepdims=True);q=np.exp(logits);q/=q.sum(1,keepdims=True)
        trials.append({'strength':strength,**metrics(labels[val],q)})
    best=max(trials,key=lambda x:(x['macro_f1'],x['accuracy'],-x['strength']))
    with torch.no_grad():model.fc.bias.add_(torch.tensor(best['strength']*offset,dtype=torch.float32))
    pd.DataFrame(trials).to_csv(R/'operating_point_validation.csv',index=False)
    savejson({'selected_strength':best['strength'],'selection':'validation macro F1; ties validation accuracy then smaller correction',
      'test_used':False,'training_class_prior':prior.tolist()},R/'operating_point_selection.json')
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},R/'analysis_resnet18.pt')
    log('Validation-only operating point:',best)
    return model

def refine_full_backbone(model,images,labels,roles):
    path=R/'analysis_refined.pt';meta=R/'refinement_complete.json'
    if path.exists() and meta.exists():
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval();return model
    seed_everything(20261120);fit=roles['classifier_fit'];val=roles['classifier_validation']
    baseline=metrics(labels[val],predict_images(model,images,val));best=baseline['macro_f1'];best_epoch=0
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)
    for param in model.parameters():param.requires_grad_(True)
    head_ids={id(p) for p in model.fc.parameters()}
    optimizer=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in head_ids],'lr':2e-5},
        {'params':list(model.fc.parameters()),'lr':1e-4}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=CONFIG['full_refinement_epochs'],eta_min=1e-6)
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
    loader=DataLoader(ImageSet(images,labels,fit,True,right_angle_rotations=False),batch_size=32,shuffle=True,num_workers=0)
    history=[];started=time.perf_counter()
    for epoch in range(CONFIG['full_refinement_epochs']):
        model.train()
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
        loss_sum=0.;n=0;correct=0;epstart=time.perf_counter()
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True);out=model(x);loss=criterion(out,y);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            loss_sum+=float(loss.detach())*len(y);n+=len(y);correct+=int((out.argmax(1)==y).sum())
        scheduler.step();model.eval();v=metrics(labels[val],predict_images(model,images,val))
        history.append({'epoch':epoch+1,'train_loss':loss_sum/n,'augmented_train_accuracy':correct/n,
          'validation_macro_f1':v['macro_f1'],'validation_macro_auroc':v['macro_auroc'],
          'validation_accuracy':v['accuracy'],'epoch_seconds':time.perf_counter()-epstart})
        if v['macro_f1']>best+1e-5:
            best=v['macro_f1'];best_epoch=epoch+1;torch.save({k:t.detach().cpu() for k,t in model.state_dict().items()},path)
        pd.DataFrame(history).to_csv(R/'full_refinement_history.csv',index=False)
        log('Full-backbone refinement',history[-1],'best F1',best)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
    savejson({'best_epoch':best_epoch,'baseline_validation':baseline,'best_validation_macro_f1':best,
      'seconds':time.perf_counter()-started,'test_used_for_selection':False},meta)
    return model

def prepare_training(evaluate=True):
    m,images,masks,labels,roles=load_data()
    model=train_classifier(images,labels,roles)
    model=adjust_operating_point(model,images,labels,roles)
    model=refine_full_backbone(model,images,labels,roles)
    for p in model.parameters():p.requires_grad_(False)
    model.eval();probabilities=evaluate_classifier(model,images,labels,roles) if evaluate else None
    return {'manifest':m,'images':images,'masks':masks,'labels':labels,'roles':roles,'model':model,'probabilities':probabilities}

if __name__=='__main__':state=prepare_training()
