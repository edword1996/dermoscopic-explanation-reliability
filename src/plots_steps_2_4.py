"""Figures from frozen, measured outputs only; no placeholder research results."""
from study_core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
from explain import map_paths, gaussian_prior, top_masks

MAIN=['Adaptive audited','Fixed + learned gate','Gaussian adaptive control',
      'Grad-CAM confidence','Probability-retention heuristic']
POLICY_LABELS={'Adaptive audited': 'Adaptive',
 'Fixed + learned gate': 'Fixed candidate + learned threshold',
 'Gaussian adaptive control': 'Gaussian adaptive control',
 'Grad-CAM confidence': 'Grad-CAM confidence',
 'Probability-retention heuristic': 'Probability-preserving heuristic'}
FEATURE_LABELS={'prior_overlap': 'Gaussian prior agreement (9)',
 'saliency_mass': 'Map mass in mask',
 'border_fraction': 'Border fraction',
 'compactness': 'Compactness',
 'map_entropy': 'Map entropy',
 'mean_delete_drop': 'Δp (delete)',
 'mean_keep_drop': 'Δp (keep)',
 'centroid_distance': 'Centroid distance',
 'margin': 'Probability margin',
 'confidence': 'Confidence',
 'entropy': 'Prediction entropy',
 'fraction': 'Area fraction q',
 'ig_residual_scaled': 'IG completeness error',
 'numerical_pass': 'IG numerically valid',
 'valid_map': 'Non-degenerate map',
 'method_0': 'Method: Grad-CAM',
 'method_1': 'Method: Grad-CAM++',
 'method_2': 'Method: IG',
 'method_3': 'Method: Gaussian'}
COLORS=['#007c91','#e18727','#7e57a3','#349447','#b94661']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':110})
FIG=R/'figures';PRE=FIG/'preview'

def save(fig,name):
    FIG.mkdir(exist_ok=True);PRE.mkdir(exist_ok=True)
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(PRE/(name+'.png'),dpi=110,bbox_inches='tight');plt.close(fig)

def make_figures(state):
    t=pd.read_csv(R/'step2_rf_tuning.csv')
    t['depth']=t.max_depth.map(lambda x:'None' if x==-1 else str(int(x)))
    a=t.pivot(index='depth',columns='min_samples_leaf',values='cv_aurc').reindex(['3','5','7','None'])
    fig,ax=plt.subplots(figsize=(6.5,4));im=ax.imshow(a,cmap='viridis_r')
    for i in range(4):
        for j in range(3):ax.text(j,i,f'{a.iloc[i,j]:.4f}',ha='center',va='center',color='white' if a.iloc[i,j]>np.median(a.to_numpy()) else 'black')
    ax.set(xticks=range(3),xticklabels=a.columns,yticks=range(4),yticklabels=a.index,
           xlabel='min_samples_leaf',ylabel='max_depth',title='RF tuning: pooled OOF AURC (313 selector-fit images)')
    fig.colorbar(im,ax=ax,label='Lower is better');fig.tight_layout();save(fig,'01_rf_tuning')

    curves=pd.read_csv(R/'risk_coverage_curves.csv')
    fig,ax=plt.subplots(figsize=(8,5))
    for name,color in zip(MAIN,COLORS):
        z=curves[curves.policy==name];g=z.groupby('coverage').risk
        mean=g.mean();sd=g.std();ax.plot(mean.index,mean,color=color,label=POLICY_LABELS.get(name,name))
        ax.fill_between(mean.index,mean-sd,mean+sd,color=color,alpha=.1)
    ax.set(xlabel='Coverage',ylabel='Joint failure risk',ylim=(0,1),xlim=(0,1))
    ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.15);fig.tight_layout();save(fig,'02_risk_coverage')

    summary=pd.read_csv(R/'ranking_summary.csv');fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    labels=['Adaptive','Fixed + gate','Gaussian','Grad-CAM','Retention']
    for ax,col,title in zip(axes,['aurc','mean_iou','joint_failure'],['AURC ↓','Mean IoU ↑','Joint failure ↓']):
        values=[summary.loc[summary.policy==n,col] for n in MAIN]
        ax.bar(range(5),[v.mean() for v in values],yerr=[v.std(ddof=1) for v in values],color=COLORS,capsize=3)
        ax.set(xticks=range(5),xticklabels=labels,title=title,ylim=(0,1));ax.tick_params(axis='x',rotation=35)
    fig.suptitle('ISIC: measured outcomes, mean ± SD across correlated selector splits');fig.tight_layout();save(fig,'03_policy_summary')

    boot=pd.read_csv(R/'paired_bootstrap.csv');fig,ax=plt.subplots(figsize=(8,4))
    for i,z in boot.iterrows():
        ax.plot([z.ci_low,z.ci_high],[i,i],color='#007c91',linewidth=3)
        ax.scatter(z.delta_aurc,i,color='#163c49',zorder=3)
    ax.axvline(0,color='#a94343',linestyle='--');ax.set(yticks=range(len(boot)),yticklabels=boot.comparator,
        xlabel='ΔAURC: Adaptive − comparator (negative favors Adaptive)',title='ISIC: paired image bootstrap, 95% percentile interval')
    fig.tight_layout();save(fig,'04_paired_bootstrap')

    comp=pd.read_csv(R/'isic_test_components.csv').set_index('policy').loc[MAIN]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(5)
    axes[0].bar(x-.18,comp.localization_failure,width=.36,label='IoU < 0.30',color='#e18727')
    axes[0].bar(x+.18,comp.faithfulness_failure,width=.36,label='Advantage ≤ 0',color='#007c91')
    axes[0].set(xticks=x,xticklabels=labels,ylim=(0,1),title='Failure components');axes[0].legend(fontsize=9)
    axes[1].bar(x,comp.mean_faithfulness_advantage,color=COLORS)
    axes[1].axhline(0,color='gray',linewidth=1);axes[1].set(xticks=x,xticklabels=labels,title='Mean faithfulness advantage',ylabel='Probability difference')
    for ax in axes:ax.tick_params(axis='x',rotation=25)
    fig.tight_layout();save(fig,'05_components')

    ig=pd.read_csv(R/'ig_completeness.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(ig.ig64_absolute_error+1e-9,ig.ig_absolute_error+1e-9,s=9,alpha=.35,color='#007c91')
    lo=min(ig.ig64_absolute_error.min(),ig.ig_absolute_error.min())+1e-9
    hi=max(ig.ig64_absolute_error.max(),ig.ig_absolute_error.max())+1e-9
    axes[0].plot([lo,hi],[lo,hi],'--',color='gray');axes[0].set(xscale='log',yscale='log',xlabel='Initial 64-node absolute error',ylabel='Final absolute error',title='Signed IG completeness: 1377 images')
    axes[1].bar(['128-node fallback','Final numerical pass'],[(ig.ig_nodes_used==128).mean(),ig.ig_numerical_pass.mean()],color=['#e18727','#007c91'])
    axes[1].set(ylim=(0,1),ylabel='Fraction of images',title='Numerical audit before ranking')
    fig.tight_layout();save(fig,'06_ig_completeness')

    imp=pd.read_csv(R/'selector_feature_importance.csv').sort_values('importance')
    fig,axes=plt.subplots(1,2,figsize=(12,5.5));axes[0].barh(imp.feature.map(lambda x:FEATURE_LABELS.get(x,x)),imp.importance,color=['#e18727' if x=='prior_overlap' else '#007c91' for x in imp.feature])
    axes[0].set(xlabel='Impurity importance')
    ablations=['Adaptive audited','Adaptive no prior_overlap','Adaptive no spatial','Adaptive no interventions','Adaptive includes Grad-CAM++']
    vals=[summary.loc[summary.policy==n,'aurc'] for n in ablations]
    axes[1].barh(range(5),[v.mean() for v in vals],xerr=[v.std() for v in vals],color=['#007c91','#349447','#e18727','#7e57a3','#b94661'])
    axes[1].set(yticks=range(5),yticklabels=['Main','Without feature (9)','Without spatial features','Without intervention features','With Grad-CAM++'],xlabel='AURC ↓');axes[1].set_xlim(0,1)
    fig.tight_layout();save(fig,'07_features_ablations')

    selected=pd.read_csv(R/'selected_test_predictions.csv')
    d=selected[(selected.policy=='Adaptive audited') & (selected.seed==17)].sort_values('row')
    # Deterministic outcome-stratified examples, never used for selection/tuning.
    rr=list(d[d.failure==False].row.head(2))+list(d[d.failure==True].row.head(2))
    if len(rr)<4:rr=list(d.row.head(4))
    fig,axes=plt.subplots(len(rr),6,figsize=(16,2.8*len(rr)),squeeze=False)
    paths=map_paths(state);prior=gaussian_prior(224)
    for i,row in enumerate(rr):
        row=int(row);id=state['manifest'].image_id.iloc[row];maps=np.load(paths/f'{id}.npz')['maps'];chosen=d[d.row==row].iloc[0]
        allmaps=np.concatenate([maps,prior[None]]);mask=top_masks(allmaps)[int(chosen.candidate)//5,int(chosen.candidate)%5]
        for j in range(6):
            ax=axes[i,j];ax.imshow(state['images'][row]);ax.set_xticks([]);ax.set_yticks([])
            if j==0:ax.contour(state['masks'][row],levels=[.5],colors=['#00f5d4'],linewidths=.9)
            elif j<5:ax.imshow(allmaps[j-1],cmap='magma',alpha=.55,vmin=0,vmax=max(float(allmaps[j-1].max()),1e-12))
            else:
                ax.contour(mask,levels=[.5],colors=['#ffbe0b'],linewidths=1.2)
                ax.contour(state['masks'][row],levels=[.5],colors=['#00f5d4'],linewidths=.8)
            if i==0:ax.set_title(['RGB + reference','Grad-CAM','Grad-CAM++','IG','Gaussian','Adaptive mask'][j],fontsize=11)
        axes[i,0].set_ylabel(f'{id}\nTrue: {CLASS_NAMES[int(state["labels"][row])]}\nPred: {CLASS_NAMES[int(chosen.predicted)]}',fontsize=8)
        axes[i,5].set_xlabel(f'{chosen.method}, {100*chosen.fraction:.0f}%\nIoU={chosen.iou:.3f}; adv={chosen.faithfulness_advantage:.3f}',fontsize=8)
    fig.suptitle('First two joint successes and failures, primary seed; teal reference / yellow selected mask',fontsize=12)
    fig.tight_layout();save(fig,'08_measured_examples')

    rows=state['roles']['locked_test'];y=state['labels'][rows];p=state['probabilities'][rows]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for k,color in [(1,'#007c91'),(2,'#e18727')]:
        fpr,tpr,_=roc_curve(y==k,p[:,k]);auc=roc_auc_score(y==k,p[:,k]);axes[0].plot(fpr,tpr,color=color,label=f'{CLASS_NAMES[k]} AUC={auc:.3f}')
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].legend();axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Fixed classifier: ISIC test (593)')
    cm=confusion_matrix(y,p.argmax(1),labels=[0,1,2]);axes[1].imshow(cm,cmap='Blues')
    for i in range(3):
        for j in range(3):axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    axes[1].set(xticks=range(3),yticks=range(3),xticklabels=['NV','MEL','SK'],yticklabels=['NV','MEL','SK'],xlabel='Predicted',ylabel='Reference',title='Classification remains a study limitation')
    fig.tight_layout();save(fig,'09_classifier_diagnostics')
    log('Saved nine measured figures, PNG/PDF plus previews')

if __name__=='__main__':
    from current_state import load_state
    make_figures(load_state())
