"""Aggregate PH2 results only; no source images or masks are redistributed."""
from study_core import *
from plots_steps_2_4 import plt,save,MAIN,COLORS
from sklearn.metrics import roc_curve,confusion_matrix
import ranking

def make_ph2_figures():
    selected=pd.read_csv(R/'ph2_selected.csv')
    summary=pd.read_csv(R/'ph2_ranking_summary.csv')
    assert selected.groupby(['seed','policy']).size().eq(200).all()
    records=[]
    for (seed,policy),d in selected.groupby(['seed','policy']):
        coverage,risk=ranking.risk_curve(d)
        records.extend({'seed':seed,'policy':policy,'coverage':float(c),'risk':float(v)} for c,v in zip(coverage,risk))
    curves=pd.DataFrame(records);curves.to_csv(R/'ph2_risk_coverage_curves.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,color in zip(MAIN,COLORS):
        z=curves[curves.policy==name].groupby('coverage').risk
        mean=z.mean();sd=z.std();ax.plot(mean.index,mean,color=color,label=name)
        ax.fill_between(mean.index,mean-sd,mean+sd,color=color,alpha=.1)
    ax.set(xlabel='Coverage',ylabel='Joint failure risk',xlim=(0,1),ylim=(0,1),
           title='PH2: frozen ISIC selectors, no target-domain fitting')
    ax.legend(fontsize=8);ax.grid(alpha=.15);fig.tight_layout();save(fig,'10_ph2_risk_coverage')

    old=pd.read_csv(R/'ranking_summary.csv');fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    labels=['Adaptive','Fixed + gate','Gaussian','Grad-CAM','Retention'];x=np.arange(5)
    for ax,column,title in zip(axes,['aurc','mean_iou','joint_failure'],['AURC ↓','Mean IoU ↑','Joint failure ↓']):
        source=[old.loc[old.policy==n,column] for n in MAIN]
        target=[summary.loc[summary.policy==n,column] for n in MAIN]
        ax.bar(x-.18,[s.mean() for s in source],width=.36,yerr=[s.std() for s in source],capsize=2,color='#007c91',label='ISIC (593)')
        ax.bar(x+.18,[s.mean() for s in target],width=.36,yerr=[s.std() for s in target],capsize=2,color='#e18727',label='PH2 (200)')
        ax.set(xticks=x,xticklabels=labels,ylim=(0,1),title=title);ax.tick_params(axis='x',rotation=35)
    axes[0].legend(fontsize=8);fig.suptitle('Same classifier and five selector bundles: mean ± SD across source-trained selectors')
    fig.tight_layout();save(fig,'11_isic_ph2_comparison')

    p=pd.read_csv(R/'ph2_classifier_probabilities.csv');truth=p.label.to_numpy();scores=p[['p_0','p_1','p_2']].to_numpy()
    metrics=json.loads((R/'ph2_classification.json').read_text())
    auc=float(roc_auc_score(truth==1,scores[:,1]))
    assert abs(auc-metrics['melanoma_auroc'])<1e-12
    assert abs((scores.argmax(1)==2).mean()-metrics['predicted_sk_fraction'])<1e-12
    fig,axes=plt.subplots(1,2,figsize=(11,4.6));fpr,tpr,_=roc_curve(truth==1,scores[:,1])
    axes[0].plot(fpr,tpr,color='#007c91',label=f'Melanoma AUROC={auc:.3f}')
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='PH2: original three-class MEL probability')
    axes[0].legend();cm=confusion_matrix(truth,scores.argmax(1),labels=[0,1,2])[:2]
    axes[1].imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(3):axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    axes[1].set(xticks=range(3),yticks=range(2),xticklabels=['NV','MEL','SK'],yticklabels=['NV (160)','MEL (40)'],
                xlabel='Predicted',ylabel='Reference',title=f"No SK in PH2; predicted SK={100*metrics['predicted_sk_fraction']:.1f}%")
    fig.tight_layout();save(fig,'12_ph2_classifier')

    comp=pd.read_csv(R/'ph2_components.csv').set_index('policy').loc[MAIN]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].bar(x-.18,comp.localization_failure,width=.36,color='#e18727',label='IoU < 0.30')
    axes[0].bar(x+.18,comp.faithfulness_failure,width=.36,color='#007c91',label='Advantage ≤ 0')
    axes[0].set(xticks=x,xticklabels=labels,ylim=(0,1),title='PH2 failure components');axes[0].legend(fontsize=8)
    axes[1].bar(x,comp.mean_faithfulness_advantage,color=COLORS);axes[1].axhline(0,color='gray',linewidth=1)
    axes[1].set(xticks=x,xticklabels=labels,title='PH2: mean faithfulness advantage',ylabel='Probability difference')
    for ax in axes:ax.tick_params(axis='x',rotation=25)
    fig.tight_layout();save(fig,'13_ph2_components')
    print('Saved four aggregate PH2 figures; no original PH2 images distributed.',flush=True)

if __name__=='__main__':
    make_ph2_figures()
