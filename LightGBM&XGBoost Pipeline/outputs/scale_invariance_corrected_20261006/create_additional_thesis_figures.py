"""Additional diagnostics of the current raw model; no setup comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from regenerate_figures import label
from normalize_dataset import ROOT, DATA, THESIS

OUT=ROOT/'figures/results'
OUT.mkdir(parents=True,exist_ok=True)
DETAIL=ROOT/'analysis/derived/additional_diagnostics'
DETAIL.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.titlesize':12,
                    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
COLORS=['#2878A5','#B06F42']

def save(fig,stem):
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{stem}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    pred=pd.read_csv(ROOT/'analysis/derived/optuna_nested_oof_predictions.csv')
    assert pred.geometry_key.nunique()==500 and len(pred)==4500
    assert pred.groupby('geometry_key').size().eq(9).all()
    assert not pred.duplicated(['geometry_key','size_factor','maximum_refinement']).any()
    records=[]
    for name,part in pred.groupby('geometry_key',sort=True):
        ranked=part.sort_values(['pred_min_quality','pred_avg_quality'],ascending=False,kind='stable')
        best=float(part.min_quality.max())
        losses=best-np.maximum.accumulate(ranked.min_quality.to_numpy())
        assert np.all(losses>=-1e-14) and np.all(np.diff(losses)<=1e-14) and abs(losses[-1])<1e-14
        for k,loss in enumerate(losses,1):records.append(dict(geometry_key=name,k=k,regret=float(loss)))
    regret=pd.DataFrame(records)
    regret.to_csv(DETAIL/'recommendation_budget_by_geometry.csv',index=False)
    budget=regret.groupby('k').regret.agg(mean='mean',median='median',p90=lambda x:x.quantile(.9),within_002=lambda x:x.le(.02).mean())
    budget.to_csv(DETAIL/'recommendation_budget_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained')
    for col,style,color,title in [('mean','o-',COLORS[0],'Mean'),('median','s--','#358779','Median'),('p90','^:',COLORS[1],'90th percentile')]:
        axes[0].plot(budget.index,budget[col],style,color=color,label=title,ms=4)
    axes[0].set(xlabel='Number of top-ranked settings actually evaluated (k)',ylabel='Loss relative to the best of all nine settings',xticks=range(1,10),title='Quality loss versus evaluation budget',ylim=(0,None))
    axes[0].legend(frameon=False)
    loss=np.sort(regret.loc[regret.k.eq(1),'regret'].to_numpy())
    axes[1].step(loss,np.arange(1,len(loss)+1)/len(loss)*100,where='post',color=COLORS[0],lw=1.8)
    axes[1].axvline(.02,color=COLORS[1],ls='--',lw=1)
    axes[1].text(.97,.08,f'{budget.loc[1,"within_002"]:.1%} within a quality loss of 0.02',transform=axes[1].transAxes,ha='right',fontsize=9)
    axes[1].set(xlabel='Quality loss of the Top-1 recommendation',ylabel='Cumulative share of STEP files (%)',title='Risk when only one setting is evaluated',ylim=(0,101),xlim=(0,None))
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Recommendation quality on 500 held-out STEP files\nRanking: predicted minimum quality, predicted average quality breaks ties',fontsize=12)
    save(fig,'zusatz_01_empfehlungsbudget_qualitaetsverlust')

    errors=pred[['geometry_key','outer_fold']].copy()
    for target in ['min_quality','avg_quality']:
        errors[target]=(pred[target]-pred[f'pred_{target}']).abs()
    geom=errors.groupby('geometry_key')[['min_quality','avg_quality']].mean()
    geom.to_csv(DETAIL/'mae_per_geometry.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained')
    quantiles={}
    for ax,target,title,color in zip(axes,geom.columns,['Minimum quality','Average quality'],COLORS):
        values=np.sort(geom[target].to_numpy());q=np.quantile(values,[.5,.9,.95])
        quantiles[target]=dict(zip(['median','p90','p95'],map(float,q)))
        ax.step(values,np.arange(1,len(values)+1)/len(values)*100,where='post',color=color,lw=1.8)
        for value,percent in zip(q[:2],[50,90]):
            ax.plot([0,value,value],[percent,percent,0],ls='--',lw=.8,color='#76818A')
        ax.text(.97,.1,f'Median: {q[0]:.4f}\n90th percentile: {q[1]:.4f}',transform=ax.transAxes,ha='right',bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
        ax.set(title=title,xlabel='MAE per STEP file, averaged over its nine settings',ylabel='Cumulative share of STEP files (%)',xlim=(0,None),ylim=(0,101));ax.grid(alpha=.2)
    fig.suptitle('How prediction errors are distributed across held-out STEP files',fontsize=13)
    save(fig,'zusatz_02_fehlerverteilung_je_koerper')

    train=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False).drop_duplicates('geometry_key')
    features=[f for f in pd.read_csv(DATA/'used_model_features.csv').feature if f.startswith('feature_')]
    assert len(features)==78 and len(train)==500
    availability=train[features].notna()
    missing=(1-availability.mean()).sort_values(ascending=False)
    missing.rename('missing_fraction').to_csv(DETAIL/'feature_missingness.csv')
    count=availability.sum(axis=1)
    pd.DataFrame({'geometry_key':train.geometry_key,'available_features':count}).to_csv(DETAIL/'feature_coverage_per_geometry.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.5]})
    freq=count.value_counts().sort_index()
    axes[0].bar(freq.index,freq.values,color=COLORS[0],width=.8)
    axes[0].set(xlabel='Available geometric inputs out of 78',ylabel='Number of STEP files',title='Availability before imputation')
    axes[0].grid(axis='y',alpha=.2)
    top=missing[missing.gt(0)].head(12).sort_values()
    axes[1].barh([label(f) for f in top.index],top.to_numpy()*100,color=COLORS[1])
    for i,value in enumerate(top):axes[1].text(value*100+1,i,f'{value:.0%}',va='center',fontsize=8)
    axes[1].set(xlabel='STEP files with missing values (%)',xlim=(0,108),title=f'12 inputs with most missing values\n{int(missing.gt(0).sum())} of 78 inputs have missing values')
    axes[1].tick_params(axis='y',labelsize=8)
    fig.suptitle('Raw feature availability in the 500-file cohort',fontsize=13)
    save(fig,'zusatz_03_verfuegbarkeit_rohmerkmale')
    summary={'regret':budget.reset_index().to_dict(orient='records'),'geometry_mae_quantiles':quantiles,'incomplete_features':int(missing.gt(0).sum()),'complete_files':int(count.eq(78).sum()),'available_feature_range':[int(count.min()),int(count.max())]}
    (DETAIL/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
