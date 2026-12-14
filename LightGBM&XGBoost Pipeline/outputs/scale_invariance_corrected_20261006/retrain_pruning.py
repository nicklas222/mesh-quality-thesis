"""Exploratory pruning with feature ranks learned only inside each training fold."""
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from normalize_dataset import ROOT,DATA,PARAMETERS,TARGETS
from retrain_learning_curves import PARAMS
warnings.filterwarnings('ignore',message='X does not have valid feature names')


def pipeline():
    return Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),('model',lgb.LGBMRegressor(**PARAMS))])


def main():
    d=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False)
    features=pd.read_csv(DATA/'used_model_features.csv').feature.tolist()
    geom=[f for f in features if f not in PARAMETERS]
    counts=sorted({len(geom),*[n for n in [80,60,40,24,12,6,0] if n < len(geom)]},reverse=True)
    out=ROOT/'analysis/derived';out.mkdir(parents=True,exist_ok=True)
    predictions=[];rankings=[]
    for fold,(tr,te) in enumerate(GroupKFold(5).split(d,groups=d.geometry_key),1):
        checkpoint=out/f'pruning_fold_{fold}.csv'
        if checkpoint.exists():
            predictions.append(pd.read_csv(checkpoint));continue
        train=d.iloc[tr];valid=d.iloc[te]
        order={}
        for target in TARGETS:
            model=pipeline().fit(train[features],train[target])
            gain=pd.Series(model.named_steps['model'].booster_.feature_importance('gain'),index=features)
            order[target]=gain[geom].sort_values(ascending=False,kind='stable').index.tolist()
            rankings.extend(dict(fold=fold,target=target,rank=i+1,feature=f) for i,f in enumerate(order[target]))
        frames=[]
        for direction in ['least-important-first','most-important-first']:
            for count in counts:
                part=valid[['geometry_key',*PARAMETERS,*TARGETS]].copy()
                part['fold']=fold;part['direction']=direction;part['remaining_geometry_features']=count
                for target in TARGETS:
                    selected=order[target][:count] if direction=='least-important-first' else order[target][-count:] if count else []
                    selected=PARAMETERS+selected
                    model=pipeline().fit(train[selected],train[target])
                    part[f'pred_{target}']=model.predict(valid[selected])
                frames.append(part)
        frame=pd.concat(frames,ignore_index=True);frame.to_csv(checkpoint,index=False);predictions.append(frame)
        print(f'Pruning fold {fold}/5 completed',flush=True)
    pred=pd.concat(predictions,ignore_index=True);pred.to_csv(out/'bidirectional_pruning_predictions.csv',index=False)
    pd.DataFrame(rankings).to_csv(out/'pruning_training_only_feature_ranks.csv',index=False)
    rows=[]
    for (direction,count),part in pred.groupby(['direction','remaining_geometry_features']):
        row=dict(direction=direction,remaining_geometry_features=count)
        for target in TARGETS:row[f'r2_{target}']=r2_score(part[target],part[f'pred_{target}'])
        # Original recommendation rule: minimum quality, then average as tiebreak.
        choice=part.sort_values(['pred_min_quality','pred_avg_quality'],ascending=False,kind='stable').groupby('geometry_key').head(1).set_index('geometry_key')
        best=part.sort_values(TARGETS,ascending=False,kind='stable').groupby('geometry_key').head(1).set_index('geometry_key')
        row['top1_hit']=(choice[PARAMETERS]==best.loc[choice.index,PARAMETERS]).all(axis=1).mean()
        rows.append(row)
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'bidirectional_pruning_metrics.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for direction,col in [('least-important-first','#2878A5'),('most-important-first','#C56A2D')]:
        p=metrics[metrics.direction==direction].sort_values('remaining_geometry_features')
        for ax,metric in zip(axes,['r2_min_quality','r2_avg_quality','top1_hit']):
            ax.plot(p.remaining_geometry_features,p[metric],marker='o',color=col,label=direction.replace('-',' '))
    for ax,title in zip(axes,['Minimum quality','Average quality','Minimum-quality Top-1 hit']):
        ax.set(xlabel='Remaining geometric descriptors',title=title);ax.invert_xaxis();ax.grid(alpha=.2)
    axes[0].set_ylabel('Grouped out-of-fold R²');axes[1].set_ylabel('Grouped out-of-fold R²');axes[2].set_ylabel('Hit rate')
    axes[0].legend(fontsize=7)
    fig.suptitle('Dimensionless feature pruning: training-fold ranks, fixed 600-tree reference')
    fig.tight_layout();figdir=ROOT/'figures/results';figdir.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(figdir/f'round_based_pruning.{ext}',bbox_inches='tight',dpi=260)
    print('Pruning finished',flush=True)


if __name__=='__main__':main()
