"""Repeat the existing 500-geometry fixed-600 learning-curve experiment."""
from pathlib import Path
import json
import io
import shutil
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from normalize_dataset import ROOT, DATA, PARAMETERS, TARGETS
from runtime_paths import LEARNING_CODE

warnings.filterwarnings('ignore', message='X does not have valid feature names')
OUT = ROOT/'learning_curves'
SIZES = [50,75,100,150,200,300,400,450]
SEEDS = [42,137,2026]
PARAMS = dict(objective='regression',learning_rate=.03,n_estimators=600,num_leaves=31,max_depth=-1,
              min_child_samples=20,min_split_gain=0.,reg_alpha=0.,reg_lambda=0.,colsample_bytree=.9,
              subsample=.9,subsample_freq=0,max_bin=255,random_state=42,n_jobs=1,verbosity=-1,
              deterministic=True,force_col_wise=True)


def main():
    for name in ['code','data','results','models','plots','protocol']: (OUT/name).mkdir(parents=True,exist_ok=True)
    for name in ['analyse_learning_curves.py','curve_models.py','export_models.py','predict_curve.py','refit_learning_curves.py']:
        source, destination = LEARNING_CODE/name, OUT/'code'/name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    d = pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False).sort_values(['geometry_key']+PARAMETERS).reset_index(drop=True)
    features = pd.read_csv(DATA/'used_model_features.csv').feature.tolist()
    d.to_csv(OUT/'data/cohort_500.csv',index=False)
    pd.DataFrame({'feature':features}).to_csv(OUT/'data/used_model_features.csv',index=False)
    assert d.groupby('geometry_key').size().eq(9).all()
    X=d[features].to_numpy(float).reshape(500,9,-1);Y=d[TARGETS].to_numpy(float).reshape(500,9,2)
    ids=d.geometry_key.drop_duplicates().to_numpy()
    subsets=[]
    if (OUT/'data/training_subsets.csv').exists():
        subsets=pd.read_csv(OUT/'data/training_subsets.csv').to_dict(orient='records')
    for fold,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=42).split(ids),1):
        path=OUT/'data'/f'fold_{fold:02}.npz'
        if path.exists():
            try:
                with np.load(io.BytesIO(path.read_bytes())) as saved:
                    if saved['predictions'].shape==(3,8,2,len(te),9) and np.isfinite(saved['predictions']).all() and np.isfinite(saved['train_metrics']).all():continue
            except Exception:
                path.replace(path.with_suffix('.interrupted'))
        subsets=[r for r in subsets if r['fold'] != fold]
        predictions=np.empty((3,8,2,len(te),9));tm=np.empty((3,8,2,3))
        endpoint={}
        for rep,seed in enumerate(SEEDS):
            order=np.random.default_rng(seed+1000*fold).permutation(len(tr))
            for j,n in enumerate(SIZES):
                selected=np.sort(tr[order[:n]])
                assert not set(selected)&set(te)
                subsets.extend(dict(fold=fold,repeat=rep,n=n,geometry_key=ids[i]) for i in selected)
                for t in range(2):
                    if n==450 and t in endpoint:
                        predictions[rep,j,t],tm[rep,j,t]=endpoint[t]
                        continue
                    x=X[selected].reshape(-1,len(features))
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning)
                        median=np.nan_to_num(np.nanmedian(x,axis=0),nan=0.)
                    x=np.where(np.isnan(x),median,x)
                    model=lgb.LGBMRegressor(**PARAMS).fit(x,Y[selected,:,t].ravel())
                    test=X[te].reshape(-1,len(features));test=np.where(np.isnan(test),median,test)
                    predictions[rep,j,t]=model.booster_.predict(test,num_threads=1).reshape(len(te),9)
                    y=Y[selected,:,t].ravel();p=model.booster_.predict(x,num_threads=1)
                    tm[rep,j,t]=[np.mean((y-p)**2),np.mean(abs(y-p)),1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)]
                    if n==450: endpoint[t]=(predictions[rep,j,t].copy(),tm[rep,j,t].copy())
            print(f'Learning fold {fold}/10 repeat {rep+1}/3',flush=True)
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,predictions=predictions,train_metrics=tm,test_ids=te)
        temporary.replace(path)
        pd.DataFrame(subsets).to_csv(OUT/'data/training_subsets.csv',index=False)
    (OUT/'protocol/experiment.json').write_text(json.dumps(dict(geometries=500,rows=4500,features=features,params=PARAMS,sizes=SIZES,seeds=SEEDS,
        scope='New dimensionless data. Same fixed-600, ten-fold, repeated uniform sampling as original thesis learning curves.'),indent=2))
    print('Learning-curve predictions ready.',flush=True)


if __name__=='__main__':main()
