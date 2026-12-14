"""Reproduce the stored fixed-reference LightGBM fits in a new directory."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT=Path(__file__).resolve().parents[1]
TARGETS=['min_quality','avg_quality']; SIZES=[50,75,100,150,200,300,400,450]

def fit_predict(X,Y,ids,test,target,params):
    x=X[ids].reshape(-1,X.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); median=np.nanmedian(x,axis=0)
    median=np.nan_to_num(median,nan=0)
    xx=np.where(np.isnan(x),median,x)
    model=lgb.LGBMRegressor(**params).fit(xx,Y[ids,:,target].ravel())
    xt=X[test].reshape(-1,X.shape[-1]);xt=np.where(np.isnan(xt),median,xt)
    pred=model.booster_.predict(xt,num_threads=1).reshape(len(test),9)
    yy=Y[ids,:,target].ravel(); pt=model.booster_.predict(xx,num_threads=1)
    metrics=[np.mean((yy-pt)**2),np.mean(abs(yy-pt)),1-np.sum((yy-pt)**2)/np.sum((yy-yy.mean())**2)]
    return pred,metrics,model,median

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-directory',type=Path);ap.add_argument('--verify-one',action='store_true')
    args=ap.parse_args()
    if not args.verify_one and args.output_directory is None:ap.error('Provide a new --output-directory, or use --verify-one.')
    d=pd.read_csv(ROOT/'data/cohort_500.csv',low_memory=False).sort_values(['geometry_key','size_factor','maximum_refinement'])
    features=pd.read_csv(ROOT/'data/used_model_features.csv').feature.tolist(); gids=d.geometry_key.drop_duplicates().to_numpy()
    X=d[features].replace([np.inf,-np.inf],np.nan).to_numpy(float).reshape(500,9,-1)
    Y=d[TARGETS].to_numpy().reshape(500,9,2); lookup={g:i for i,g in enumerate(gids)}
    params=json.loads((ROOT/'protocol/experiment.json').read_text())['params']
    if args.output_directory is not None:args.output_directory.mkdir(parents=True,exist_ok=False)
    for fold in range(1,11):
        saved=np.load(ROOT/'data'/f'fold_{fold:02}.npz');test=saved['test_ids']
        sets=pd.read_csv(ROOT/'data'/f'training_subsets_{fold:02}.csv')
        predictions=np.empty((3,8,2,50,9));training=np.empty((3,8,2,3));endpoint={}
        for rep in range(3):
            for j,n in enumerate(SIZES):
                selected=sets[(sets['repeat']==rep)&(sets.n==n)]
                ids=np.array(sorted(lookup[g] for g in selected.geometry_key))
                assert len(ids)==n and not set(ids)&set(test)
                for t in range(2):
                    if n==450 and t in endpoint: p,metrics=endpoint[t]
                    else:
                        p,metrics,model,median=fit_predict(X,Y,ids,test,t,params)
                        if args.verify_one:
                            difference=float(np.max(abs(p-saved['predictions'][rep,j,t])))
                            assert difference<1e-12,difference
                            (ROOT/'protocol/refit_check.json').write_text(json.dumps({'fold':fold,'repeat':rep,
                             'training_geometries':n,'target':TARGETS[t],'max_prediction_difference':difference,
                             'standalone_refit_matches_stored_predictions':True},indent=2),encoding='utf-8')
                            print('Independent first-model refit matches the stored predictions exactly.');return
                        if n==450:
                            endpoint[t]=(p,metrics)
                            model.booster_.save_model(str(args.output_directory/f'fold_{fold:02}_{TARGETS[t]}_450.txt'))
                            np.save(args.output_directory/f'fold_{fold:02}_{TARGETS[t]}_450_imputation.npy',median)
                    predictions[rep,j,t]=p;training[rep,j,t]=metrics
        np.savez_compressed(args.output_directory/f'fold_{fold:02}.npz',predictions=predictions,train_metrics=training,test_ids=test)
        print(f'Completed fold {fold}/10',flush=True)

if __name__=='__main__':main()
