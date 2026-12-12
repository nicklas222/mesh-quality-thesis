"""Check corrected inputs, executable dependencies, and actual grouped fits."""
from pathlib import Path
import hashlib,json,time,sys,shutil
import numpy as np,pandas as pd
import lightgbm,optuna,shap,sklearn,scipy,matplotlib,joblib,psutil
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from retrain_learning_curves import PARAMS

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/source_results/model_metrics'
protocol=json.loads((ROOT/'training_protocol.json').read_text())
data=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False)
features=pd.read_csv(DATA/'used_model_features.csv').feature.tolist()
assert hashlib.sha256((DATA/'quality_training_dataset_used.csv').read_bytes()).hexdigest()==protocol['dataset_sha256']
assert data.shape==(4500,130) and len(features)==80 and data.geometry_key.nunique()==500
assert data.groupby('geometry_key').size().eq(9).all()
assert not data.duplicated(['geometry_key','size_factor','maximum_refinement']).any()
assert set(data.size_factor)=={.5,1.,2.} and set(data.maximum_refinement)=={5.,10.,20.}
assert data[['min_quality','avg_quality']].notna().all().all()
assert 'feature_surface_area_to_bbox_surface_area' in features
assert 'feature_freecad_surface_offsetsurface_count' not in features
assert all(data.groupby('geometry_key')[f].nunique(dropna=False).eq(1).all() for f in features if f.startswith('feature_'))
assert not np.isinf(data[features].to_numpy(float)).any()
splits=list(GroupKFold(10,shuffle=True,random_state=42).split(data,groups=data.geometry_key))
assert all(not set(data.iloc[a].geometry_key)&set(data.iloc[b].geometry_key) for a,b in splits)
assert all(data.iloc[b].geometry_key.nunique()==50 for a,b in splits)
train,test=splits[0]
imputer=SimpleImputer(strategy='median',keep_empty_features=True)
x=imputer.fit_transform(data.iloc[train][features]);xt=imputer.transform(data.iloc[test][features])
times={}
for target in ['min_quality','avg_quality']:
    started=time.monotonic()
    model=lightgbm.LGBMRegressor(**PARAMS).fit(x,data.iloc[train][target])
    predictions=model.booster_.predict(xt,num_threads=1)
    assert predictions.shape==(450,) and np.isfinite(predictions).all()
    times[target]=time.monotonic()-started
report={'ready':True,'rows':4500,'files':500,'inputs':features,'folds_verified':10,
        'fit_smoke_test_seconds':times,'free_disk_gb':shutil.disk_usage(ROOT).free/1e9,
        'available_ram_gb':psutil.virtual_memory().available/1e9,'python':sys.version,
        'versions':{m.__name__:m.__version__ for m in [lightgbm,optuna,shap,sklearn,np,pd,scipy,matplotlib,joblib]},
        'fold_grouping':'STEP filename, not proven shape identity',
        'raw_cad_needed_for_this_training':False,'historical_artifacts_loaded':False}
(ROOT/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['ready','rows','files','fit_smoke_test_seconds','free_disk_gb','available_ram_gb']}))
