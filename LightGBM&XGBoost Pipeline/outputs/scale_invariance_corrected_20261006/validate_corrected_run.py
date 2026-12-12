"""Independently reconcile every requested experiment and its evidence scope."""
from pathlib import Path
import hashlib,json,sqlite3,sys
import numpy as np,pandas as pd,joblib
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupKFold,KFold
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
WORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())
DATA=ROOT/'data/source_results/model_metrics'
D=ROOT/'analysis/derived'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    protocol=json.loads((ROOT/'training_protocol.json').read_text())
    assert sha(DATA/'quality_training_dataset_used.csv')==protocol['dataset_sha256']
    assert sha(DATA/'used_model_features.csv')==protocol['feature_sha256']
    for name,expected in protocol['protected_historical_files'].items():assert sha(WORKSPACE/name)==expected,name
    data=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False)
    features=pd.read_csv(DATA/'used_model_features.csv').feature.tolist()
    pred=pd.read_csv(D/'optuna_nested_oof_predictions.csv')
    keys=['geometry_key','size_factor','maximum_refinement']
    assert len(pred)==4500 and pred.geometry_key.nunique()==500
    assert not pred.duplicated(keys).any()
    assert pred.groupby('geometry_key').outer_fold.nunique().eq(1).all()
    assert pred.groupby('outer_fold').geometry_key.nunique().eq(50).all() and pred.outer_fold.nunique()==10
    reconciled=data[keys+['min_quality','avg_quality']].merge(pred,on=keys,validate='one_to_one',suffixes=('_source',''))
    for target in ['min_quality','avg_quality']:np.testing.assert_array_equal(reconciled[target],reconciled[target+'_source'])
    for fold,(_,test) in enumerate(GroupKFold(10,shuffle=True,random_state=42).split(data,groups=data.geometry_key),1):
        assert set(data.iloc[test].geometry_key)==set(pred.loc[pred.outer_fold.eq(fold),'geometry_key'])
    metrics=pd.read_csv(D/'optuna_regression_metrics_pooled.csv')
    for row in metrics.itertuples():
        prefix={'fixed':'fixed_pred_','fixed_cv_rounds':'cv_fixed_pred_','optuna':'pred_'}[row.model]
        expected={'r2':r2_score(pred[row.target],pred[prefix+row.target]),
                  'rmse':mean_squared_error(pred[row.target],pred[prefix+row.target])**.5,
                  'mae':mean_absolute_error(pred[row.target],pred[prefix+row.target])}
        for metric,value in expected.items():np.testing.assert_allclose(getattr(row,metric),value,rtol=1e-12,atol=1e-14)
    recommendation_summary=json.loads((D/'optuna_recommendation_summary.json').read_text())['optuna_lightgbm']
    independent_rows=[]
    for name,part in pred.groupby('geometry_key',sort=True):
        minimum=part.min_quality.to_numpy();average=part.avg_quality.to_numpy()
        actual=np.lexsort((np.arange(9),-average,-minimum))
        ranked=np.lexsort((np.arange(9),-part.pred_avg_quality.to_numpy(),-part.pred_min_quality.to_numpy()))
        row={'geometry_key':name,'min_quality_regret':minimum[actual[0]]-minimum[ranked[0]],
             'reciprocal_rank':1/(int(np.flatnonzero(actual==ranked[0])[0])+1)}
        for k in [1,3,5]:
            row[f'top_{k}_hit']=float(actual[0] in ranked[:k])
            row[f'near_optimal_top_{k}_hit']=float(minimum[ranked[:k]].max()>=minimum[actual[0]]-.02-1e-12)
        independent_rows.append(row)
    independent=pd.DataFrame(independent_rows).set_index('geometry_key').sort_index()
    saved=pd.read_csv(D/'optuna_oof_recommendations.csv').set_index('geometry_key').sort_index()
    assert len(saved)==500 and saved.index.equals(independent.index)
    np.testing.assert_allclose(saved[independent.columns],independent,rtol=1e-12,atol=1e-14)
    for k in [1,3,5]:
        np.testing.assert_allclose(recommendation_summary[f'top_{k}_hit_rate'],independent[f'top_{k}_hit'].mean(),atol=1e-14)
        np.testing.assert_allclose(recommendation_summary[f'near_optimal_top_{k}_rate'],independent[f'near_optimal_top_{k}_hit'].mean(),atol=1e-14)
    np.testing.assert_allclose(recommendation_summary['mean_min_quality_regret'],independent.min_quality_regret.mean(),atol=1e-14)
    with sqlite3.connect(ROOT/'analysis/optuna/optuna_studies_v3.db') as db:
        studies=db.execute('SELECT study_id,study_name FROM studies').fetchall()
        assert len(studies)==22
        for ident,name in studies:
            states=db.execute('SELECT state,COUNT(*) FROM trials WHERE study_id=? GROUP BY state',(ident,)).fetchall()
            counts=dict(states);assert not any(counts.get(state,0) for state in ['RUNNING','WAITING','FAIL'])
            assert sum(counts.values())==(101 if name.startswith('deployment') else 51)
    for target in ['min_quality','avg_quality']:
        model=joblib.load(ROOT/'analysis/optuna'/f'final_model_{target}.joblib')
        assert model.n_features_in_==80 and np.isfinite(model.predict(data[features])).all()
        explained=np.load(D/f'shap_values_{target}.npz')
        assert explained['values'].shape==(1200,80)
        assert explained['features'].tolist()==features
        np.testing.assert_allclose(explained['values'].sum(axis=1)+float(explained['expected_value'].ravel()[0]),explained['predictions'],rtol=1e-7,atol=1e-9)
    cohort=pd.read_csv(ROOT/'learning_curves/data/cohort_500.csv',low_memory=False)
    ids=cohort.geometry_key.drop_duplicates().to_numpy()
    subsets=pd.read_csv(ROOT/'learning_curves/data/training_subsets.csv')
    for fold,(train,test) in enumerate(KFold(10,shuffle=True,random_state=42).split(ids),1):
        stored=np.load(ROOT/'learning_curves/data'/f'fold_{fold:02}.npz')
        np.testing.assert_array_equal(stored['test_ids'],test)
        assert stored['predictions'].shape==(3,8,2,50,9) and np.isfinite(stored['predictions']).all()
        assert np.isfinite(stored['train_metrics']).all()
        for (repeat,n),part in subsets[subsets.fold.eq(fold)].groupby(['repeat','n']):
            assert len(part)==n and part.geometry_key.nunique()==n
            assert set(part.geometry_key)<=set(ids[train]) and not set(part.geometry_key)&set(ids[test])
    anchors=pd.read_csv(ROOT/'learning_curves/results/learning_anchors.csv')
    assert len(anchors)==16 and set(anchors.training_geometries)=={50,75,100,150,200,300,400,450}
    pruning=pd.read_csv(D/'bidirectional_pruning_predictions.csv')
    assert len(pruning)==63000
    traces=pd.read_csv(D/'bidirectional_pruning_metrics.csv')
    assert len(traces)==14 and set(traces.remaining_geometry_features)=={78,60,40,24,12,6,0}
    for row in traces.itertuples():
        part=pruning[pruning.direction.eq(row.direction)&pruning.remaining_geometry_features.eq(row.remaining_geometry_features)]
        assert len(part)==4500 and not part.duplicated(keys).any()
        for target in ['min_quality','avg_quality']:
            np.testing.assert_allclose(getattr(row,'r2_'+target),r2_score(part[target],part['pred_'+target]),atol=1e-13)
    overlap=pd.read_csv(D/'removed_descriptor_overlap.csv')
    top=pd.read_csv(D/'descriptive_top24.csv').feature.tolist()
    assert len(top)==24 and len(overlap)==54 and not set(top)&set(overlap.removed)
    geom=data.drop_duplicates('geometry_key')
    corr=geom[[f for f in features if f.startswith('feature_')]].corr(method='spearman')
    for row in overlap.itertuples():
        np.testing.assert_allclose(row.absolute_rho,corr.loc[row.removed,top].abs().max(),atol=1e-13,equal_nan=True)
    importance=pd.read_csv(D/'optuna_feature_importance.csv')
    feature='feature_surface_area_to_bbox_surface_area'
    new_feature={}
    for target in ['min_quality','avg_quality']:
        part=importance[importance.target.eq(target)].sort_values('gain',ascending=False).reset_index(drop=True)
        sh=pd.read_csv(D/f'shap_importance_{target}.csv')
        new_feature[target]={'gain_rank':int(part.index[part.feature.eq(feature)][0])+1,
                             'gain_share':float(part.loc[part.feature.eq(feature),'gain'].iloc[0]/part.gain.sum()),
                             'mean_abs_shap_rank':int(sh.index[sh.feature.eq(feature)][0])+1,
                             'mean_abs_shap':float(sh.loc[sh.feature.eq(feature),'mean_abs_shap'].iloc[0])}
    figures=sorted((ROOT/'figures/results').glob('*.pdf'))+sorted((ROOT/'learning_curves/plots').glob('*.pdf'))
    required=['optuna_fair_nested_oof_metrics','regression_diagnostics','optuna_fair_nested_oof_recommendation',
              'round_based_pruning','removed_descriptor_overlap_profile','shap_summary_beeswarm_min_quality',
              'shap_summary_beeswarm_avg_quality','shap_setting_preference_min_quality','shap_setting_preference_avg_quality',
              'zusatz_01_empfehlungsbudget_qualitaetsverlust','zusatz_02_fehlerverteilung_je_koerper']
    assert all((ROOT/'figures/results'/f'{name}.pdf').is_file() for name in required)
    assert len(list((ROOT/'learning_curves/plots').glob('*.pdf')))==11
    manifest=[]
    for figure in figures:
        assert figure.stat().st_size>1000
        preview=figure.with_suffix('.png');assert preview.is_file()
        with Image.open(preview) as img:assert min(img.size)>200
        manifest.append({'path':str(figure.relative_to(ROOT)),'sha256':sha(figure)})
    (ROOT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    qa=ROOT/'visual_qa';qa.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    previews=[p.with_suffix('.png') for p in figures]
    for start in range(0,len(previews),6):
        sheet=Image.new('RGB',(1800,1600),'white');draw=ImageDraw.Draw(sheet)
        for i,path in enumerate(previews[start:start+6]):
            with Image.open(path) as source:
                tile=source.convert('RGB');tile.thumbnail((890,480))
            x=(i%2)*900;y=(i//2)*530
            sheet.paste(tile,(x+(900-tile.width)//2,y+28));draw.text((x+8,y+3),path.stem,fill='black',font=font)
        sheet.save(qa/f'contact_{start//6+1:02}.png')
    duplicate_audit=json.loads((ROOT/'corrected_descriptor_duplicate_audit.json').read_text())
    summary={'numeric_validation':'passed','visual_validation':'pending human-readable rendered review',
             'data_sha256':protocol['dataset_sha256'],'rows':4500,'step_files':500,'inputs':80,
             'studies':22,'trials':1222,'figure_count':len(figures),'new_feature_descriptive_importance':new_feature,
             'fold_grouping':'STEP filename; form identity not established','cad_reimported':False,
             'historical_artifacts_unchanged':True,'thesis_unchanged':True,
             'duplicate_descriptor_groups':duplicate_audit,
             'new_feature_interpretation':'Descriptive importance is not proof of nesting or incremental predictive benefit.'}
    (ROOT/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    recommendations=json.loads((D/'optuna_recommendation_summary.json').read_text())
    text='# Corrected-data experiment, 2026-10-06\n\n'
    text+='500 STEP filenames, 4,500 settings, 78 nonconstant geometric descriptors and two controls. '
    text+='Restored stored volumes and documented entity counts; body surface / BBox surface is included. No fresh CAD import.\n\n'
    text+='Primary evaluation: 10 outer filename-grouped folds, 3 inner folds, 50 sampled trials plus the fixed reference per outer study; 100 sampled deployment trials per target.\n\n'
    text+='| Model | Target | OOF R² | RMSE | MAE |\n| --- | --- | ---: | ---: | ---: |\n'
    for row in metrics[metrics.model.eq('optuna')].itertuples():text+=f'| {row.model} | {row.target} | {row.r2:.6f} | {row.rmse:.6f} | {row.mae:.6f} |\n'
    text+='\nRecommendation results:\n\n```json\n'+json.dumps(recommendations['optuna_lightgbm'],indent=2)+'\n```\n\n'
    text+='The full-data SHAP values and descriptive Top-24 overlap are interpretation aids. Pruning is exploratory; its ranks are learned inside each training fold. '
    text+='Learning curves repeat the fixed 600-tree reference at eight observed sample sizes; projections are conditional extrapolations.\n\n'
    text+='STEP filename groups do not prove independence of forms. The historical duplicate-vector finding still limits generalization. '
    text+='Gain or SHAP ranking alone does not establish incremental predictive benefit or a unique measure of nesting.\n\n'
    text+='Numeric checks passed. Rendered visual review is pending. Historical data, models, thesis source and thesis PDF remain unchanged.\n'
    (ROOT/'RESULTS.md').write_text(text,encoding='utf-8')
    bundle={'status':'trained_and_numerically_validated','visual_review':'pending',
            'dataset':'data/source_results/model_metrics/quality_training_dataset_used.csv',
            'dataset_sha256':protocol['dataset_sha256'],'feature_list':'data/source_results/model_metrics/used_model_features.csv',
            'features':features,'models':{target:'analysis/optuna/final_model_'+target+'.joblib' for target in ['min_quality','avg_quality']},
            'metrics':metrics[metrics.model.eq('optuna')].to_dict(orient='records'),
            'recommendation_summary':recommendations['optuna_lightgbm'],
            'source_code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*.py')},
            'scope':'500 held-out STEP filenames in internal nested OOF evaluation; fresh CAD shapes not independently confirmed',
            'path_base':'directory containing this JSON file'}
    (ROOT/'model_bundle.json').write_text(json.dumps(bundle,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
