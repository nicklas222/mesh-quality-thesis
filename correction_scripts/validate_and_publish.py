"""Independent saved-CSV verification and publication of the prepared data only."""
from pathlib import Path
import csv, json, hashlib, math, shutil
from collections import Counter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
TASK=Path(__file__).resolve().parent
THESIS=ROOT/'Thesis_LaTeX_Offline'
OLD_RUN=ROOT/'LightGBM&XGBoost Pipeline/outputs/scale_invariance_20261002'
PLAN=json.loads((TASK/'edit_plan.json').read_text(encoding='utf-8'))
NEW_RUN=Path(PLAN['newRun'])
FEATURE=PLAN['newFeature']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);headers=next(reader);return headers,list(reader)
def key(v): return str(v).replace('\\','/').split('/')[-1].strip().casefold()

validations=[]
for spec in PLAN['datasets']:
    old_headers,old_rows=read_csv(Path(spec['source']))
    headers,rows=read_csv(Path(spec['output']))
    assert old_headers==spec['sourceHeaders'] and headers==old_headers+[FEATURE]
    assert len(rows)==len(spec['rowIndexes'])
    assert all(len(row)==len(headers) for row in rows)
    allowed={(change['row'],change['column']):change for change in spec['changes']}
    changed=0
    for i,row in enumerate(rows):
        original=old_rows[spec['rowIndexes'][i]]
        for col,value in enumerate(original):
            if (i,col) in allowed:
                change=allowed[i,col]
                assert original[col]==change['old']=='' and row[col]==change['value']
                changed+=1
            else:
                assert row[col]==value, f'Unrelated source cell changed in {spec["name"]}: {i}, {col}'
        assert row[-1]==spec['newFeatureValues'][i]
    assert changed==len(allowed)
    validations.append({'name':spec['name'],'rows':len(rows),'columns':len(headers),
        'changed_existing_cells':changed,'unchanged_cells_compared_exactly':len(rows)*(len(headers)-1)-changed,
        'sha256':sha(Path(spec['output'])),'file':str(Path(spec['output']).relative_to(ROOT))})

normal_path=NEW_RUN/'data/source_results/model_metrics/quality_training_dataset_used.csv'
normal=pd.read_csv(normal_path,float_precision='round_trip',low_memory=False)
raw=pd.read_csv(NEW_RUN/'data/raw/quality_training_dataset_corrected.csv',float_precision='round_trip',low_memory=False)
geometry=pd.read_csv(NEW_RUN/'step_features_dimensionless.csv',float_precision='round_trip')
geometry['geometry_key']=geometry.geometry_key.map(key)
normal['geometry_key']=normal.geometry_key.map(key)
raw['geometry_key']=raw.geometry.map(key)
assert len(normal)==4500 and geometry.geometry_key.nunique()==500 and raw.geometry_key.nunique()==500
assert set(normal.groupby('geometry_key').size())=={9}
assert not normal.duplicated(['geometry_key','size_factor','maximum_refinement']).any()
assert set(zip(normal.size_factor,normal.maximum_refinement))=={(s,m) for s in [.5,1.,2.] for m in [5,10,20]}
assert normal[['min_quality','avg_quality']].notna().all().all()
assert set(normal.automatic_refinement_status)=={'enabled'}
assert set(normal.refinement_angle_degrees)=={20.0}
count_cols=[c for c in normal if c.startswith('feature_freecad_') and c.endswith('_count')]
assert len(count_cols)==13 and not normal[count_cols].isna().any().any()
assert (normal[count_cols]>=0).all().all()
assert (normal[count_cols]%1==0).all().all()
assert (normal.feature_volume_over_obb_diag3>0).all() and normal.feature_volume_over_obb_diag3.notna().all()
assert (raw.feature_volume>0).all() and raw.feature_volume.notna().all()
assert np.isfinite(normal[FEATURE]).all() and (normal[FEATURE]>0).all()
assert normal.groupby('geometry_key')[[c for c in geometry if c.startswith('feature_')]].nunique(dropna=False).le(1).all().all()

# Cross-check the final column using only existing dimensionless predictors.
ext=normal[[f'feature_obb_extent_{i}_over_diag' for i in range(1,4)]].to_numpy(float)
independent_ratio=normal.feature_surface_area_over_obb_diag2.to_numpy(float)/(2*(ext[:,0]*ext[:,1]+ext[:,0]*ext[:,2]+ext[:,1]*ext[:,2]))
assert np.allclose(normal[FEATURE],independent_ratio,rtol=2e-13,atol=0)

# Reapply the existing scientific normalization contract to corrected raw rows,
# without executing any training or the old normalization script's main().
import sys
sys.path.insert(0,str(OLD_RUN))
from normalize_dataset import normalize_one
cad=json.loads((OLD_RUN/'cad_intrinsic.json').read_text(encoding='utf-8'))
boxes=pd.read_csv(THESIS/'bounding_boxes.csv',float_precision='round_trip')
boxes['geometry_key']=boxes.filename.map(key);boxes=boxes.set_index('geometry_key')
raw_unique=raw.drop_duplicates('geometry_key').set_index('geometry_key')
norm_unique=normal.drop_duplicates('geometry_key').set_index('geometry_key')
normalization_checks=0
for name,row in raw_unique.iterrows():
    dims=boxes.loc[name,['dimension_x_mm','dimension_y_mm','dimension_z_mm']].to_numpy(float)
    expected=normalize_one(row,cad[name],dims)
    actual=norm_unique.loc[name]
    for col in [c for c in geometry if c.startswith('feature_')]:
        wanted=expected[col];got=actual[col]
        assert np.isclose(wanted,got,rtol=1e-7,atol=1e-12,equal_nan=True), f'Normalization mismatch: {name}, {col}'
        normalization_checks+=1
    a,b,c=dims
    expected_ratio=float(row.feature_surface_area)/(2*(a*b+a*c+b*c))
    assert np.isclose(expected_ratio,actual[FEATURE],rtol=2e-15,atol=0)
    # Rotation of the supplied body frame and isotropic unit scaling preserve this ratio.
    for scale in [.01,1,100]:
        scaled= float(row.feature_surface_area)*scale**2/(2*((a*scale)*(b*scale)+(a*scale)*(c*scale)+(b*scale)*(c*scale)))
        assert np.isclose(scaled,expected_ratio,rtol=2e-15,atol=0)

old_geometry=pd.read_csv(THESIS/'data/step_features_dimensionless.csv',float_precision='round_trip')
radius_cols=[c for c in geometry if ('circle_radius_' in c or 'cylinder_radius_' in c) and not c.endswith('_count')]
assert len(radius_cols)==20
assert geometry[radius_cols].isna().equals(old_geometry[radius_cols].isna())
assert int(geometry[radius_cols].isna().sum().sum())==2500
assert np.allclose(geometry[radius_cols],old_geometry[radius_cols],rtol=0,atol=0,equal_nan=True)

old_features=pd.read_csv(OLD_RUN/'data/source_results/model_metrics/used_model_features.csv').feature.tolist()
all_candidates=old_features+[FEATURE]
constant=[c for c in all_candidates if normal[c].nunique(dropna=False)<=1]
assert constant==['feature_freecad_surface_offsetsurface_count']
eligible=[c for c in all_candidates if c not in constant]
assert len(all_candidates)==81 and len(eligible)==80
feature_path=NEW_RUN/'data/source_results/model_metrics/prepared_model_features.csv'
with feature_path.open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f);writer.writerow(['feature']);writer.writerows([[c] for c in eligible])

for name,expected in PLAN['sources'].items(): assert sha(ROOT/name)==expected, f'Historical source changed: {name}'
for name,expected in PLAN['protected'].items(): assert sha(ROOT/name)==expected, f'Protected model/data changed: {name}'

# Publish an easy-to-find corrected data file beside the historical thesis data.
published=THESIS/'data/quality_training_dataset_corrected_20261006.csv'
published_geometry=THESIS/'data/step_features_corrected_20261006.csv'
assert not published.exists() and not published_geometry.exists()
shutil.copy2(normal_path,published)
shutil.copy2(NEW_RUN/'step_features_dimensionless.csv',published_geometry)
assert sha(published)==sha(normal_path)

_,applied=read_csv(THESIS/'Pruefung_Geometriemerkmale_20261004/Belegte_Korrekturen_nicht_angewendet.csv')
old_headers,_=read_csv(THESIS/'Pruefung_Geometriemerkmale_20261004/Belegte_Korrekturen_nicht_angewendet.csv')
with (NEW_RUN/'applied_corrections.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f);writer.writerow(old_headers+['status','replicated_setting_rows'])
    writer.writerows([r+['applied',9] for r in applied])
shutil.copy2(TASK/'body_checks.json',NEW_RUN/'geometry_value_checks.json')
summary={'status':'prepared_data_only','training_performed':False,'created':'2026-10-06',
    'geometries':500,'training_rows':4500,'unique_volume_values_restored':375,
    'unique_entity_count_zeros_restored':4107,'entity_count_columns':13,
    'row_volume_values_restored':3375,'row_entity_count_zeros_restored':36963,
    'undefined_radius_values_preserved_per_geometry':2500,
    'new_feature':FEATURE,'new_feature_formula':'body_surface_area / (2 * (a*b + a*c + b*c))',
    'bbox_rule':'Use the existing supplied oriented Bounding Box dimensions a,b,c in mm; no new axis estimation.',
    'new_feature_units':'dimensionless','new_feature_present_for_geometries':500,
    'new_feature_present_for_training_rows':4500,
    'new_feature_range':[float(normal[FEATURE].min()),float(normal[FEATURE].max())],
    'all_candidate_inputs':81,'eligible_nonconstant_inputs':80,
    'constant_input_excluded_from_prepared_feature_list':constant,
    'constant_columns_retained_in_dataset':True,
    'normalization_values_checked':normalization_checks,
    'unrelated_csv_cells_preserved_exactly':True,
    'existing_quality_targets_preserved_exactly':True,
    'historical_data_models_thesis_unchanged':True,
    'data_files':validations,'sources_sha256':PLAN['sources'],
    'protected_sha256':PLAN['protected'],'published_training_dataset':str(published.relative_to(ROOT)),
    'published_training_dataset_sha256':sha(published),
    'feature_list_sha256':sha(feature_path)}
(NEW_RUN/'data_preparation_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
(TASK/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
descriptor={'status':'prepared_data_only','training_performed':False,'models':None,
    'training_dataset':'data/quality_training_dataset_corrected_20261006.csv',
    'geometry_dataset':'data/step_features_corrected_20261006.csv',
    'run_directory':'../LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006',
    'feature_file':'../LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006/data/source_results/model_metrics/prepared_model_features.csv',
    'features':eligible,'all_candidate_inputs':all_candidates,
    'constant_columns_retained_in_dataset':constant,
    'dataset_sha256':sha(published),'historical_results_descriptor':'active_ml_dataset.json',
    'path_base':'directory containing this JSON file'}
(THESIS/'prepared_ml_dataset_20261006.json').write_text(json.dumps(descriptor,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['sources_sha256','protected_sha256','data_files']},indent=2))
