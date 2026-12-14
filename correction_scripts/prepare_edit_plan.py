"""Read-only scientific checks and an explicit edit plan for the CSV author."""
from pathlib import Path
import csv, hashlib, json, math, sys
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TASK=Path(__file__).resolve().parent
OLD_RUN=ROOT/'LightGBM&XGBoost Pipeline/outputs/scale_invariance_20261002'
NEW_RUN=ROOT/'LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006'
THESIS=ROOT/'Thesis_LaTeX_Offline'
AUDIT=THESIS/'Pruefung_Geometriemerkmale_20261004'
NEW_FEATURE='feature_surface_area_to_bbox_surface_area'
RAW=ROOT/'Mesh_Quality_Thesis_Verwendete_Dateien/data/source_results/model_metrics/quality_training_dataset_used.csv'
NORMAL=THESIS/'data/quality_training_dataset_dimensionless.csv'
GEOMETRY=THESIS/'data/step_features_dimensionless.csv'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def key(v): return str(v).replace('\\','/').split('/')[-1].strip().casefold()
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        return reader.fieldnames,list(reader)
def close(a,b): return bool(np.isclose(float(a),float(b),rtol=1e-7,atol=1e-12))

assert sha(RAW)=='e65f624b9f54fc7ded7958247261af7e35330f4c47f44b9594ea2b5daa2695f8'
assert sha(NORMAL)=='b00b9c8690ef9e6d2cb190ad474ffe0a29e34e1ec40bb31333b3aaf5a81cc01f'
assert not NEW_RUN.exists(), 'A prepared run already exists; inspect it before replacing.'
rh,raw_rows=read_csv(RAW)
nh,norm_rows=read_csv(NORMAL)
gh,geometry_rows=read_csv(GEOMETRY)
assert len(norm_rows)==4500 and len(geometry_rows)==500
norm_keys=[key(r['geometry_key']) for r in norm_rows]
geometry_keys=[key(r['geometry_key']) for r in geometry_rows]
cohort=set(geometry_keys)
assert len(cohort)==500 and set(norm_keys)==cohort
assert set(Counter(norm_keys).values())=={9}
raw_indexes=[i for i,r in enumerate(raw_rows) if key(r['geometry']) in cohort]
raw_used=[raw_rows[i] for i in raw_indexes]
assert len(raw_used)==4500
assert [key(r['geometry']) for r in raw_used]==norm_keys
for original,current in zip(raw_used,norm_rows):
    for name in ['size_factor','maximum_refinement','min_quality','avg_quality']:
        assert original[name]==current[name], f'Candidate/target alignment failed: {name}'
raw_geometry={key(r['geometry']):r for r in raw_used}
norm_geometry={key(r['geometry_key']):r for r in norm_rows}
for rows,cols,id_col in [(raw_used,rh,'geometry'),(norm_rows,nh,'geometry_key')]:
    by_geometry={}
    feature_columns=[c for c in cols if c.startswith('feature_')]
    for row in rows:
        name=key(row[id_col]); values=tuple(row[c] for c in feature_columns)
        if name in by_geometry: assert by_geometry[name]==values, 'Features vary across settings'
        by_geometry[name]=values

cad_path=OLD_RUN/'cad_intrinsic.json'
cad=json.loads(cad_path.read_text(encoding='utf-8'))
_,box_rows=read_csv(THESIS/'bounding_boxes.csv')
boxes={key(r['filename']):r for r in box_rows}
assert len(boxes)==len(box_rows) and cohort.issubset(boxes)
_,corrections=read_csv(AUDIT/'Belegte_Korrekturen_nicht_angewendet.csv')
assert len(corrections)==4482
correction_map={}
classification=Counter()
for c in corrections:
    name=key(c['geometry_key']);feature=c['original_feature'];value=float(c['verified_raw_value'])
    assert name in cohort and (name,feature) not in correction_map
    assert raw_geometry[name][feature]=='', 'Refusing to replace an existing measurement'
    if feature=='feature_volume':
        assert math.isfinite(value) and value>0 and close(value,cad[name]['volume'])
        classification['volume']+=1
        new_raw=c['verified_raw_value']
    else:
        assert feature.startswith('feature_freecad_') and feature.endswith('_count')
        assert value==0 and cad[name].get(feature.removeprefix('feature_'),0)==0
        classification['entity_count_zero']+=1
        new_raw='0'
    correction_map[name,feature]=new_raw
assert classification=={'volume':375,'entity_count_zero':4107}
count_features=sorted({f for _,f in correction_map if f.startswith('feature_freecad_')})
assert len(count_features)==13

diagonals={};ratios={};body_audit=[];normal_values={}
for name in geometry_keys:
    measurement=cad[name]; r=raw_geometry[name];box=boxes[name]
    dims=np.array([float(box[f'dimension_{axis}_mm']) for axis in 'xyz'])
    axes=np.array([[float(box[f'{axis}_direction_{component}']) for component in 'xyz'] for axis in 'xyz'])
    assert np.isfinite(dims).all() and (dims>0).all()
    assert np.max(abs(axes@axes.T-np.eye(3)))<=1e-8
    d=float(np.linalg.norm(dims));diagonals[name]=d
    a,b,c=dims
    box_area=float(2*(a*b+a*c+b*c))
    area=float(r['feature_surface_area'])
    assert area>0 and close(area,measurement['surface_area'])
    ratio=area/box_area
    assert math.isfinite(ratio) and ratio>0
    ratios[name]=repr(ratio)
    repaired_volume=float(correction_map.get((name,'feature_volume'),r['feature_volume']))
    assert repaired_volume>0 and close(repaired_volume,measurement['volume'])
    normal_volume=repaired_volume/d**3
    if (name,'feature_volume') in correction_map:
        assert norm_geometry[name]['feature_volume_over_obb_diag3']==''
        normal_values[name,'feature_volume_over_obb_diag3']=repr(normal_volume)
    else:
        assert close(normal_volume,norm_geometry[name]['feature_volume_over_obb_diag3'])
    stored=norm_geometry[name]
    ext=np.array([float(stored[f'feature_obb_extent_{i}_over_diag']) for i in range(1,4)])
    area_norm=float(stored['feature_surface_area_over_obb_diag2'])
    ratio_from_normal=area_norm/(2*(ext[0]*ext[1]+ext[0]*ext[2]+ext[1]*ext[2]))
    assert np.isclose(ratio,ratio_from_normal,rtol=2e-13,atol=0)
    # Actual absent radius statistics retain their missing values.
    for prefix in ['circle_radius','cylinder_radius']:
        if not measurement[prefix]:
            assert all(v=='' for col,v in stored.items() if col.startswith('feature_'+prefix+'_') and not col.endswith('_count'))
    for feature in count_features:
        v=correction_map.get((name,feature),r[feature])
        assert v!='' and float(v)>=0 and float(v).is_integer()
        assert float(v)==measurement.get(feature.removeprefix('feature_'),0)
    body_audit.append({'geometry_key':name,'diagonal_mm':d,'bbox_surface_area_mm2':box_area,
        'body_surface_area_mm2':area,'volume_mm3':repaired_volume,'normalized_volume':normal_volume,
        'surface_area_to_bbox_surface_area':ratio,
        'correction_count':sum(k==name for k,f in correction_map)})
for (name,feature),value in correction_map.items():
    if feature!='feature_volume': normal_values[name,feature]=value

dataset_specs=[]
for name,source,headers,rows,indexes,id_column,change_values,output in [
    ('raw',RAW,rh,raw_rows,raw_indexes,'geometry',correction_map,
     NEW_RUN/'data/raw/quality_training_dataset_corrected.csv'),
    ('normalized',NORMAL,nh,norm_rows,list(range(len(norm_rows))),'geometry_key',normal_values,
     NEW_RUN/'data/source_results/model_metrics/quality_training_dataset_used.csv'),
    ('geometry',GEOMETRY,gh,geometry_rows,list(range(len(geometry_rows))),'geometry_key',normal_values,
     NEW_RUN/'step_features_dimensionless.csv')]:
    changes=[];new_values=[]
    for output_index,source_index in enumerate(indexes):
        row=rows[source_index];g=key(row[id_column]);new_values.append(ratios[g])
        for feature in headers:
            if (g,feature) in change_values:
                assert row[feature]==''
                changes.append({'row':output_index,'column':headers.index(feature),
                                'old':row[feature],'value':change_values[g,feature]})
    assert len(changes)==(4482 if name=='geometry' else 40338)
    dataset_specs.append({'name':name,'source':str(source),'sourceRows':len(rows),
        'sourceColumns':len(headers),'sourceHeaders':headers,'rowIndexes':indexes,
        'changes':changes,'newFeatureValues':new_values,'output':str(output)})
protected_manifest=json.loads((ROOT/'migration/thesis_revision_20261006/revision_manifest.json').read_text(encoding='utf-8'))
protected={name:sha(ROOT/name) for name in protected_manifest['protected_sha256']}
assert protected==protected_manifest['protected_sha256']
source_paths=[RAW,NORMAL,GEOMETRY,cad_path,THESIS/'bounding_boxes.csv',
    AUDIT/'Belegte_Korrekturen_nicht_angewendet.csv',THESIS/'active_ml_dataset.json',
    THESIS/'main.tex',THESIS/'main.pdf',OLD_RUN/'data/source_results/model_metrics/used_model_features.csv']
sources={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
profiles=[]
samples=[n for n in geometry_keys if (n,'feature_volume') in correction_map][:6]
for name in samples:
    r=raw_geometry[name]
    profiles.append({'geometry':name,'old_volume':r['feature_volume'],
        'new_volume':correction_map[name,'feature_volume'],
        'filled_counts':sum(g==name and f!='feature_volume' for g,f in correction_map),
        'ratio':ratios[name]})
plan={'newFeature':NEW_FEATURE,'datasets':dataset_specs,'sources':sources,
    'protected':protected,'newRun':str(NEW_RUN),'profiles':profiles}
(TASK/'edit_plan.json').write_text(json.dumps(plan,ensure_ascii=False),encoding='utf-8')
(TASK/'body_checks.json').write_text(json.dumps(body_audit,indent=2),encoding='utf-8')
print(json.dumps({'cohort':500,'rows':4500,'unique_corrections':dict(classification),
    'row_corrections':40338,'ratio_range':[min(float(v) for v in ratios.values()),max(float(v) for v in ratios.values())],
    'excluded_raw_rows':len(raw_rows)-len(raw_used)},indent=2))
