"""Prepare an isolated rerun without copying any historical fitted results."""
from pathlib import Path
import ast
import hashlib
import json
import shutil
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
OLD = WORKSPACE / 'LightGBM&XGBoost Pipeline/outputs/scale_invariance_20261002'
NEW = WORKSPACE / 'LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006'
DATA = NEW / 'data/source_results/model_metrics'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    descriptor = json.loads((WORKSPACE/'Thesis_LaTeX_Offline/prepared_ml_dataset_20261006.json').read_text())
    assert sha(DATA/'quality_training_dataset_used.csv') == descriptor['dataset_sha256']
    scripts = [
        'analysis/run_optuna_nested_evaluation.py', 'analysis/generate_extended_results.py',
        'analysis/generate_fair_optuna_comparison.py', 'analysis/generate_final_two_figures.py',
        'analysis/figure_sources/generate_selected_heatmap_24.py',
        'analysis/figure_sources/generate_target_quality_correlation.py',
        'analysis/figure_sources/generate_shap_setting_preferences.py',
        'retrain_learning_curves.py', 'retrain_pruning.py', 'regenerate_figures.py',
        'overlap_profile.py', 'create_additional_thesis_figures.py', 'make_figure_contact_sheets.py',
    ]
    scripts += ['learning_curves/code/'+name for name in [
        'analyse_learning_curves.py','curve_models.py','export_models.py',
        'predict_curve.py','refit_learning_curves.py']]
    protocol = NEW/'training_protocol.json'
    if protocol.exists():
        raise RuntimeError('Training setup already exists; use run_corrected_pipeline.py to resume.')
    protected = [OLD/'data/source_results/model_metrics/quality_training_dataset_used.csv',
                 WORKSPACE/'Thesis_LaTeX_Offline/main.tex', WORKSPACE/'Thesis_LaTeX_Offline/main.pdf',
                 WORKSPACE/'Thesis_LaTeX_Offline/active_ml_dataset.json']
    protected += list((OLD/'analysis/optuna').glob('final_model_*.joblib'))
    provenance = []
    for name in scripts:
        source, destination = OLD/name, NEW/name
        if not source.is_file():
            raise FileNotFoundError(source)
        destination.parent.mkdir(parents=True,exist_ok=True)
        text = source.read_text(encoding='utf-8-sig')
        if name == 'regenerate_figures.py':
            text = text.replace("text=name.removeprefix('feature_')", "text=name.removeprefix('feature_')")
            text = text.replace("    text=name.removeprefix('feature_')", "    if name == 'feature_surface_area_to_bbox_surface_area': return 'Body surface / BBox surface'\n    text=name.removeprefix('feature_')")
        if name.endswith('generate_shap_setting_preferences.py'):
            text = text.replace('from the 24\nretained geometric descriptors', 'from the descriptive Top-24\ngeometric descriptors')
            text = text.replace('Two secondary LightGBM classifiers per target', 'Two descriptive LightGBM classifiers per target')
            # Keep title, explanations, panel headings and footer in separate rows.
            text = text.replace('figsize=(10.6, 8.4)', 'figsize=(12.2, 9.4)')
        if name == 'create_additional_thesis_figures.py':
            text = text.replace("OUT=THESIS/'Neue_Grafiken_Raw_Normierung_20261002'", "OUT=ROOT/'figures/results'\nOUT.mkdir(parents=True,exist_ok=True)")
        destination.write_text(text,encoding='utf-8')
        ast.parse(text,filename=name)
        provenance.append({'script':name,'historical_sha256':sha(source),'rerun_sha256':sha(destination)})
    # The historical normalizer's main() must never regenerate the corrected data.
    (NEW/'normalize_dataset.py').write_text('''"""Read-only run context. Corrected data were prepared separately; no CAD import."""\nfrom pathlib import Path\nROOT=Path(__file__).resolve().parent\nWORKSPACE=next(p for p in ROOT.parents if (p/'project_paths.json').is_file())\nTHESIS=WORKSPACE/'Thesis_LaTeX_Offline'\nDATA=ROOT/'data/source_results/model_metrics'\nPARAMETERS=['size_factor','maximum_refinement']\nTARGETS=['min_quality','avg_quality']\n''',encoding='utf-8')
    (NEW/'runtime_paths.py').write_text('''"""Run-specific paths; no historical active_run fallback."""\nfrom normalize_dataset import ROOT,WORKSPACE,THESIS\nLEARNING_CODE=ROOT/'learning_curves/code'\n''',encoding='utf-8')
    shutil.copy2(DATA/'prepared_model_features.csv',DATA/'used_model_features.csv')
    payload = {
        'dataset_sha256':descriptor['dataset_sha256'], 'feature_sha256':sha(DATA/'used_model_features.csv'),
        'rows':4500,'step_files':500,'eligible_inputs':80,'eligible_geometry_features':78,
        'new_feature':'feature_surface_area_to_bbox_surface_area',
        'outer_folds':10,'inner_folds':3,'nested_sampled_trials':50,'deployment_sampled_trials':100,
        'optuna_parallel_trials':2,'lightgbm_threads_per_fit':1,
        'fold_group':'geometry_key (STEP filename); no proven form-identity grouping',
        'learning_protocol':{'folds':10,'trees':600,'sizes':[50,75,100,150,200,300,400,450],'seeds':[42,137,2026]},
        'pruning_protocol':{'folds':5,'trees':600,'ranks':'target-specific training-fold gain','counts':[78,60,40,24,12,6,0]},
        'shap_scope':'descriptive final full-data regressors; setting classifiers explain OOF-selected labels, not independently validated recommendations',
        'raw_steps_reimported':False,'thesis_modified':False,'historical_results_reused':False,
        'source_scripts':provenance,
        'protected_historical_files':{str(p.relative_to(WORKSPACE)):sha(p) for p in protected},
    }
    protocol.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps({'ready':True,'run':str(NEW),'scripts':len(scripts),'dataset_sha256':payload['dataset_sha256']}))

if __name__=='__main__':main()
