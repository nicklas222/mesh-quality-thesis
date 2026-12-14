"""Regenerate every data/model-dependent thesis figure from the normalized run."""
import importlib.util
import json
import sys
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from normalize_dataset import ROOT, DATA, THESIS, PARAMETERS, TARGETS

OUT=ROOT/'figures/results'
DERIVED=ROOT/'analysis/derived'
FIGURE_SOURCES=ROOT/'analysis/figure_sources'


def load(name,path):
    if name == 'heatmap':
        target=ROOT/'analysis/generate_normalized_heatmap.py'
        target.write_text(path.read_text(encoding='utf-8').replace('24 geometric descriptors retained by staged pruning','Top 24 dimensionless descriptors by full-data gain (exploratory)'),encoding='utf-8')
        path=target
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def label(name):
    if name == 'feature_surface_area_to_bbox_surface_area': return 'Body surface / BBox surface'
    text=name.removeprefix('feature_').replace('_over_obb_diag3',' / d³').replace('_over_obb_diag2',' / d²').replace('_over_obb_diag',' / d')
    text=text.replace('obb_extent_1_over_diag','OBB longest extent / d').replace('obb_extent_2_over_diag','OBB middle extent / d').replace('obb_extent_3_over_diag','OBB shortest extent / d')
    text=text.replace('freecad_surface_','Surface: ').replace('freecad_curve_','Curve: ').replace('small_edge_ratio_lt_0_005_bbox','Edge fraction < 0.005 d').replace('small_edge_ratio_lt_0_001_bbox','Edge fraction < 0.001 d').replace('small_feature_ratio_to_bbox','Small feature / d')
    text=text.replace('small_edge_count_lt_0_005_bbox','Edge count < 0.005 d').replace('small_edge_count_lt_0_001_bbox','Edge count < 0.001 d')
    text=text.replace('small_face_ratio_lt_0_0001_bbox_area','Face fraction < 0.0001 d²').replace('small_face_count_lt_0_0001_bbox_area','Face count < 0.0001 d²')
    text=text.replace('_',' ')
    return text[:1].upper()+text[1:]


def save(fig,stem):
    for ext in ['png','pdf']: fig.savefig(OUT/f'{stem}.{ext}',bbox_inches='tight',dpi=240)
    plt.close(fig)


def overlap_plots(train,order,retained):
    g=train.drop_duplicates('geometry_key')
    corr=g[order].corr(method='spearman')
    gain=pd.read_csv(DERIVED/'combined_optuna_gain_order.csv').set_index('feature').mean_normalised_gain
    rows=[]
    for f in order:
        if f in retained:continue
        c=corr.loc[f,retained].dropna()
        partner=c.abs().idxmax() if len(c) else ''
        rows.append(dict(removed=f,retained_partner=partner,rho=c.get(partner,np.nan),absolute_rho=abs(c.get(partner,np.nan)),gain=gain.get(f,0)))
    overlap=pd.DataFrame(rows)
    overlap.to_csv(DERIVED/'removed_descriptor_overlap.csv',index=False)
    from overlap_profile import plot_profile
    plot_profile(overlap,OUT)
    for strong,stem in [(True,'removed_descriptors_information_replaced'),(False,'removed_descriptors_low_incremental_value')]:
        part=overlap.loc[overlap.absolute_rho.ge(.8) if strong else ~overlap.absolute_rho.ge(.8)].sort_values('absolute_rho' if strong else 'gain')
        fig,ax=plt.subplots(figsize=(12,max(4,len(part)*.25+1.5)))
        labels=[label(r.removed)+' → '+label(r.retained_partner) for r in part.itertuples()] if strong else [label(f) for f in part.removed]
        ax.barh(range(len(part)),part.absolute_rho if strong else part.gain*100,color='#2A8C82' if strong else '#C56A2D')
        ax.set_yticks(range(len(part)),labels,fontsize=7)
        ax.set(xlabel='Absolute Spearman correlation' if strong else 'Mean normalized gain (%)',title=f'{len(part)} descriptors '+('with strong correlation to the top 24' if strong else 'without strong correlation to the top 24'))
        fig.tight_layout();save(fig,stem)
    fig,ax=plt.subplots(figsize=(10,6))
    part=pd.concat([overlap.nsmallest(8,'absolute_rho'),overlap.nlargest(8,'absolute_rho')]).drop_duplicates('removed').sort_values('absolute_rho')
    ax.barh([label(x) for x in part.removed],part.absolute_rho,color='#2878A5');ax.set(xlabel='Maximum absolute Spearman correlation',title='Lowest and highest descriptor overlap')
    fig.tight_layout();save(fig,'removed_descriptor_overlap_extremes')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False)
    features=pd.read_csv(DATA/'used_model_features.csv').feature.tolist()
    ext=load('extended',ROOT/'analysis/generate_extended_results.py')
    ext.clean_feature=label
    ext.plot_target_distributions(train);ext.plot_parameter_effects(train)
    target=load('target_correlation',FIGURE_SOURCES/'generate_target_quality_correlation.py')
    target.ROOT=OUT;target.DATA_CANDIDATES=(DATA/'quality_training_dataset_used.csv',);target.main()
    if '--data-only' in sys.argv:
        print('Data-only figures regenerated.',flush=True)
        return
    ext.model_diagnostics(train);ext.plot_importance_and_shap(train,features)
    _,order=ext.importance_order(features)
    pd.DataFrame({'feature':order[:24]}).to_csv(DERIVED/'descriptive_top24.csv',index=False)
    heat=load('heatmap',FIGURE_SOURCES/'generate_selected_heatmap_24.py')
    heat.PROJECT=OUT;heat.TRAINING_DATA=DATA/'quality_training_dataset_used.csv';heat.FEATURES=order[:24]
    heat.LABELS={f:textwrap.fill(label(f),23) for f in order[:24]};heat.main()
    final=load('final_figures',ROOT/'analysis/generate_final_two_figures.py')
    final.feature_label=lambda f:textwrap.fill(label(f),23)
    final.configure_style();final.plot_heatmap(train,features)
    anchors_path=ROOT/'learning_curves/results/learning_anchors.csv'
    if anchors_path.exists():
        anchors=pd.read_csv(anchors_path)
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for ax,target,color in zip(axes,TARGETS,['#2878A5','#C56A2D']):
            p=anchors[anchors.target==target].sort_values('training_geometries')
            ax.plot(p.training_geometries,p.oof_r2,'o-',color=color,label='Grouped OOF validation')
            ax.fill_between(p.training_geometries,p.r2_low,p.r2_high,color=color,alpha=.15,label='95% geometry-bootstrap interval')
            ax.plot(p.training_geometries,p.train_r2,'s--',color='gray',label='Training')
            ax.set(xlabel='Training geometries',ylabel='R²',title=target.replace('_',' ').capitalize())
        axes[0].legend(fontsize=7)
        fig.suptitle('Raw dimensionless inputs: fixed 600 trees, 10 folds, 3 sampling seeds')
        fig.tight_layout();save(fig,'final_learning_curve_all_geometries')
    overlap_plots(train,order,order[:24])
    fair=load('fair',ROOT/'analysis/generate_fair_optuna_comparison.py')
    fair.configure_style();audit=fair.validate_primary_run()
    pred=pd.read_csv(DERIVED/'optuna_nested_oof_predictions.csv')
    pooled=pd.read_csv(DERIVED/'optuna_regression_metrics_pooled.csv');folds=pd.read_csv(DERIVED/'optuna_regression_metrics_by_fold.csv')
    fair.validate_primary_outputs(pred,pooled,folds,audit)
    absolute,difference=fair.bootstrap_predictions(pred,'nested_oof',fair.MODELS,5000,42)
    absolute.to_csv(DERIVED/'optuna_fair_absolute_bootstrap.csv',index=False);difference.to_csv(DERIVED/'optuna_fair_paired_differences.csv',index=False)
    rec={m:pd.read_csv(DERIVED/f'{m}_oof_recommendations.csv') for m in fair.MODELS}
    intervals,diffs=fair.recommendation_bootstrap(rec,5000,4242)
    intervals.to_csv(DERIVED/'optuna_fair_recommendation_bootstrap.csv',index=False);diffs.to_csv(DERIVED/'optuna_fair_recommendation_differences.csv',index=False)
    fair.plot_primary_metrics(pooled,absolute,OUT);fair.plot_fold_stability(folds,OUT);fair.plot_recommendations(rec,diffs,OUT)
    setting=load('setting_shap',FIGURE_SOURCES/'generate_shap_setting_preferences.py')
    setting.PROJECT=OUT;setting.TMP_DIR=DERIVED;setting.FEATURES=order[:24];setting.LABELS={f:label(f) for f in order[:24]}
    def load_target(target):
        indices=pred.groupby('geometry_key')[f'pred_{target}_quality'].idxmax()
        top=pred.loc[indices,['geometry_key',*PARAMETERS]].merge(train.drop_duplicates('geometry_key')[['geometry_key',*order[:24]]],on='geometry_key',validate='one_to_one').sort_values('geometry_key').reset_index(drop=True)
        return top,top[order[:24]].replace([np.inf,-np.inf],np.nan)
    setting.load_target=load_target;setting.main()
    print('All model and descriptor figures regenerated.',flush=True)


if __name__=='__main__':main()
