"""Re-render only three layouts from saved numbers; never refit any model."""
from pathlib import Path
import pandas as pd,numpy as np
from regenerate_figures import load,label,ROOT,DATA,PARAMETERS,OUT,DERIVED

train=pd.read_csv(DATA/'quality_training_dataset_used.csv',low_memory=False)
pred=pd.read_csv(DERIVED/'optuna_nested_oof_predictions.csv')
order=pd.read_csv(DERIVED/'descriptive_top24.csv').feature.tolist()
scores=pd.read_csv(DERIVED/'shap_setting_preference_scores.csv',dtype={'setting':str})
metrics=pd.read_csv(DERIVED/'shap_setting_surrogate_metrics.csv')
setting=load('reviewed_setting_maps',ROOT/'analysis/figure_sources/generate_shap_setting_preferences.py')
setting.PROJECT=OUT;setting.TMP_DIR=DERIVED;setting.FEATURES=order
setting.LABELS={f:label(f) for f in order}
def load_target(target):
    indices=pred.groupby('geometry_key')[f'pred_{target}_quality'].idxmax()
    top=pred.loc[indices,['geometry_key',*PARAMETERS]].merge(
        train.drop_duplicates('geometry_key')[['geometry_key',*order]],on='geometry_key',validate='one_to_one').sort_values('geometry_key').reset_index(drop=True)
    return top,top[order].replace([np.inf,-np.inf],np.nan)
setting.load_target=load_target
for target in ['min','avg']:
    def saved_scores(features,labels,parameter,target=target):
        part=scores[scores.target.eq(target)&scores.parameter.eq(parameter)].drop(columns='target').copy()
        metric=metrics[metrics.target.eq(target)&metrics.parameter.eq(parameter)].iloc[0].drop(['target','parameter']).to_dict()
        return part,metric
    setting.shap_scores=saved_scores
    setting.make_figure(target)
fair=load('reviewed_primary_metrics',ROOT/'analysis/generate_fair_optuna_comparison.py')
fair.configure_style()
fair.plot_primary_metrics(pd.read_csv(DERIVED/'optuna_regression_metrics_pooled.csv'),
    pd.read_csv(DERIVED/'optuna_fair_absolute_bootstrap.csv'),OUT)
print('Two SHAP maps and the primary metric plot re-rendered from unchanged saved values.')
