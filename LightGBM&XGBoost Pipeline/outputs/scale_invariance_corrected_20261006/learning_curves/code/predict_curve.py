"""Evaluate a saved curve model; outputs are projections, not measurements."""
import argparse,json
from pathlib import Path
import pandas as pd
from curve_models import loss,KINDS
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--target',choices=['min_quality','avg_quality'],required=True)
ap.add_argument('--model',choices=KINDS,default='Power');ap.add_argument('--total-geometries',type=int,required=True)
args=ap.parse_args()
if args.total_geometries<500:ap.error('This planning command starts at the current total cohort of 500.')
a=pd.read_csv(ROOT/'results/curve_fits.csv');row=a[(a.target==args.target)&(a.model==args.model)].iloc[0]
p=json.loads(row.parameters);n=.9*args.total_geometries
observed=pd.read_csv(ROOT/'results/learning_anchors.csv')
base=observed[(observed.target==args.target)&(observed.training_geometries==450)].iloc[0].oof_r2
gain=float(loss(args.model,450,p)-loss(args.model,n,p));score=base+gain
print(json.dumps({'target':args.target,'curve_model':args.model,'total_geometries':args.total_geometries,
 'training_geometries_per_fold':n,'observed_baseline_r2':base,'projected_increment':gain,
 'anchored_projected_r2':score,'raw_fitted_r2':float(1-loss(args.model,n,p)),
 'admissible_score':bool(score<=1 and loss(args.model,n,p)>=0),
 'status':'conditional projection under the same ten-fold protocol'},indent=2))
