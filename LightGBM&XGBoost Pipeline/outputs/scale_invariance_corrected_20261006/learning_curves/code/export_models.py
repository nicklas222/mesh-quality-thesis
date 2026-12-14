"""Export portable curve parameters, using JSON null for missing intersections."""
import json,math
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value
def export():
    fits=pd.read_csv(ROOT/'results/curve_fits.csv').to_dict(orient='records')
    convergence=pd.read_csv(ROOT/'results/convergence.csv').to_dict(orient='records')
    common=pd.read_csv(ROOT/'results/shared_limit.csv').to_dict(orient='records')
    for item in fits+common:item['parameters']=json.loads(item['parameters'])
    for item in convergence:
        for name in ['training_parameters','validation_parameters']:item[name]=json.loads(item[name])
    payload={'definition':'L(n)=1-R2(n); x=n/50','observed_sizes':[50,75,100,150,200,300,400,450],
      'families':{'Power':'c+a*x^(-b)','Exponential':'c+a*exp(-(x-1)/tau)','Logarithmic':'a+b*log(x)',
        'VAP3':'exp(a+b/x+c*log(x))','Constant':'c'},'parameter_order':{'Power':['c','a','b'],
        'Exponential':['c','a','tau'],'Logarithmic':['a','b'],'VAP3':['a','b','c'],'Constant':['c']},
      'validation_curves':fits,'convergence_diagnostics':convergence,'common_limit_hypothesis':common,
      'forecast_status':'conditional extrapolation, not additional observed performance'}
    (ROOT/'models/learning_curve_models.json').write_text(json.dumps(clean(payload),indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':export()
