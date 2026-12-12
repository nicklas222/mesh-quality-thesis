"""Compact read-only snapshot of the supervised experiment."""
from pathlib import Path
import json,sqlite3
ROOT=Path(__file__).resolve().parent
status=json.loads((ROOT/'pipeline_status.json').read_text())
result={'status':status['status'],'stages':{k:v['status'] for k,v in status['stages'].items()}}
db=ROOT/'analysis/optuna/optuna_studies_v3.db'
if db.exists():
    with sqlite3.connect('file:'+db.as_posix()+'?mode=ro',uri=True) as connection:
        studies=connection.execute('SELECT s.study_name,COUNT(*),SUM(t.state IN (\'COMPLETE\',\'PRUNED\')) FROM studies s JOIN trials t ON t.study_id=s.study_id GROUP BY s.study_id').fetchall()
        result.update(studies_started=len(studies),studies_finished=sum(n==(101 if name.startswith('deployment') else 51) for name,_,n in studies),terminal_trials=sum(n or 0 for _,_,n in studies),planned_trials=1222)
        if studies:result['current_study']={'name':studies[-1][0],'terminal_trials':studies[-1][2]}
result['learning_folds_saved']=len(list((ROOT/'learning_curves/data').glob('fold_*.npz')))
result['learning_plots']=len(list((ROOT/'learning_curves/plots').glob('*.pdf')))
result['result_plots']=len(list((ROOT/'figures/results').glob('*.pdf')))
print(json.dumps(result))
