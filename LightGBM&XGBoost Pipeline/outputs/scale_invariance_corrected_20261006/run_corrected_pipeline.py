"""Supervise and checkpoint the complete corrected-data experiment."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import psutil
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
STATUS=ROOT/'pipeline_status.json'
LOGS=ROOT/'logs'

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_status(status):
    status['updated_at']=now()
    tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2),encoding='utf-8');tmp.replace(STATUS)

def main():
    LOGS.mkdir(exist_ok=True)
    protocol=json.loads((ROOT/'training_protocol.json').read_text())
    data=ROOT/'data/source_results/model_metrics'
    assert sha(data/'quality_training_dataset_used.csv')==protocol['dataset_sha256']
    assert sha(data/'used_model_features.csv')==protocol['feature_sha256']
    status=json.loads(STATUS.read_text()) if STATUS.exists() else {'started_at':now(),'stages':{}}
    previous_pid=status.get('supervisor_pid')
    if previous_pid and previous_pid!=os.getpid() and psutil.pid_exists(previous_pid):
        try:
            command=psutil.Process(previous_pid).cmdline()
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            command=[]
        if any('run_corrected_pipeline.py' in argument for argument in command):
            raise RuntimeError(f'Pipeline supervisor {previous_pid} is already active. Do not launch overlapping Optuna runs.')
    status.update(status='running',supervisor_pid=os.getpid(),python=sys.executable)
    write_status(status)
    environment=os.environ.copy()
    environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    # Three independent branches use about four CPU threads in total.
    branches={
        'training':[['analysis/run_optuna_nested_evaluation.py','--nested-trials','50','--final-trials','100']],
        'learning_curves':[['retrain_learning_curves.py'],['learning_curves/code/analyse_learning_curves.py']],
        'pruning':[['retrain_pruning.py']],
    }
    running={}
    def launch(name,commands,index=0):
        stage=status['stages'].get(name,{})
        if stage.get('status')=='complete':return
        log_path=LOGS/(name+'.log')
        handle=log_path.open('a',encoding='utf-8')
        handle.write('\n'+now()+' Starting '+str(commands[index])+'\n');handle.flush()
        process=subprocess.Popen([sys.executable,'-u',*commands[index]],cwd=ROOT,env=environment,stdout=handle,stderr=subprocess.STDOUT)
        running[name]=(process,handle,commands,index)
        status['stages'][name]={'status':'running','started_at':stage.get('started_at',now()),'pid':process.pid,'command':commands[index],'log':str(log_path.relative_to(ROOT))}
        write_status(status)
    for name,commands in branches.items():launch(name,commands)
    while running:
        for name,(process,handle,commands,index) in list(running.items()):
            code=process.poll()
            if code is None:continue
            handle.close();del running[name]
            if code==0 and index+1<len(commands):launch(name,commands,index+1)
            else:
                status['stages'][name].update(status='complete' if code==0 else 'failed',exit_code=code,finished_at=now())
                write_status(status)
        time.sleep(3)
    if any(status['stages'][name]['status']!='complete' for name in branches):
        status['status']='failed';write_status(status);return 1
    for name,commands in {
        'figures_and_shap':[['regenerate_figures.py'],['create_additional_thesis_figures.py']],
        'validation':[ ['validate_corrected_run.py'] ],
    }.items():
        launch(name,commands)
        while name in running:
            process,handle,sequence,index=running[name]
            code=process.poll()
            if code is None:time.sleep(3);continue
            handle.close();del running[name]
            if code==0 and index+1<len(sequence):launch(name,sequence,index+1)
            else:
                status['stages'][name].update(status='complete' if code==0 else 'failed',exit_code=code,finished_at=now());write_status(status)
        if status['stages'][name]['status']!='complete':
            status['status']='failed';write_status(status);return 1
    status.update(status='complete',finished_at=now());write_status(status)
    print('Corrected-data training, evaluation, learning curves, pruning and SHAP completed.',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
