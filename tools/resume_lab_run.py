"""Resume a verified interrupted lab run; record interruption rather than claiming a clean uninterrupted finish."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parent.parent
ap=argparse.ArgumentParser();ap.add_argument('run');a=ap.parse_args()
out=Path(a.run).resolve();status_file=out/'run_status.json'
lock=(out/'resume.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
now=lambda:datetime.datetime.now().astimezone().isoformat()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
status=json.loads(status_file.read_text())
if status['status'] in ('completed','completed_resumed'):raise SystemExit('Already completed; validate instead')
changed=[n for n,h in status['source_sha256'].items() if digest(ROOT/n)!=h]
if changed:raise SystemExit('Refusing changed original source: '+str(changed))
freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
if set(freeze.splitlines())!=set((out/'environment_freeze.txt').read_text().splitlines()):
    raise SystemExit('Refusing changed ML environment')
archive=out/'initial_attempt_status.json'
if not archive.exists():save(archive,status)
env=dict(os.environ,NLP_OUTPUT_DIR=str(out),PYTHONHASHSEED='42',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false')
subprocess.run([sys.executable,'tools/validate_run.py',str(out),'--partial'],cwd=ROOT,env=env,check=True)
record_path=out/'resume_execution.json'
if record_path.exists():record=json.loads(record_path.read_text())
else:
    preserved=list((out/'metrics').glob('metrics_*_test.json'))+list((out/'predictions').glob('predictions_*.csv'))
    preserved += [out/'cache/bert_improved_qevasion.pt',*list((out/'metrics').glob('multiseed_*.json'))]
    record=dict(interruption_detected_at=now(),initial_exit_code=None,interruption_cause='unknown',
                preserved_artifacts_sha256={str(p.relative_to(out)):digest(p) for p in preserved},stages=[])
record.setdefault('attempts',[]).append(dict(started_at=now(),pid=os.getpid()))
save(record_path,record)
status.update(status='running',runner_pid=os.getpid(),execution_mode='interrupted_then_resumed',
              resumed_at=now(),initial_attempt_completed=False)
child=None
def on_signal(number,frame):
    if child is not None and child.poll() is None:child.terminate()
    raise RuntimeError('Resume supervisor interrupted by signal '+str(number))
for s in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP]:signal.signal(s,on_signal)
stages=[(n,[sys.executable,'tools/observe_lab_stage.py','--stage',n,'tools/resume_lab_stage.py',n]) for n in ['bert_abl_cw','bert_abl_ht','bert_abl_aux']]
stages.append(('finetune_summary',[sys.executable,'tools/resume_lab_stage.py','finetune_summary']))
stages += [(n,[sys.executable,'src/'+filename]) for n,filename in [('transfer','transfer.py'),('error_analysis','error_analysis.py'),('summarize','summarize.py')]]
stages=[(n,[sys.executable,'tools/observe_lab_stage.py','--stage',n,*command[1:]] if n=='transfer' else command) for n,command in stages]
start=time.monotonic()
try:
    with (out/'resume_run.log').open('a') as log:
        for stage,command in stages:
            if stage.startswith('bert_abl_') and (out/'metrics'/f'metrics_{stage}_test.json').exists() and (out/'predictions'/f'predictions_{stage}.csv').exists():
                if not any(s['stage']==stage and s['exit_code']==0 for s in record['stages']):
                    record['stages'].append(dict(stage=stage,exit_code=0,reused_verified_artifact=True))
                continue
            log.write('\n'+now()+' STAGE '+stage+'\n');log.flush()
            item=dict(stage=stage,command=command,started_at=now());child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            status.update(stage=stage,pid=child.pid)
            while child.poll() is None:
                status['heartbeat_at']=now();save(status_file,status);time.sleep(10)
            item.update(finished_at=now(),exit_code=child.returncode);record['stages'].append(item);save(record_path,record)
            if child.returncode:raise RuntimeError(stage+' failed: '+str(child.returncode))
    changed=[n for n,h in status['source_sha256'].items() if digest(ROOT/n)!=h]
    if changed:raise RuntimeError('Original source changed during resume: '+str(changed))
    status.update(status='completed_resumed',exit_code=0,finished_at=now(),source_changed_during_run=[],
                  elapsed_seconds=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(status['started_at'])).total_seconds(),
                  resumed_active_seconds=round(time.monotonic()-start,1))
    save(status_file,status)
    subprocess.run([sys.executable,'tools/validate_run.py',str(out)],cwd=ROOT,env=env,check=True)
except BaseException as e:
    status.update(status='failed',error=str(e),failed_at=now());save(status_file,status);raise
finally:
    record['attempts'][-1].update(finished_at=now(),status=status['status']);save(record_path,record)
print('Experimental stages completed after resuming. Final document visual review remains required.',flush=True)
