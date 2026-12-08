"""接续同一次训练任务，核验并生成待逐页检查的报告；不覆盖正式交付文件。"""
from pathlib import Path
import argparse,datetime,json,os,subprocess,time

ROOT=Path(__file__).resolve().parent.parent
ap=argparse.ArgumentParser();ap.add_argument('run');ap.add_argument('--wait',action='store_true')
ap.add_argument('--doc-python',required=True);ap.add_argument('--node',required=True)
ap.add_argument('--renderer',required=True);ap.add_argument('--fontconfig')
ap.add_argument('--renderer-bin',required=True);a=ap.parse_args()
run=Path(a.run).resolve();dest=run/'report_candidate';dest.mkdir(exist_ok=True)
status_file=dest/'preparation_status.json';log_file=dest/'preparation.log'
def state(status,stage,**extra):
 data=dict(status=status,stage=stage,updated_at=datetime.datetime.now().astimezone().isoformat(),**extra)
 tmp=status_file.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(status_file)
 print(status,stage,flush=True)

state('waiting_for_training','training')
while True:
 try:s=json.loads((run/'run_status.json').read_text())
 except json.JSONDecodeError:time.sleep(2);continue
 if s['status'] in ('completed','completed_resumed'):break
 if s['status']!='running' or not a.wait:
  state('failed','training',reason='Full training pipeline is not complete');raise SystemExit(1)
 try:os.kill(s.get('runner_pid',s['pid']),0)
 except ProcessLookupError:
  state('failed','training',reason='Training process is absent; saved running status is stale');raise SystemExit(1)
 time.sleep(15)

ml=str(ROOT/'.venv/bin/python');doc=dest/'实验报告_2023150001_李文俊.docx';web=dest/'说明文档.html'
env=dict(os.environ,NLP_OUTPUT_DIR=str(run));render_env=dict(env,PATH=a.renderer_bin+':/usr/bin:/bin')
if a.fontconfig:render_env['FONTCONFIG_FILE']=a.fontconfig
steps=[
 ('validate_run',[ml,'tools/validate_run.py',str(run)]),
 ('manual_cases',[ml,'tools/materialize_manual_cases.py',str(run)]),
 ('eda_figures',[ml,'tools/report_plots.py',str(run)]),
 ('result_figures',[ml,'tools/report_result_plots.py',str(run)]),
 ('evidence_text',[ml,'tools/evidence_summary.py',str(run)]),
 ('evidence_images',[a.node,'tools/render_evidence.cjs',str(run)]),
 ('docx',[a.doc_python,'report/build_lab_report.py','--run',str(run),'--output',str(doc)]),
 ('document_content',[a.doc_python,'tools/verify_report.py',str(doc),'--run',str(run)]),
 ('html',[a.doc_python,'report/export_walkthrough.py',str(doc),str(web),'--run',str(run)]),
 ('html_checks',[a.node,'tools/verify_walkthrough.cjs',str(web),str(doc),str(dest/'html_qa')]),
 ('render',[a.doc_python,a.renderer,str(doc),'--output_dir',str(dest/'rendered'),'--emit_pdf']),
]
try:
 with log_file.open('a') as log:
  for stage,command in steps:
   state('preparing',stage);log.write('\nSTAGE '+stage+'\n');log.flush()
   if stage=='evidence_text':
    with (run/'evidence_summary.txt').open('w') as output:
     subprocess.run(command,cwd=ROOT,env=env,stdout=output,stderr=log,check=True)
   else:
    subprocess.run(command,cwd=ROOT,env=render_env if stage=='render' else env,stdout=log,stderr=subprocess.STDOUT,check=True)
except Exception as e:
 state('failed',stage,error=str(e));raise
state('ready_for_visual_review','render',docx=str(doc),html=str(web),render_dir=str(dest/'rendered'),
      pages=len(list((dest/'rendered').glob('page-*.png'))),formal_deliverables_overwritten=False)
