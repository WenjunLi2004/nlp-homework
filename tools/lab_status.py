"""Read live lab status, treating an absent process or stale heartbeat as interrupted."""
from pathlib import Path
import argparse,datetime,json,os
ap=argparse.ArgumentParser();ap.add_argument('run');a=ap.parse_args();r=Path(a.run).resolve()
s=json.loads((r/'run_status.json').read_text());effective=s['status']
if effective=='running':
    try:os.kill(s.get('runner_pid',s['pid']),0)
    except ProcessLookupError:effective='interrupted_process_absent'
    if effective=='running' and s.get('heartbeat_at'):
        age=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(s['heartbeat_at'])).total_seconds()
        if age>120:effective='running_status_stale'
p=r/'report_candidate/preparation_status.json'
report=json.loads(p.read_text()) if p.exists() else {'status':'not_started'}
visual_path=r/'metrics/report_visual_verification.json'
if visual_path.exists():
    visual=json.loads(visual_path.read_text())
    report['visual_review_passed']=visual.get('passed',False)
    report['reviewed_docx_sha256']=visual.get('docx_sha256')
delivery_path=r/'delivery_manifest.json'
if delivery_path.exists():
    delivery=json.loads(delivery_path.read_text())
    report.update(status='delivered_locally',delivered_at=delivery['delivered_at'],
                  cloud_delivery_verified=delivery['cloud_delivery_verified'],
                  course_platform_submitted=delivery['course_platform_submitted'])
progress_path=r/'stage_progress.json'
progress=json.loads(progress_path.read_text()) if progress_path.exists() else None
if progress:
    progress['matches_current_child']=progress.get('pid')==s.get('pid')
    progress['seconds_since_update']=round((datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(progress['updated_at'])).total_seconds(),1)
print(json.dumps(dict(effective_status=effective,saved_status=s['status'],stage=s.get('stage'),
    completed_model_files=len(list((r/'metrics').glob('metrics_*_test.json'))),expected_models=16,
    heartbeat_at=s.get('heartbeat_at'),batch_progress=progress,report=report),ensure_ascii=False,indent=2))
