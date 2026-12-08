"""新解释器、空实验输出目录完整运行；保留预训练下载缓存，不复用实验缓存。"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent

def now():
    return datetime.datetime.now().astimezone().isoformat()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    out = Path(args.output).expanduser().resolve()
    if out.exists():
        raise SystemExit('Refusing existing output directory: ' + str(out))
    out.mkdir(parents=True)
    env = dict(os.environ, NLP_OUTPUT_DIR=str(out), PYTHONHASHSEED='42',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    env.pop('LIGHT', None)
    source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((ROOT/'src').glob('*.py'))}
    source.update({n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                   for n in ('run_all.sh', 'requirements.txt')})
    status = dict(started_at=now(), status='running', output=str(out),
                  command=['bash', 'run_all.sh'], executable=sys.executable,
                  clean_experiment_cache=True, pretrained_download_cache_reused=True,
                  source_sha256=source)
    def save():
        (out/'run_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
    save()
    (out/'environment_freeze.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    t = time.monotonic()
    with (out/'full_run.log').open('w') as log:
        proc = subprocess.Popen(['bash', 'run_all.sh'], cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        status['pid'] = proc.pid
        save()
        rc = proc.wait()
    status.update(status='completed' if rc == 0 else 'failed', exit_code=rc,
                  finished_at=now(), elapsed_seconds=round(time.monotonic()-t, 1))
    status['source_changed_during_run'] = [n for n,h in source.items()
        if hashlib.sha256((ROOT/n).read_bytes()).hexdigest() != h]
    save()
    print(json.dumps(status, ensure_ascii=False, indent=2))
    raise SystemExit(rc)

if __name__ == '__main__':
    main()
