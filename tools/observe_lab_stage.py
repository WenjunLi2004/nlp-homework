"""Observe original DataLoader batches without changing data, RNG, or training settings."""
from pathlib import Path
import argparse
import datetime
import faulthandler
import json
import os
import runpy
import signal
import sys
import time
import weakref

import torch
from torch.utils.data import DataLoader, RandomSampler


def install_observer(output, stage):
    original = DataLoader.__iter__
    passes = weakref.WeakKeyDictionary()

    def observed(loader):
        passes[loader] = passes.get(loader, 0) + 1
        phase = 'train' if isinstance(loader.sampler, RandomSampler) else 'evaluation'
        start = time.monotonic()

        def update(completed):
            data = dict(stage=stage, phase=phase, pass_number=passes[loader],
                        dataset_rows=len(loader.dataset), batches_completed=completed,
                        batches_total=len(loader), elapsed_seconds=round(time.monotonic()-start, 1),
                        pid=os.getpid(), updated_at=datetime.datetime.now().astimezone().isoformat())
            tmp = output.with_suffix('.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            tmp.replace(output)
            if completed == 0 or completed % 40 == 0 or completed == len(loader):
                print('BATCH_PROGRESS ' + json.dumps(data), flush=True)

        update(0)
        for completed, batch in enumerate(original(loader), 1):
            yield batch
            if completed % 10 == 0 or completed == len(loader):
                update(completed)

    DataLoader.__iter__ = observed
    return original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True)
    parser.add_argument('script')
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    out = Path(os.environ['NLP_OUTPUT_DIR'])
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    install_observer(out/'stage_progress.json', args.stage)
    sys.argv = [args.script, *args.script_args]
    runpy.run_path(args.script, run_name='__main__')


if __name__ == '__main__':
    main()
