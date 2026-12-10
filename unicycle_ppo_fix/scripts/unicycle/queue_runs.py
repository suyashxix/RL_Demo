"""Run a list of train.py jobs with bounded parallelism (each job logs to <out>/log.txt).

  python scripts/unicycle/queue_runs.py jobs.json --workers 6
jobs.json: [{"out": "unicycle_runs/A_s1", "args": ["--variant", "corrected", ...]}, ...]
A job is skipped if <out>/done.json exists. A job may name "after": [out dirs] that must finish first
(their checkpoints/best_val.pt is substituted for the token {best:<dir>} in args).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    lock = threading.Lock()
    pending = list(jobs)
    running = {}

    def ready(job):
        return all(os.path.exists(os.path.join(ROOT, d, 'done.json')) for d in job.get('after', []))

    def subst(args):
        out = []
        for x in args:
            if x.startswith('{best:'):
                d = x[len('{best:'):-1]
                x = os.path.join(d, 'checkpoints', 'best_val.pt')
            out.append(x)
        return out

    while pending or running:
        for out, proc in list(running.items()):
            if proc.poll() is not None:
                print(time.strftime('%H:%M:%S'), 'finished', out, 'rc', proc.returncode, flush=True)
                del running[out]
        launchable = [j for j in pending if ready(j)]
        if not launchable and not running and pending:
            # dependencies may be produced by another queue: wait for them instead of giving up
            missing = [d for j in pending for d in j.get('after', [])
                       if not os.path.exists(os.path.join(ROOT, d, 'progress.csv'))]
            if missing:
                print('blocked jobs (dependency never started):', [j['out'] for j in pending], flush=True)
                break
        while launchable and len(running) < a.workers:
            job = launchable.pop(0)
            pending.remove(job)
            if os.path.exists(os.path.join(ROOT, job['out'], 'done.json')):
                continue
            os.makedirs(os.path.join(ROOT, job['out']), exist_ok=True)
            log = open(os.path.join(ROOT, job['out'], 'log.txt'), 'w')
            cmd = [sys.executable, os.path.join(HERE, 'train.py'), '--out', job['out']] + subst(job['args'])
            running[job['out']] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(time.strftime('%H:%M:%S'), 'started', job['out'], ' '.join(cmd[2:]), flush=True)
        time.sleep(5)


if __name__ == '__main__':
    main()
