"""Run once on a GPU with sufficient headroom, preserving condition-level output."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from .core import MODES, atomic_json, load_json, sha


def run(project, output):
    status_path = output/'worker_status.json'

    def status(state, **details):
        atomic_json(status_path, dict(state=state, pid=os.getpid(), **details))

    index = project/'data/robustness/par_resolution_v1/manifests/index.json'
    with (output/'queue.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock = load_json(output/'manifests/checkpoint_manifest.json')
            actual = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
            if actual != lock['source_hashes']:
                raise ValueError('Source changed after checkpoint lock')
            deadline = time.monotonic()+48*3600
            for stage in ('smoke', 'test'):
                for mode in MODES:
                    while True:
                        if time.monotonic() > deadline:
                            raise TimeoutError('48 hour GPU admission window elapsed')
                        gpus = subprocess.check_output(
                            ['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                             '--format=csv,noheader,nounits'], text=True, timeout=10)
                        selected = None
                        for row in gpus.splitlines():
                            gpu, free, util = map(int, row.split(','))
                            if free < 12000 or util > 20:
                                continue
                            candidate = Path(f'/tmp/eopar-{os.getuid()}-gpu{gpu}.lock').open('a')
                            try:
                                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            except BlockingIOError:
                                candidate.close()
                                continue
                            selected = candidate
                            break
                        if selected is not None:
                            break
                        status('WAITING_GPU', stage=stage, mode=mode, gpu_samples=gpus.strip())
                        time.sleep(60)
                    with selected:
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CC='/usr/bin/gcc-12',
                                   CXX='/usr/bin/g++-12', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                        wrapper = ("import sys,runpy,torch;"
                                   "torch.cuda.set_per_process_memory_fraction(.34,0);"
                                   "runpy.run_module('experiments.par_publication_report.infer',run_name='__main__')")
                        train = project/f'experiments/par_quality_recovery/outputs/v1/{mode}/train'
                        command = [sys.executable,'-u','-c',wrapper,'--index',str(index),
                                   '--train',str(train),'--output',str(output),'--stage',stage,'--mode',mode]
                        with (output/f'{stage}_{mode}.log').open('a') as log:
                            status('RUNNING', stage=stage, mode=mode, gpu=gpu)
                            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            status('BUILDING_REPORT')
            subprocess.run([sys.executable,'-m','experiments.par_publication_report.report',
                            '--output',str(output),'--index',str(index),'--final'],check=True)
            status('COMPLETE')
        except Exception as exc:
            status('FAILED', error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(args.project,args.output)
