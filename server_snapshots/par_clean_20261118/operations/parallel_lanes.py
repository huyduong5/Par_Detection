"""Prioritize both datasets at seed 42 while preserving running PA-100K children."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import time

from experiments.par_resolution.core import atomic_json, sha
from report_priority import report

ROOT = Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
OUT = ROOT/'experiments/par_clean_benchmark/outputs/v1'
DATA = Path('/mnt/data8tb/huydq/datasets/par_clean')
MODELS = ('C3', 'C3_MS')


def status(state, **fields):
    atomic_json(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),**fields))


def pinned(dataset, model, seed, action, gpu, batch=16, stop=30):
    folder = OUT/dataset/(f'smoke_{model}_b{batch}' if action=='smoke' else f'{model}_s{seed}')
    folder.mkdir(parents=True,exist_ok=True)
    marker = folder/('test.json' if action=='test' else 'smoke.json' if action=='smoke' else 'status.json')
    if marker.exists():
        evidence = json.loads(marker.read_text())
        if action=='test' and evidence.get('state')=='COMPLETE':
            if sha(folder/'test.npz')!=evidence['predictions_sha256'] or sha(folder/'best.pth')!=evidence['checkpoint_sha256']:
                raise ValueError(f'Existing test artifacts changed: {folder}')
            return
        if action=='train' and evidence.get('completed_epochs',0)>=stop:
            return
        if action=='smoke' and evidence.get('state')=='PASS':
            return
    deadline = time.monotonic()+86400
    lock_path = Path(f'/tmp/eopar-{os.getuid()}-gpu{gpu}.lock')
    while time.monotonic()<deadline:
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                memory,util = map(int,subprocess.check_output(
                    ['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu',
                     '--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(','))
                shared = True
                if (shared and memory >= 12000) or (memory >= 20000 and util <= 10):
                    gate = OUT/dataset/f'smoke_{model}_b{batch}/smoke.json'
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CC='/usr/bin/gcc-12',
                               CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                    command = [sys.executable,'-u','-m','experiments.par_clean_benchmark.train',
                               '--manifest',str(DATA/dataset/'manifest.json'),'--variant',model,
                               '--action',action,'--output',str(folder),'--seed',str(seed),
                               '--batch',str(batch),'--gate',str(gate),'--stop-after',str(stop)]
                    if shared:
                        wrapper = (
                            "import sys,runpy,torch;"
                            "torch.cuda.set_per_process_memory_fraction(.34,0);"
                            "sys.argv=sys.argv[1:];"
                            "runpy.run_module('experiments.par_clean_benchmark.train',run_name='__main__')"
                        )
                        command = [sys.executable,'-u','-c',wrapper,'train',*command[4:]]
                    atomic_json(folder/'worker.json',dict(state='RUNNING',gpu=gpu,action=action,
                                                         allocator_fraction=.34 if shared else None))
                    with (folder/f'{action}.log').open('a') as log:
                        result = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                    atomic_json(folder/'worker.json',dict(state='COMPLETE' if result.returncode==0 else 'FAILED',
                                                         gpu=gpu,action=action,returncode=result.returncode))
                    if result.returncode:
                        raise RuntimeError(f'{folder}/{action}.log')
                    return
        time.sleep(20)
    raise TimeoutError(f'GPU {gpu} not available')


def lane(model, gpu, existing_pid):
    while existing_pid:
        try:
            stat = Path(f'/proc/{existing_pid}/stat').read_text().split(') ',1)[1]
        except FileNotFoundError:
            break
        if stat.startswith('Z '):
            break
        time.sleep(10)
    tasks = [('peta',44,'train'),('peta',44,'test')]
    tasks += [('pa100k',seed,action) for seed in (43,44) for action in ('train','test')]
    for dataset,seed,action in tasks:
        atomic_json(OUT/f'gpu{gpu}_priority.json',
                    dict(state=action.upper(),dataset=dataset,seed=seed,model=model))
        pinned(dataset,model,seed,action,gpu)
    atomic_json(OUT/f'gpu{gpu}_priority.json',dict(state='COMPLETE',model=model))


def main(existing_pid):
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        status('PARALLEL_LANES')
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(lane,model,gpu,existing_pid if gpu==1 else 0)
                        for gpu,model in enumerate(MODELS)]
                while any(not f.done() for f in jobs):
                    time.sleep(30)
                    if all((OUT/'peta'/f'{m}_s44/test.json').exists() for m in MODELS):
                        if not (OUT/'peta_seed44_report_complete.json').exists():
                            report(OUT)
                            atomic_json(OUT/'peta_seed44_report_complete.json',dict(state='COMPLETE'))
                for future in jobs:
                    future.result()
            report(OUT)
            status('COMPLETE')
        except Exception as exc:
            status('FAILED',error=repr(exc))
            raise


if __name__=='__main__':
    main(int(sys.argv[1]))
