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
from experiments.par_clean_benchmark.report import report
from experiments.par_clean_benchmark.queue import job

ROOT = Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
OUT = ROOT/'experiments/par_clean_benchmark/outputs/v1'
DATA = Path('/mnt/data8tb/huydq/datasets/par_clean')
MODELS = ('C3', 'C3_MS')


def status(state, **fields):
    atomic_json(OUT/'queue_status.json',dict(state=state,pid=os.getpid(),**fields))


def wait_training(run, pid):
    while Path(f'/proc/{pid}').exists():
        proc = Path(f'/proc/{pid}/stat')
        try:
            if proc.read_text().split(') ',1)[1].startswith('Z '):
                break
        except FileNotFoundError:
            break
        time.sleep(20)
    return (run/'status.json').exists() and json.loads((run/'status.json').read_text())['state']=='TRAIN_COMPLETE'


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
                shared = gpu == 1 and seed == 42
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


def pa_then_peta(model, gpu, child):
    run = OUT/'pa100k'/f'{model}_s42'
    if not wait_training(run,child):
        pinned('pa100k',model,42,'train',gpu)
    atomic_json(OUT/f'gpu{gpu}_priority.json',dict(dataset='pa100k',model=model,seed=42,state='TEST'))
    pinned('pa100k',model,42,'test',gpu)
    atomic_json(OUT/f'gpu{gpu}_priority.json',dict(dataset='peta',model=model,seed=42,state='SMOKE'))
    pinned('peta',model,42,'smoke',gpu)
    atomic_json(OUT/f'gpu{gpu}_priority.json',dict(dataset='peta',model=model,seed=42,state='TRAIN'))
    pinned('peta',model,42,'train',gpu,stop=1)
    pinned('peta',model,42,'train',gpu)
    pinned('peta',model,42,'test',gpu)


def main(children):
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        status('PRIORITY_SEED_42',order='PA-100K test then PETA per GPU; seeds 43/44 last',children=children)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(pa_then_peta,model,gpu,children[gpu])
                           for gpu,model in enumerate(MODELS)]
                for future in futures:
                    future.result()
                report(OUT)
                for seed in (43,44):
                    for dataset in ('pa100k','peta'):
                        manifest = DATA/dataset/'manifest.json'
                        for action in ('train','test'):
                            status('TRAIN' if action=='train' else 'TEST',dataset=dataset,seed=seed)
                            jobs = [pool.submit(job,OUT,manifest,model,seed,action,16) for model in MODELS]
                            for future in jobs:
                                code,log = future.result()
                                if code:
                                    raise RuntimeError(str(log))
                        report(OUT)
            status('COMPLETE')
        except Exception as exc:
            status('FAILED',error=repr(exc))
            raise


if __name__=='__main__':
    main([int(value) for value in sys.argv[1:]])
