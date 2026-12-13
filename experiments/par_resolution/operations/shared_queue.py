"""Resource-only supervisor around the frozen evaluator. Does not train models."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path

PROJECT=Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
RELEASE=PROJECT/'experiments/releases/par_resolution_v5/repo'
REPORTS=PROJECT/'experiments/par_resolution/reports/release_v5'
OUT=PROJECT/'experiments/par_resolution/outputs/release_v5'
MANIFEST=PROJECT/'data/robustness/par_resolution_v1/manifests/index.json'
sys.path.insert(0,str(RELEASE))
from experiments.par_resolution.core import atomic_json,sha
from experiments.par_resolution.gate import validate

def resources(gpu):
    try:
        row=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
        return tuple(map(int,row.split(',')))
    except (OSError,ValueError,subprocess.SubprocessError):return 0,100

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[0,1],required=True);p.add_argument('--minimum-free-mib',type=int,default=6656);a=p.parse_args()
    gpu=a.gpu;status=OUT/f'shared_worker{gpu}.json';registry=REPORTS/'checkpoint_registry.json';gate=OUT/'test_gate.json'
    entries=json.loads(registry.read_text())['models'];child=None;deadline=time.monotonic()+72*3600
    validate(gate,registry,MANIFEST)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
    def state(name,**kwargs):atomic_json(status,dict(state=name,gpu=gpu,pid=os.getpid(),timestamp=time.time(),**kwargs))
    def stop(signum,frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        state('stopped');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def run(args,log):
        nonlocal child
        # Allocator cap is process-local; context overhead is outside this cap.
        wrapper="import sys,runpy,torch;torch.cuda.set_per_process_memory_fraction((4*1024**3)/torch.cuda.get_device_properties(0).total_memory,0);sys.argv=['evaluate',*sys.argv[1:]];runpy.run_module('experiments.par_resolution.evaluate',run_name='__main__')"
        with log.open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-c',wrapper,*args],cwd=RELEASE,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            code=child.wait()
        if code:raise RuntimeError(f'Evaluation exited {code}; inspect {log}. No automatic retry.')
    def done(entry):return (OUT/'results'/entry['id']/'test_complete.json').is_file()
    try:
        while not all(done(e) for e in entries):
            if time.monotonic()>deadline:state('wait_timeout');return
            free,util=resources(gpu);state('waiting_for_capacity',free_mib=free,utilization=util,minimum_free_mib=a.minimum_free_mib)
            if free>=a.minimum_free_mib and util<=90:
                with (Path('/tmp')/f'eopar-{os.getuid()}-gpu{gpu}.lock').open('a') as gpu_lock:
                    try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:time.sleep(20);continue
                    time.sleep(5)
                    if resources(gpu)[0]<a.minimum_free_mib:continue
                    for entry in entries:
                        if done(entry):continue
                        with (OUT/f'.shared_model_{entry["id"]}.lock').open('a') as model_lock:
                            try:fcntl.flock(model_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            except BlockingIOError:continue
                            if done(entry):continue
                            validate(gate,registry,MANIFEST)
                            state('evaluation_running',model=entry['id'],allocator_cap_gib=4,mode='shared_gpu_evaluation')
                            for split,dest in [('val',OUT/'full_validation'/entry['id']),('test',OUT/'results'/entry['id'])]:
                                args=['--registry',str(registry),'--model-id',entry['id'],'--degradation-manifest',str(MANIFEST),'--split',split,'--output',str(dest),'--batch-size','8','--workers','2']
                                if split=='test':args+=['--test-gate',str(gate)]
                                run(args,OUT/f'{entry["id"]}_{split}_shared_gpu{gpu}.log')
                            break
            time.sleep(20)
        state('analysis_running')
        with (OUT/'.analysis.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (OUT/f'analysis_shared_gpu{gpu}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m','experiments.par_resolution.analyze','--results',str(OUT/'results'),'--output',str(OUT/'analysis')],cwd=RELEASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        state('complete',models=[e['id'] for e in entries])
    except Exception as exc:state('failed',error=repr(exc));raise

if __name__=='__main__':main()
