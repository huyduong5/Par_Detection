"""User-authorized shared GPU execution; never changes model/data/objective code."""
import argparse,fcntl,hashlib,json,math,os,signal,subprocess,sys,time
from pathlib import Path

PROJECT=Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
PYTHON='/mnt/data8tb/huydq/miniconda3/envs/pedestrian-par/bin/python'
WRAPPER="import sys,runpy,torch;cap=float(sys.argv[1]);module=sys.argv[2];sys.argv=[module,*sys.argv[3:]];torch.cuda.set_per_process_memory_fraction(cap*1024**3/torch.cuda.get_device_properties(0).total_memory,0);runpy.run_module(module,run_name='__main__')"


def capacity(free_mib,cap_gib):
    if isinstance(cap_gib,bool) or not isinstance(cap_gib,(int,float)) or not math.isfinite(cap_gib) or not 0<cap_gib<=12:raise ValueError('Invalid PAR allocator cap')
    return free_mib>=int(cap_gib*1024)+4096


def pressure_count(previous,free_mib):
    return previous+1 if free_mib is None or free_mib<2048 else 0


def resources(gpu):
    text=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    fields=[int(x.strip()) for x in text.split(',')]
    if len(fields)!=2 or fields[0]<0 or not 0<=fields[1]<=100:raise ValueError('Invalid GPU resource response')
    return fields[0],fields[1]


def terminate(child):
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)



def augmentation_budget(root):
    scores={}
    for mode in ('clean','mixed'):
        folder=Path(root)/mode/'results';complete=json.loads((folder/'complete.json').read_text())
        if complete.get('state')!='COMPLETE' or complete['evidence']['mode']!=mode or complete['evidence']['split']!='val':raise ValueError('Wrong paired validation marker')
        scores[mode]={}
        for tag in ('clean','x2','x4','x8'):
            path=folder/f'val_{tag}.json'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=complete['results'][tag]:raise ValueError('Validation score checksum mismatch')
            value=float(json.loads(path.read_text())['par']['mA'])
            if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid validation mA')
            scores[mode][tag]=value
    gain=100*sum(scores['mixed'][tag]-scores['clean'][tag] for tag in ('x2','x4','x8'))/3
    return dict(eligible=gain>=1.,mean_degradation_gain_pp=gain,clean_drop_pp=100*(scores['clean']['clean']-scores['mixed']['clean']),scores=scores,role='equal-budget augmentation baseline, not selected EOPAR method',not_method_promotion=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--gpu',type=int,choices=[1],required=True);a=p.parse_args()
    mode='clean' if a.gpu==0 else 'mixed';child=None;current_stage=None;deadline=time.monotonic()+24*3600
    root=PROJECT/'experiments/par_shared/outputs/v3';root.mkdir(parents=True,exist_ok=True);status=root/f'gpu{a.gpu}_worker.json'
    eval_out=PROJECT/f'experiments/par_quality_eval/outputs/v2/{mode}'
    cont_out=PROJECT/'experiments/par_quality_continue/outputs/v2_mixed'
    def record(state,**kw):
        data=dict(state=state,gpu=a.gpu,mode=mode,pid=os.getpid(),stage=current_stage,timestamp=time.time(),shared_execution=True,**kw);atomic_json(status,data)
        target=eval_out/'worker_status.json' if current_stage=='validation' else cont_out/'worker_status.json' if current_stage in ('resume_smoke','train') else None
        if target:atomic_json(target,data)
    def stop(sig,frame):terminate(child);record('STOPPED');raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def wait_capacity(cap):
        while True:
            try:
                free,util=resources(a.gpu)
                record('WAITING_FOR_SHARED_CAPACITY',free_mib=free,utilization=util,allocator_cap_gib=cap,minimum_free_mib=int(cap*1024)+4096)
                if capacity(free,cap):
                    time.sleep(5)
                    free,util=resources(a.gpu)
                    if capacity(free,cap):return free
            except (OSError,ValueError,subprocess.SubprocessError) as e:record('WAITING_FOR_GPU_QUERY',error=repr(e))
            if time.monotonic()>deadline:raise TimeoutError('Shared capacity wait exceeded 24 hours')
            time.sleep(20)
    def run_stage(name,module,release,args,cap):
        nonlocal child,current_stage
        current_stage=name;free=wait_capacity(cap)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        command=[PYTHON,'-u','-c',WRAPPER,str(cap),module,*map(str,args)]
        atomic_json(root/f'gpu{a.gpu}_{name}_launch.json',dict(command=command,release=str(release),gpu=a.gpu,allocator_cap_gib=cap,free_before_mib=free,minimum_global_free_mib=2048,pressure_samples_before_stop=3,wrapper_sha256=hashlib.sha256(WRAPPER.encode()).hexdigest(),supervisor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),note='Allocator cap excludes CUDA context/non-PyTorch workspaces; device-wide free memory is monitored. No training batch/config changes.'))
        with (root/f'gpu{a.gpu}_{name}.log').open('w') as log:
            child=subprocess.Popen(command,cwd=release,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            low=0
            while child.poll() is None:
                try:available,util=resources(a.gpu);error=None
                except (OSError,ValueError,subprocess.SubprocessError) as e:available=None;util=None;error=repr(e)
                low=pressure_count(low,available)
                record('RUNNING_'+name.upper(),child_pid=child.pid,free_mib=available,utilization=util,allocator_cap_gib=cap,pressure_samples=low,query_error=error)
                if low>=3:
                    terminate(child);raise RuntimeError('Stopped own PAR child after persistent low/unknown global VRAM; checkpoints retained; no retry')
                time.sleep(10)
            code=child.wait()
        if code:raise RuntimeError(f'{name} exited {code}; inspect log. No automatic retry.')
        record('COMPLETE',completed_stage=name,allocator_cap_gib=cap)
    try:
        current_stage='validation_gate'
        paired_root=PROJECT/'experiments/par_quality_eval/outputs/v2'
        while not all((paired_root/m/'results/complete.json').exists() for m in ('clean','mixed')):
            record('WAITING_FOR_PAIRED_VALIDATION')
            if time.monotonic()>deadline:raise TimeoutError('Paired validation wait timeout')
            time.sleep(20)
        decision=augmentation_budget(paired_root);atomic_json(root/'augmentation_budget.json',decision)
        if not decision['eligible']:record('SKIPPED_NO_DEGRADATION_GAIN',decision=decision);return
        with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    record('WAITING_FOR_PAR_LOCK')
                    if time.monotonic()>deadline:raise TimeoutError('PAR GPU lock timeout')
                    time.sleep(20)
            if a.gpu==1:
                continuation_release=PROJECT/'experiments/releases/par_quality_continue_v2/repo'
                common=['--mode','mixed','--pilot',PROJECT/'experiments/par_quality_train/outputs/v1/mixed_pilot','--cpu-report',PROJECT/'experiments/par_quality_continue/reports/v2_mixed/cpu.json','--validation-complete',eval_out/'results/complete.json']
                run_stage('resume_smoke','experiments.par_quality_continue.run',continuation_release,[*common,'--output',cont_out/'resume_smoke','--action','smoke'],8)
                train_args=[*common,'--output',cont_out/'mixed_epoch06_30','--action','train']
                if (cont_out/'mixed_epoch06_30/latest.pth').exists():train_args+=['--resume']
                run_stage('train','experiments.par_quality_continue.run',continuation_release,train_args,8)
            record('COMPLETE',all_stages_complete=True)
    except TimeoutError as e:record('WAIT_TIMEOUT',error=str(e))
    except Exception as e:terminate(child);record('FAILED',error=repr(e));raise


if __name__=='__main__':main()
