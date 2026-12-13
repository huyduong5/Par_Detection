import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from eopar.train.runtime import ROOT,write_json
from eopar.scripts.queue import idle
from experiments.par_quality_continue.run import identity

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[0,1],default=0);p.add_argument('--pilot',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-report',type=Path,required=True);p.add_argument('--validation-complete',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);status=a.output/'worker_status.json';child=None;deadline=time.monotonic()+24*3600
 def record(state,**kw):write_json(status,dict(state=state,pid=os.getpid(),gpu=a.gpu,maximum_epochs=30,additional_epochs=25,**kw))
 def stop(sig,frame):
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  record('STOPPED');raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def verify():
  cpu=json.loads(a.cpu_report.read_text())
  if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Missing/stale continuation CPU evidence')
 def wait_idle():
  while True:
   record('WAITING_FOR_IDLE_GPU')
   if idle(a.gpu,18000):
    time.sleep(5)
    if idle(a.gpu,18000):return
   if time.monotonic()>deadline:raise TimeoutError('GPU wait timeout')
   time.sleep(30)
 try:
  verify()
  while not a.validation_complete.exists():
   upstream=a.validation_complete.parent.parent/'worker_status.json'
   if upstream.exists() and json.loads(upstream.read_text()).get('state') in ('FAILED','WAIT_TIMEOUT','STOPPED'):raise ValueError('Upstream clean validation failed/stopped/timed out')
   record('WAITING_FOR_VALIDATION_GATE')
   if time.monotonic()>deadline:raise TimeoutError('Validation gate wait timeout')
   time.sleep(30)
  with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
   while True:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:
     record('WAITING_FOR_LOCK')
     if time.monotonic()>deadline:raise TimeoutError('GPU lock timeout')
     time.sleep(30)
   for action,directory in [('smoke','resume_smoke'),('train','clean_epoch06_30')]:
    wait_idle();verify();env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (a.output/(action+'.log')).open('w') as log:
     child=subprocess.Popen([sys.executable,'-u','-m','experiments.par_quality_continue.run','--pilot',a.pilot,'--output',str(a.output/directory),'--cpu-report',str(a.cpu_report),'--validation-complete',str(a.validation_complete),'--action',action],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     record('RUNNING_RESUME_SMOKE' if action=='smoke' else 'RUNNING_TRAIN',child_pid=child.pid);code=child.wait()
    if code:record('FAILED',stage=action,returncode=code);return
   record('TRAIN_COMPLETE',completed_epochs=30)
 except TimeoutError as e:record('WAIT_TIMEOUT',error=str(e))
 except Exception as e:record('FAILED',error=repr(e));raise
if __name__=='__main__':main()
