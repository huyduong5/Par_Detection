"""Idle-only bounded GPU diagnostics; this worker has no pilot-launch path."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from eopar.scripts.queue import idle
from eopar.train.runtime import ROOT, source_hashes, environment_identity, write_json


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--gpu',type=int,choices=[0,1],required=True)
    p.add_argument('--variant',choices=['B1','P3'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cpu-report',type=Path,required=True)
    p.add_argument('--wait-hours',type=float,default=24.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if not 0<a.wait_hours<=24:raise ValueError('Wait must be in (0,24] hours')
    status=a.output/'worker_status.json';child=None
    def record(state,**kw):write_json(status,dict(state=state,gpu=a.gpu,variant=a.variant,pid=os.getpid(),**kw))
    def stop(signum,frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        record('STOPPED');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def verify():
        cpu=json.loads(a.cpu_report.read_text())
        if cpu['state']!='PASS' or cpu['source_hashes']!=source_hashes() or cpu['environment']!=environment_identity():
            raise ValueError('CPU report does not match release/environment')
    try:
        verify()
        with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            deadline=time.monotonic()+a.wait_hours*3600
            while True:
                record('WAITING_FOR_IDLE',deadline_seconds_remaining=round(deadline-time.monotonic()))
                if idle(a.gpu,18000):
                    time.sleep(5)
                    if idle(a.gpu,18000):break
                if time.monotonic()>=deadline:record('WAIT_TIMEOUT');return
                time.sleep(30)
            verify()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',
                     OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
                     HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            with (a.output/'run.log').open('w') as log:
                child=subprocess.Popen([sys.executable,'-u','-m','eopar.verification.gpu','--physical-gpu',str(a.gpu),
                    '--variant',a.variant,'--diagnostics-only','--output',str(a.output)],cwd=ROOT,env=env,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                record('RUNNING_DIAGNOSTICS',child_pid=child.pid)
                code=child.wait()
            report_path=a.output/f'gpu{a.gpu}.json'
            state=json.loads(report_path.read_text()).get('state') if report_path.exists() else 'MISSING_REPORT'
            record('DIAGNOSTICS_DONE' if code==0 else 'FAILED',returncode=code,report_state=state,
                   pilot_authorized=False)
    except Exception as e:
        record('FAILED',error=repr(e),pilot_authorized=False);raise


if __name__=='__main__':main()
