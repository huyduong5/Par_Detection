import argparse,contextlib,unittest
from pathlib import Path
import torch
from eopar.train.runtime import write_json
from experiments.par_quality_continue.run import identity,parent,lr_multiplier
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['clean','mixed'],default='clean');p.add_argument('--pilot',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'cpu_tests.log').open('w') as log,contextlib.redirect_stdout(log):
  tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.discover('experiments/par_quality_continue/tests',pattern='test_*.py'))
 if not tests.wasSuccessful() or tests.skipped:raise SystemExit('Continuation CPU tests failed')
 state,best,proof=parent(a.pilot,a.mode);step=state['scheduler']['last_epoch'];lr=state['optimizer']['param_groups'][0]['lr']
 if step!=2370 or abs(lr-5e-5*lr_multiplier(step,474))>1e-14:raise ValueError('Real pilot optimizer/scheduler state mismatches fixed 30-epoch schedule')
 if len(state['attributes'])!=57 or state['scaler']['scale']<=0:raise ValueError('Invalid real checkpoint attributes/scaler')
 write_json(a.output/'cpu.json',dict(state='PASS',tests=tests.testsRun,source_hashes=identity(),parent=proof,real_checkpoint_audit=dict(state='PASS',epoch=5,scheduler_step=step,lr=lr,attributes=57),note='Requires validation-complete marker and actual GPU resume smoke before training'))
