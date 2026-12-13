import argparse,contextlib,unittest
from pathlib import Path
from eopar.train.runtime import write_json,digest
from .run import identity,source_state
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--clean',required=True);p.add_argument('--mixed',required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'cpu_tests.log').open('w') as log,contextlib.redirect_stdout(log):
  result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.discover('experiments/par_quality_recovery/tests',pattern='test_*.py'))
 if not result.wasSuccessful() or result.skipped:raise SystemExit('AMP recovery tests failed')
 records={}
 for mode,path in [('clean',a.clean),('mixed',a.mixed)]:
  s=source_state(path,mode);records[mode]=dict(epoch=s['epoch'],checkpoint_sha256=digest(path),scheduler_step=s['scheduler']['last_epoch'],scaler=s['scaler'],state_finite=True)
 write_json(a.output/'cpu.json',dict(state='PASS',tests=result.testsRun,source_hashes=identity(),checkpoint_audit=records))
