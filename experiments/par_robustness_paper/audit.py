"""Verify frozen exploratory test artifacts and generate the evidence table."""
import argparse
import json
from pathlib import Path

import numpy as np
from eopar.eval.metrics import par_metrics
from experiments.par_resolution.core import sha


def audit(root):
    lock = root/'manifests/checkpoint_manifest.json'
    reference = None
    scores = {}
    for mode in ('clean','mixed'):
        marker = json.loads((root/f'metrics/test/{mode}/complete.json').read_text())
        if marker['state']!='COMPLETE' or marker['lock_sha256']!=sha(lock) or len(marker['metrics'])!=10:
            raise ValueError('Incomplete test marker')
        checkpoint = json.loads(lock.read_text())['checkpoints'][mode]['sha256']
        for tag,digest in marker['metrics'].items():
            path = root/f'predictions/test/{mode}/{tag}.json'
            meta = json.loads(path.read_text())
            source = path.with_suffix('.npz')
            if sha(path)!=digest or sha(source)!=meta['predictions_sha256']:
                raise ValueError(f'Artifact changed: {path}')
            if meta['evidence']['checkpoint_sha256']!=checkpoint:
                raise ValueError('Checkpoint binding mismatch')
            with np.load(source,allow_pickle=False) as data:
                aligned = tuple(data[k] for k in ('names','attributes','labels'))
                if data['clean'].shape!=(23822,57):
                    raise ValueError('Unexpected test shape')
                if reference is None:
                    reference = aligned
                if any(not np.array_equal(a,b) for a,b in zip(reference,aligned)):
                    raise ValueError('Test predictions are not paired')
                result = par_metrics(data['clean'],data['labels'])
                for key,value in result.items():
                    if not np.allclose(value,meta['par'][key],rtol=0,atol=1e-12):
                        raise ValueError(f'Metric mismatch: {path} {key}')
                scores[mode,tag] = 100*result['mA']
    print('| Condition | Clean train mA | Resolution augmentation mA | Δ points |')
    print('|---|---:|---:|---:|')
    for tag in (t for m,t in scores if m=='clean'):
        a,b = (scores[m,tag] for m in ('clean','mixed'))
        print(f'| {tag} | {a:.3f} | {b:.3f} | {b-a:+.3f} |')
    print(f'\nFrozen checkpoint manifest SHA-256: {sha(lock)}')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    audit(parser.parse_args().evidence)
