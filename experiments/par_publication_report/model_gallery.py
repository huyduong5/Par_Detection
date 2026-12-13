"""Build the historical checkpoint gallery from the frozen MSP60K test archive."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .core import FAMILIES, atomic_json, image_bytes, load_json, paired, read_prediction, records, sha
from .usecase_cards import draw_card


def gallery(project, output):
    index = project/'data/robustness/par_resolution_v1/manifests/index.json'
    image_root, attributes, rows = records(index, 'test')
    ordered = sorted(rows, key=lambda row:(min(row['width'],row['height']), row['image_id']))
    selected = [ordered[(2*i+1)*len(ordered)//8] for i in range(4)]
    archive = project/'experiments/par_resolution/outputs/release_v5/results'
    models = load_json(project/'experiments/par_resolution/reports/release_v5/checkpoint_registry.json')['models']
    frozen = load_json(project/'eopar/research/next_stage_20261103/resolution_test_frozen.json')['files']
    tags = FAMILIES['resolution']
    out = output/'01_historical_test'
    out.mkdir(parents=True,exist_ok=True)
    inputs = out/'inputs'
    inputs.mkdir(exist_ok=True)
    entries, attribute_rows = [], []
    reference = None
    for case, row in enumerate(selected, 1):
        for tag in tags:
            (inputs/f'test_{case:02d}__{tag}.png').write_bytes(image_bytes(image_root,row,tag))
    for order, model in enumerate(models, 1):
        key = model['id']
        folder = out/f'{order:02d}_{key}'
        folder.mkdir(exist_ok=True)
        marker_path = archive/key/'test_complete.json'
        marker = load_json(marker_path)
        if marker['state']!='complete' or frozen[str(marker_path)]!=sha(marker_path):
            raise ValueError(f'Unverified completion marker for {key}')
        for tag in tags:
            path = archive/key/f'test_{tag}.npz'
            if any(frozen[str(p)]!=sha(p) for p in (path,path.with_suffix('.json'))):
                raise ValueError(f'Frozen prediction differs: {path}')
            data, meta = read_prediction(path)
            if reference is None:
                reference = data
            paired(reference,data)
            if (meta['checkpoint_sha256']!=model['checkpoint_sha256'] or meta['model_id']!=key
                    or meta['split']!='test' or data['attributes'].tolist()!=attributes
                    or meta['benchmark_index_sha256']!=sha(index)):
                raise ValueError(f'Unexpected prediction provenance: {path}')
            for case, row in enumerate(selected, 1):
                idx = np.flatnonzero(data['names']==row['image_id'])
                if len(idx)!=1 or data['labels'][idx[0]].tolist()!=row['labels']:
                    raise ValueError('Test image ID or label differs')
                labels, scores = data['labels'][idx[0]],data['clean'][idx[0]]
                stem = f'test_{case:02d}__{tag}'
                source = inputs/f'{stem}.png'
                card = folder/f'{stem}.png'
                detail = draw_card(source,card,f"{key} · seed {model['seed']} | {row['image_id']} | {tag}",
                                   data['attributes'],labels,scores)
                entries.append(dict(card=str(card.relative_to(output)),card_sha256=sha(card),
                                    input=str(source.relative_to(output)),input_sha256=sha(source),
                                    image_id=row['image_id'],case=case,condition=tag,model=key,
                                    seed=model['seed'],epoch=model['epoch'],split='test',
                                    checkpoint_sha256=model['checkpoint_sha256'],prediction_sha256=sha(path),
                                    prediction_source=str(path.relative_to(project)),**detail))
                attribute_rows.extend(dict(model=key,seed=model['seed'],case=case,condition=tag,
                                           image_id=row['image_id'],attribute=a,label=int(y),
                                           probability=float(p),decision=int(p>.5))
                                      for a,y,p in zip(attributes,labels,scores))
    atomic_json(out/'evidence.json',entries)
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(attribute_rows[0]))
        writer.writeheader()
        writer.writerows(attribute_rows)
    print(f'{len(entries)} test cards from {len(models)} checkpoints',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    gallery(args.project,args.output)
