"""Study plan, bounded decisions, frozen evaluation and publication summaries."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .backbones import sha
from .model import VARIANTS
from .runtime import DEFAULTS, source_identity, write_json

HELD_OUT = ('area2', 'area4', 'area8', 'motion5', 'motion9', 'motion15')


def matrix():
    rows = []
    for dataset in ('msp60k', 'pa100k'):
        for backbone in ('vmamba_small', 'clip_b16'):
            rows.append(dict(phase=2, dataset=dataset, backbone=backbone, variant='B0', seed=42, epochs=30))
    for variant in VARIANTS[:7]+('R0', 'R1'):
        rows.append(dict(phase=3 if not variant.startswith('R') else 4, dataset='msp60k',
                         backbone='selected', variant=variant, seed=42, epochs=30, initial_stop=5))
    for temperature in (.5, 1.):
        for weight in (.1, .5):
            rows.append(dict(phase=4, dataset='msp60k', backbone='selected', variant='R2', seed=42,
                             epochs=30, initial_stop=5, temperature=temperature, routing_weight=weight))
    for dataset in ('msp60k', 'pa100k', 'peta'):
        for variant in ('B4', 'R1', 'selected_method'):
            for seed in (42, 43, 44):
                rows.append(dict(phase=6, dataset=dataset, backbone='selected', variant=variant,
                                 seed=seed, epochs=30))
    for dataset, backbone in (('pa100k', 'other'), ('rap_zs', 'selected')):
        for variant in ('B4', 'selected_method'):
            for seed in (42, 43, 44):
                rows.append(dict(phase=6, dataset=dataset, backbone=backbone, variant=variant,
                                 seed=seed, epochs=30))
    return rows


def init(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    protocol = dict(version='par-evidence-v1', budget_gpu_hours=600,
                    allocation={'diagnostics': 90, 'pilot': 150, 'confirmation': 270, 'reserve': 90},
                    primary_metric='mean of family means of mA (area, motion), equal family weights',
                    threshold=.5, threshold_operator='>', seeds=[42, 43, 44],
                    checkpoint_selection='clean validation mA', train_corruptions=['x2', 'x4', 'x8'],
                    held_out=list(HELD_OUT), data=['msp60k', 'pa100k', 'peta', 'rap_zs'],
                    rap_zs_claim='identity-disjoint; not cross-dataset zero-shot',
                    historical_test='exploratory; no claim of untouched historical test',
                    observability_supervision=False, external_data_main_track=False,
                    gates={'robust_gain_pp': 1., 'clean_min_delta_pp': -.5, 'required_seeds': [42, 43]},
                    inference='one backbone, no labels, no clean reference, no teacher')
    write_json(output/'protocol.json', protocol)
    write_json(output/'matrix.json', matrix())
    for backbone in ('vmamba_small', 'clip_b16'):
        for variant in VARIANTS:
            cfg = {**DEFAULTS, 'backbone': backbone, 'variant': variant,
                   'image_size': [224, 224] if backbone == 'clip_b16' else [448, 448]}
            write_json(output/'configs'/f'{backbone}_{variant}.json', cfg)
    write_json(output/'status.json', {'state': 'INITIALIZED_NOT_TRAINED',
               'phase_0': 'protocol and matrix written; GPU budget calibration pending',
               'phase_1': 'verification pending', 'phases_2_to_7': 'pending evidence'})


def completed_run(path):
    path = Path(path)
    status = json.loads((path/'status.json').read_text())
    manifest = json.loads((path/'manifest.json').read_text())
    if status['state'] != 'TRAIN_COMPLETE' or manifest['config']['diagnostic']:
        raise ValueError(f'Not a completed research run: {path}')
    return manifest, json.loads((path/'development.json').read_text())


def decision(runs, output):
    groups, sources, signatures = {}, {}, []
    for run in runs:
        path = Path(run).resolve()
        manifest, dev = completed_run(path)
        cfg = manifest['config']
        key = (cfg['variant'], cfg['seed'])
        if key in groups:
            raise ValueError('Duplicate method/seed; separate tuning cohorts')
        groups[key] = dev
        comparable = {k: v for k, v in cfg.items() if k not in ('variant', 'seed', 'routing_weight', 'temperature')}
        signatures.append((comparable, manifest['manifest_sha256'], manifest['source'], manifest['pretrained']))
        sources[str(path)] = {name: sha(path/name) for name in
                             ('manifest.json', 'status.json', 'development.json', 'best.pth')}
    if not signatures or any(sig != signatures[0] for sig in signatures):
        raise ValueError('Comparisons must use identical data, source, backbone and training policy')
    results = []
    for seed in (42, 43):
        if any((variant, seed) not in groups for variant in ('B4', 'R1', 'R2')):
            raise ValueError('Need completed B4/R1/R2 at both seeds 42 and 43')
        b, r, candidate = [groups[(v, seed)] for v in ('B4', 'R1', 'R2')]
        robust = lambda row: float(np.mean([row[t]['mA'] for t in ('x2', 'x4', 'x8')]))
        delta = 100*(robust(candidate)-robust(b))
        clean = 100*(candidate['clean']['mA']-b['clean']['mA'])
        utility = 100*(robust(candidate)-robust(r))
        results.append(dict(seed=seed, robust_delta_pp=delta, clean_delta_pp=clean,
                            utility_delta_pp=utility, passed=delta >= 1. and clean >= -.5 and utility > 0))
    write_json(output, {'state': 'GO' if all(r['passed'] for r in results) else 'NO_GO',
                        'scope': 'development evidence, not publication acceptance', 'results': results,
                        'inputs': sources, 'source': source_identity()})


def freeze(runs, protocol, decision_path, output):
    gate = json.loads(Path(decision_path).read_text())
    if gate['state'] != 'GO' or gate['source'] != source_identity():
        raise ValueError('Need a passing current-source development decision')
    for folder, hashes in gate['inputs'].items():
        for name, digest in hashes.items():
            if sha(Path(folder)/name) != digest:
                raise ValueError('Decision evidence changed')
    entries = {}
    for run in runs:
        path = Path(run).resolve()
        manifest, _ = completed_run(path)
        if manifest['source'] != source_identity():
            raise ValueError('Run source differs from evaluation code')
        entries[str(path)] = {'checkpoint': sha(path/'best.pth'), 'manifest': sha(path/'manifest.json')}
    protocol = Path(protocol).resolve()
    write_json(output, {'version': 1, 'runs': entries, 'source': source_identity(),
                        'protocol': str(protocol), 'protocol_sha256': sha(protocol),
                        'decision_sha256': sha(decision_path), 'held_out': list(HELD_OUT)})


def budget(timing_files, output):
    measurements = []
    for name in timing_files:
        payload = json.loads(Path(name).read_text())
        # Explicit observations, never infer full epoch time from tiny smoke.
        if payload.get('measurement') != 'full_training_epoch' or payload.get('seconds', 0) <= 0:
            raise ValueError('Budget needs a measured complete epoch, not a synthetic smoke estimate')
        measurements.append(payload)
    lookup = {(m['dataset'], m['backbone'], m['paired']): m['seconds'] for m in measurements}
    estimates, pending = [], []
    for row in matrix():
        key = (row['dataset'], row['backbone'], row['variant'] not in ('B0', 'B1', 'B2'))
        if key not in lookup:
            pending.append(row); continue
        estimates.append(lookup[key]*row['epochs']/3600)
    write_json(output, {'estimated_training_hours_measured_rows': sum(estimates),
                        'unresolved_runs': pending, 'cap_gpu_hours': 600,
                        'status': 'INCOMPLETE' if pending else ('WITHIN_BUDGET' if sum(estimates) <= 600 else 'OVER_BUDGET'),
                        'excludes': ['validation', 'external reproduction', 'teacher', 'retry overhead']})


def pin_sources(output):
    result = {}
    for name, url in [('OpenPAR', 'https://github.com/Event-AHU/OpenPAR.git'),
                      ('Rethinking_of_PAR', 'https://github.com/valencebond/Rethinking_of_PAR.git')]:
        commit = subprocess.check_output(['git', 'ls-remote', url, 'HEAD'], text=True).split()[0]
        result[name] = {'url': url, 'commit': commit, 'state': 'PINNED_NOT_REPRODUCED'}
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('init', 'pin-sources'):
        p = sub.add_parser(name); p.add_argument('--output', required=True)
    p = sub.add_parser('decision'); p.add_argument('--runs', nargs='+', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('freeze'); p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--protocol', required=True); p.add_argument('--decision', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('budget'); p.add_argument('--timings', nargs='+', required=True); p.add_argument('--output', required=True)
    a = parser.parse_args()
    if a.command == 'init': init(a.output)
    elif a.command == 'pin-sources': pin_sources(a.output)
    elif a.command == 'decision': decision(a.runs, a.output)
    elif a.command == 'freeze': freeze(a.runs, a.protocol, a.decision, a.output)
    elif a.command == 'budget': budget(a.timings, a.output)


if __name__ == '__main__':
    main()
