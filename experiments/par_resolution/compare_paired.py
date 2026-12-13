"""Post-hoc paired method comparisons; never selects a checkpoint from test."""
import argparse
import json
from pathlib import Path
import numpy as np
from .analyze import paired_bootstrap
from .core import atomic_json, sha


def load_verified(folder, tag):
    metadata = json.loads((folder / f'test_{tag}.json').read_text())
    path = folder / f'test_{tag}.npz'
    if sha(path) != metadata['predictions_sha256']:
        raise ValueError(f'Prediction checksum mismatch: {path}')
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    return data, metadata, sha(path)


def compare(root, output, draws=2000):
    if draws < 1:
        raise ValueError('Positive bootstrap draw count required')
    root, output = Path(root), Path(output)
    pairs = [('C3', 'C3_MS'), ('C3_s43', 'C3_MS_s43'),
             ('C4b_bs16', 'C4b_MS_bs16'), ('C4b_s43', 'C4b_MS_s43'),
             ('C3', 'C4b_bs16'), ('C3_s43', 'C4b_s43'),
             ('C3_MS', 'C4b_MS_bs16'), ('C3_MS_s43', 'C4b_MS_s43')]
    rows = []
    for reference, candidate in pairs:
        for tag in ('clean', 'x2', 'x4', 'x8'):
            a, ma, ha = load_verified(root / reference, tag)
            b, mb, hb = load_verified(root / candidate, tag)
            if ma['seed'] != mb['seed']:
                raise ValueError('Compare matched seeds only')
            for key in ('names', 'labels', 'attributes', 'width', 'height', 'low_width', 'low_height'):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f'Unpaired artifacts: {reference}/{candidate}/{tag}/{key}')
            result = paired_bootstrap(a['clean'], b['clean'], a['labels'], draws=draws)
            result['bootstrap_seed'] = result.pop('seed')
            rows.append(dict(reference=reference, candidate=candidate, scale=tag,
                             seed=ma['seed'], reference_sha256=ha, candidate_sha256=hb, **result))
            print(reference, candidate, tag, result['delta_mA_pp'], flush=True)
    atomic_json(output / 'paired_method_comparisons.json', dict(
        state='COMPLETE', analysis='post_hoc_exploratory', comparisons=rows,
        limitation='Unadjusted pointwise 95% image-bootstrap intervals; no multiplicity correction; '
                   'not confidence over training seeds; no identity/camera clustering metadata.'))
    lines = ['# So sánh ghép cặp giữa các baseline', '',
             'Phân tích hậu nghiệm từ prediction đã lưu, không chọn lại checkpoint theo test.',
             'Δ mA = candidate − reference, đơn vị điểm phần trăm. CI 95% bootstrap theo ảnh;',
             'CI chưa hiệu chỉnh so sánh nhiều lần, không thay thế độ biến thiên giữa seed.', '',
             '| Reference | Candidate | Mức | Seed | Δ mA | CI 95% |',
             '|---|---|---|---:|---:|---|']
    for r in rows:
        lo, hi = r['ci95_pp']
        lines.append(f"| {r['reference']} | {r['candidate']} | {r['scale']} | {r['seed']} | "
                     f"{r['delta_mA_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    (output / 'PAIRED_METHOD_REPORT.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--results', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    compare(a.results, a.output, a.draws)
