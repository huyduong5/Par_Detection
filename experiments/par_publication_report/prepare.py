import argparse
import shutil
from pathlib import Path

import numpy as np
import PIL

from .core import MODES, atomic_json, load_json, paired, read_prediction, sha


def prepare(project, output):
    index = project/'data/robustness/par_resolution_v1/manifests/index.json'
    upstream = project/'experiments/par_quality_final_eval/outputs/v1'
    checkpoint_info = {}
    reference = None
    for mode in MODES:
        complete = load_json(upstream/mode/'complete.json')
        audit = load_json(upstream/f'{mode}_checkpoint_audit.json')
        train = project/f'experiments/par_quality_recovery/outputs/v1/{mode}/train'
        checkpoint = train/'best.pth'
        status = load_json(train/'status.json')
        if (complete['state'] != 'COMPLETE' or audit['state'] != 'PASS'
                or status['state'] != 'TRAIN_COMPLETE' or status['completed_epochs'] != 30
                or sha(checkpoint) != audit['sha256']):
            raise ValueError('Checkpoint completion or checksum invalid')
        checkpoint_info[mode] = dict(sha256=audit['sha256'], epoch=audit['epoch'], seed=42,
                                     architecture='AQ/VMamba C3_MS', train_epochs=30,
                                     selection='Best clean validation mA', input_size=448)
        destination = output/f'predictions/validation/{mode}'
        destination.mkdir(parents=True, exist_ok=True)
        for tag in ('clean', 'x2', 'x4', 'x8'):
            path = upstream/mode/f'val_{tag}.npz'
            if sha(path.with_suffix('.json')) != complete['results'][tag]:
                raise ValueError('Validation completion digest differs')
            arrays, meta = read_prediction(path)
            if (meta['samples'] != 6002 or meta['evidence']['checkpoint_sha256'] != audit['sha256']
                    or meta['evidence']['selected_epoch'] != audit['epoch']
                    or meta['evidence']['manifest_sha256'] != sha(index)):
                raise ValueError('Validation provenance differs')
            if reference is None:
                reference = arrays
            paired(reference, arrays)
            shutil.copyfile(path, destination/f'{tag}.npz')
            shutil.copyfile(path.with_suffix('.json'), destination/f'{tag}.json')
    atomic_json(output/'manifests/checkpoint_manifest.json', dict(
        checkpoints=checkpoint_info, benchmark_index_sha256=sha(index),
        split_manifest=load_json(index)['splits'], attributes=reference['attributes'].tolist(),
        threshold='p > 0.5', numpy=np.__version__, pillow=PIL.__version__,
        dedup_sha256=sha(index.parent/'test_dedup_ids.json'),
        smoke_ids_sha256=sha(index.parent/'val_smoke128_ids.json'),
        source_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        primary_endpoint='Test mA difference at x8, mixed minus clean, percentage points',
        noise_rng='PCG64, first 16 bytes of SHA256(42:image_id) as big endian integer'))
    (output/'protocol.md').write_text('''# Giao thức PAR robustness

MSP60K random split, 57 thuộc tính. Hai checkpoint khóa theo mA trên clean validation, 30 epoch, seed 42. Ngưỡng p > 0,5.

- Resolution ×2/×4/×8, Pillow bicubic down/up theo manifest gốc.
- Blur độc lập, Pillow GaussianBlur bán kính 1/2/4 px trên RGB gốc.
- Noise độc lập, σ 8/16/32 trên RGB 8 bit. Mỗi ảnh dùng chung mẫu PCG64 theo hash ID và seed 42. Làm tròn gần nhất và clip [0,255].
- Smoke 128 ảnh validation, test 23.822 ảnh. Mọi biến thể đưa qua preprocessing 448 của model sau khi tạo PNG.
- Chỉ tiêu chính là ΔmA test ×8. Bootstrap ghép cặp theo ảnh, 2.000 lần, seed 42.
- Hình use case chọn từ 128 ảnh validation cố định và trình bày cả lỗi.
''', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.project, args.output)
