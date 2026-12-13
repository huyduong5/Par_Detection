"""Run the extended clean benchmark smoke tests on an idle GPU."""
import argparse
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.par_resolution.core import atomic_json, sha
from .extended import SPECS

ORDER = ('peta_zs', 'rapv1', 'rapv2', 'rap_zs')
NAMES = dict(peta_zs='PETA-ZS', rapv1='RAPv1', rapv2='RAPv2', rap_zs='RAP-ZS')


def query_gpu(fields, kind):
    return list(csv.reader(io.StringIO(subprocess.check_output(
        ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
        text=True, timeout=10)), skipinitialspace=True))


def gpu_is_idle(uuid):
    return not any(row[0] == uuid for row in query_gpu('gpu_uuid,pid', 'compute-apps'))


def inspect_result(folder, manifest):
    result = json.loads((folder/'smoke_result.json').read_text())
    if (result['state'] != 'PASS' or result['evidence']['manifest_sha256'] != sha(manifest)
            or result['checkpoint_sha256'] != sha(folder/'latest.pth')
            or result['prediction_sha256'] != sha(folder/'validation.npz')):
        raise ValueError('Smoke artifact checksum mismatch')
    return result


def report(out, data):
    rows = []
    for dataset in ORDER:
        folder = out/dataset
        manifest = data/dataset/'manifest.json'
        marker = folder/'worker.json'
        status = json.loads(marker.read_text()) if marker.exists() else dict(
            state='WAITING_FOR_DATA', reason='Chưa có manifest đã kiểm định.')
        row = dict(dataset=NAMES[dataset], split=0 if dataset.startswith('rapv') else 'run0',
                   attributes=SPECS[dataset][-1], status=status['state'], reason=status.get('reason', ''))
        if dataset == 'rap_zs' and manifest.exists():
            source = json.loads(manifest.read_text())
            if source['provenance'].get('smoke_only'):
                row['reason'] = (row['reason'] + ' Dùng đúng run0 và SHA-256 của tác giả. '
                                 'Chưa kiểm danh tính độc lập; manifest giới hạn ở smoke.').strip()
        if status['state'] == 'PASS':
            result = inspect_result(folder, manifest)
            val, train = result['validation'], result['train']
            ma = val['mA']
            row.update(train_samples=result['train_samples'], validation_samples=result['validation_samples'],
                       optimizer_updates=train['optimizer_updates'], loss=train['loss_mean'],
                       ma_percent=None if ma is None else 100*ma,
                       ma_support=f"{val['ma_supported_attributes']}/{val['ma_total_attributes']}",
                       mean_instance_f1_percent=100*val['instance_f1_mean'], seconds=result['seconds'],
                       peak_vram_gib=result['peak_reserved_bytes']/1024**3,
                       manifest_sha256=result['evidence']['manifest_sha256'],
                       checkpoint_sha256=result['checkpoint_sha256'], prediction_sha256=result['prediction_sha256'])
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    lines = ['# Smoke CD-PAR trên RAPv1, RAPv2, PETA-ZS và RAP-ZS', '',
             'Cấu hình C3_MS, seed 42, ảnh chuẩn 448 × 448, AMP, microbatch 8 và tích lũy 8.',
             'Mỗi lượt đạt yêu cầu có hai lần cập nhật optimizer và 32 ảnh validation cố định.', '',
             '| Dataset | Split | Thuộc tính | Train/val smoke | Update | Loss | mA | Support | F1 | Giây | Peak GiB | Trạng thái |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows:
        def metric(key, precision=2):
            value = row.get(key)
            return 'N/A' if value is None else f'{value:.{precision}f}'

        lines.append('| ' + ' | '.join(map(str, (
            row['dataset'], row['split'], row['attributes'],
            f"{row.get('train_samples', '–')}/{row.get('validation_samples', '–')}",
            row.get('optimizer_updates', '–'), metric('loss', 4), metric('ma_percent'),
            row.get('ma_support', '–'), metric('mean_instance_f1_percent'), metric('seconds'),
            metric('peak_vram_gib'), row['status'],
        ))) + ' |')
    lines.extend(['', 'mA và mean-instance F1 tính theo %. mA chỉ dùng thuộc tính có đủ hai lớp hợp lệ.',
                  'Các điểm này dùng để kiểm tra pipeline trên validation. Split test chính thức dành cho đánh giá sau huấn luyện.', ''])
    peta_manifest = data/'peta_zs'/'manifest.json'
    if peta_manifest.exists():
        peta = json.loads(peta_manifest.read_text())
        counts = peta['provenance']['identity_counts']
        lines.extend([f"PETA-ZS đã kiểm ảnh và nhãn theo split tác giả. Số danh tính train/validation/test "
                      f"là {' / '.join(map(str, counts))}, không có danh tính giao nhau. "
                      f"Phát hiện {peta['cross_split_duplicate_hashes']} nhóm hash ảnh trùng giữa split. "
                      "Smoke loại các ảnh validation trùng nội dung với train hoặc test khỏi danh sách chọn mẫu.", ''])
    if any(row['reason'] for row in rows):
        lines.extend(f"- {row['dataset']}. {row['reason']}" for row in rows if row['reason'])
    for name, contents in [('summary.csv', csv_text.getvalue()), ('REPORT_SMOKE.md', '\n'.join(lines)+'\n')]:
        target = out/name
        partial = target.with_suffix('.partial')
        partial.write_text(contents)
        partial.replace(target)


def set_status(out, data, dataset, state, reason='', **metadata):
    folder = out/dataset
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder/'worker.json', dict(state=state, reason=reason, **metadata))
    report(out, data)


def run(data, out, datasets, wait_seconds, peta_shared_gpu0=False, shared_gpu0=False, gpu=None):
    deadline = time.monotonic()+wait_seconds
    for dataset in datasets:
        manifest = data/dataset/'manifest.json'
        folder = out/dataset
        marker = folder/'worker.json'
        if marker.exists() and json.loads(marker.read_text())['state']=='PASS':
            inspect_result(folder, manifest)
            continue
        if not manifest.exists():
            set_status(out, data, dataset, 'WAITING_FOR_DATA', 'Chưa có manifest đã kiểm định.')
            continue
        set_status(out, data, dataset, 'WAITING_FOR_GPU', 'Đang chờ GPU trống trên sol1.')
        while time.monotonic() < deadline:
            for index, uuid, free in query_gpu('index,uuid,memory.free', 'gpu'):
                if gpu is not None and index != str(gpu):
                    continue
                shared = index == '0' and (shared_gpu0 or (dataset == 'peta_zs' and peta_shared_gpu0))
                if int(free) < (12000 if shared else 20000) or (not shared and not gpu_is_idle(uuid)):
                    continue
                with Path(f'/tmp/eopar-{os.getuid()}-gpu{index}.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not shared and not gpu_is_idle(uuid):
                        continue
                    set_status(out, data, dataset, 'RUNNING', gpu=index, shared_gpu=shared)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=index, CC='/usr/bin/gcc-12', CXX='/usr/bin/g++-12',
                               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                    try:
                        with (folder/'smoke.log').open('w') as log:
                            subprocess.run([sys.executable, '-u', '-m', 'experiments.par_clean_benchmark.train',
                                            '--manifest', str(manifest), '--output', str(folder), '--variant', 'C3_MS',
                                            '--seed', '42', '--batch', '8', '--action', 'smoke', '--validation-sample', '32'],
                                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
                        inspect_result(folder, manifest)
                    except (subprocess.SubprocessError, ValueError, OSError) as exc:
                        set_status(out, data, dataset, 'FAILED', f'Xem smoke.log. {exc}', gpu=index)
                    else:
                        set_status(out, data, dataset, 'PASS', gpu=index, shared_gpu=shared)
                    break
            else:
                time.sleep(15)
                continue
            break
        else:
            set_status(out, data, dataset, 'WAITING_FOR_GPU', 'Hết thời gian chờ GPU trống.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=ORDER, nargs='+', required=True)
    parser.add_argument('--wait-seconds', type=int, default=14400)
    parser.add_argument('--peta-shared-gpu0', action='store_true')
    parser.add_argument('--shared-gpu0', action='store_true')
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'extended_smoke.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data, args.output, args.dataset, args.wait_seconds, args.peta_shared_gpu0,
            args.shared_gpu0, args.gpu)
