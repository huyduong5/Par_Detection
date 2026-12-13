"""Seeded train/validation runner. Test evaluation is a separate locked command."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.par_clean_benchmark.metrics import scores
from .backbones import build_encoder, sha
from .data import EvidenceDataset, audit_manifest
from .model import EvidencePAR, PAIRED
from .objective import Classification, paired_loss
from .runtime import (atomic_save, capture_rng, identity, load_config, restore_rng,
                      seed_all, source_identity, write_json)


def build(config, attrs, device):
    encoder = build_encoder(config)
    return EvidencePAR(encoder, len(attrs), config['variant'], config['width'],
                       config['heads'], config['warmup']).to(device)


def autocast(device):
    return torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()


class TeacherCache:
    def __init__(self, path, manifest_path, manifest):
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta['manifest_sha256'] != sha(manifest_path) or meta['attributes'] != manifest['attributes']:
            raise ValueError('Teacher label order/dataset differs')
        if meta['split'] != 'train' or not meta.get('teacher_checkpoint_sha256') or not meta.get('source_commit'):
            raise ValueError('Teacher must have train-only provenance')
        if meta['npz_sha256'] != sha(path):
            raise ValueError('Teacher cache changed')
        data = np.load(path, allow_pickle=False)
        ids, logits = data['ids'].tolist(), data['logits']
        expected = {r['id'] for r in manifest['rows'] if r['split'] == 'train'}
        if set(ids) != expected or len(ids) != len(expected) or logits.shape != (len(ids), len(manifest['attributes'])):
            raise ValueError('Teacher IDs/shape mismatch')
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite teacher')
        self.rows = dict(zip(ids, torch.from_numpy(logits).float()))

    def get(self, ids, device):
        return torch.stack([self.rows[key] for key in ids]).to(device)


@torch.no_grad()
def predict(model, loader, device, intervention='normal', limit=0):
    model.eval()
    predictions, labels, valid, ids, weights, branches = [], [], [], [], [], []
    for step, batch in enumerate(loader):
        if limit and step >= limit:
            break
        with autocast(device):
            out = model(batch['image'].to(device), intervention)
        predictions.append(out['logits'].float().sigmoid().cpu().numpy())
        labels.append(batch['labels'].numpy()); valid.append(batch['valid'].numpy())
        ids.extend(batch['id'])
        if 'routing_weights' in out:
            weights.append(out['routing_weights'].float().cpu().numpy())
            branches.append(out['branch_logits'].float().cpu().numpy())
    arrays = dict(probabilities=np.concatenate(predictions), labels=np.concatenate(labels),
                  valid=np.concatenate(valid), ids=np.asarray(ids))
    if weights:
        arrays.update(routing_weights=np.concatenate(weights), branch_logits=np.concatenate(branches))
    return scores(arrays['probabilities'], arrays['labels'], arrays['valid']), arrays


def train_epoch(model, criterion, loader, optimizer, scheduler, scaler, cfg, device, epoch, teacher=None):
    model.train(); model.epoch = epoch; loader.dataset.epoch = epoch
    iterator = iter(loader)
    total = min(len(loader), cfg['max_batches'] or len(loader))
    steps, skips, seen, loss_sum = 0, 0, 0, 0.
    start = time.monotonic()
    for offset in range(0, total, cfg['accumulation']):
        group = [next(iterator) for _ in range(min(cfg['accumulation'], total-offset))]
        denominator = sum(int(b['valid'].sum()) for b in group)
        optimizer.zero_grad(set_to_none=True)
        if denominator == 0:
            continue
        for batch in group:
            image, y, valid = (batch[k].to(device) for k in ('image', 'labels', 'valid'))
            with autocast(device):
                first = model(image)
                second = model(batch['second'].to(device)) if 'second' in batch else None
            teacher_logits = teacher.get(batch['id'], device) if teacher else None
            loss, _ = paired_loss(first, second, y, valid, criterion, cfg, teacher_logits)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss*int(valid.sum())/denominator).backward()
            seen += len(y); loss_sum += float(loss.detach())*len(y)
        scaler.unscale_(optimizer)
        for name, parameter in model.named_parameters():
            inactive = name.startswith('router.') and epoch < cfg['warmup']
            if parameter.requires_grad and parameter.grad is None and not inactive:
                raise RuntimeError(f'Disconnected parameter: {name}')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        before = scaler.get_scale()
        if device.type == 'cpu' and not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite CPU gradients')
        scaler.step(optimizer); scaler.update()
        if scaler.get_scale() < before:
            skips += 1
        else:
            steps += 1; scheduler.step()
        if (offset//cfg['accumulation']) % 25 == 0:
            print(json.dumps({'epoch': epoch+1, 'batches': offset+len(group), 'total': total,
                              'loss': loss_sum/max(seen, 1), 'updates': steps}), flush=True)
    return {'loss': loss_sum/max(seen, 1), 'samples': seen, 'optimizer_updates': steps,
            'amp_skips': skips, 'seconds': time.monotonic()-start}


def run(args):
    cfg = load_config(args.config)
    torch.set_num_threads(cfg['cpu_threads'])
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text()); audit = audit_manifest(manifest)
    if cfg['teacher'] and cfg['variant'] not in PAIRED:
        raise ValueError('Teacher requires paired variant')
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    # Lock lasts until the end of the function, including failed runs.
    with open(out/'run.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'latest.pth').exists() and not args.resume:
            raise FileExistsError('Existing run requires --resume; never overwrite it')
        seed_all(cfg['seed'])
        model = build(cfg, manifest['attributes'], device)
        run_id = identity(cfg, manifest_path, model.encoder)
        if cfg['teacher']:
            run_id['teacher_cache'] = {str(Path(cfg['teacher']).resolve()): sha(cfg['teacher']),
                                      'metadata': sha(Path(cfg['teacher']).with_suffix('.json'))}
        criterion = Classification(audit['pos_weight'], cfg['loss']).to(device)
        generator = torch.Generator().manual_seed(cfg['seed'])
        ds = EvidenceDataset(manifest, 'train', cfg)
        loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True, generator=generator,
                            num_workers=cfg['workers'], pin_memory=device.type == 'cuda')
        validation = DataLoader(EvidenceDataset(manifest, 'val', cfg), batch_size=cfg['batch_size'],
                                num_workers=cfg['workers'])
        head, backbone = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                (backbone if name.startswith('encoder.') else head).append(parameter)
        optimizer = torch.optim.AdamW([{'params': head, 'lr': cfg['lr']},
                                       {'params': backbone, 'lr': cfg['backbone_lr']}],
                                      weight_decay=cfg['weight_decay'])
        updates = math.ceil(min(len(loader), cfg['max_batches'] or len(loader))/cfg['accumulation'])
        horizon = cfg['epochs']*updates
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: .5*(1+math.cos(math.pi*min(step, horizon)/max(horizon, 1))))
        scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
        teacher = TeacherCache(cfg['teacher'], manifest_path, manifest) if cfg['teacher'] else None
        epoch_start, best, history = 0, -1., []
        if args.resume:
            checkpoint = torch.load(out/'latest.pth', map_location='cpu', weights_only=False)
            if checkpoint['identity'] != run_id:
                raise ValueError('Resume source/config/data/pretrained/environment mismatch')
            model.load_state_dict(checkpoint['model'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer']); scheduler.load_state_dict(checkpoint['scheduler'])
            scaler.load_state_dict(checkpoint['scaler']); restore_rng(checkpoint['rng'], generator)
            epoch_start, best, history = checkpoint['epoch'], checkpoint['best'], checkpoint['history']
        write_json(out/'manifest.json', run_id); write_json(out/'data_audit.json', audit)
        stop = min(args.stop_after or cfg['epochs'], cfg['epochs'])
        if stop <= epoch_start:
            raise ValueError('No epochs remain before requested stop')
        write_json(out/'status.json', {'state': 'RUNNING', 'diagnostic': cfg['diagnostic'], 'epoch': epoch_start})
        started = time.monotonic()
        try:
            for epoch in range(epoch_start, stop):
                stats = train_epoch(model, criterion, loader, optimizer, scheduler, scaler,
                                    cfg, device, epoch, teacher)
                metric, arrays = predict(model, validation, device, limit=cfg['max_val_batches'])
                improved = metric['mA'] > best
                best = max(best, metric['mA'])
                history.append({'epoch': epoch+1, 'train': stats, 'validation': metric})
                payload = dict(identity=run_id, model=model.state_dict(), optimizer=optimizer.state_dict(),
                               scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                               rng=capture_rng(generator), epoch=epoch+1, best=best, history=history,
                               model_epoch=epoch)
                atomic_save(out/'latest.pth', payload)
                if improved:
                    atomic_save(out/'best.pth', payload)
                    np.savez_compressed(out/'best_validation.npz', **arrays)
                write_json(out/'history.json', history)
                write_json(out/'status.json', {'state': 'RUNNING', 'epoch': epoch+1,
                    'best_validation_mA': best, 'diagnostic': cfg['diagnostic'],
                    'wall_seconds_this_session': time.monotonic()-started})
            # Development corruptions evaluated only at the clean-selected checkpoint.
            checkpoint = torch.load(out/'best.pth', map_location='cpu', weights_only=False)
            model.load_state_dict(checkpoint['model']); model.epoch = checkpoint['model_epoch']
            dev = {}
            for tag in ('clean', 'x2', 'x4', 'x8'):
                eval_loader = DataLoader(EvidenceDataset(manifest, 'val', cfg, tag),
                                         batch_size=cfg['batch_size'], num_workers=cfg['workers'])
                dev[tag], arrays = predict(model, eval_loader, device, limit=cfg['max_val_batches'])
                np.savez_compressed(out/f'val_{tag}.npz', **arrays)
            write_json(out/'development.json', dev)
            elapsed = time.monotonic()-started
            write_json(out/'status.json', {'state': 'DIAGNOSTIC_COMPLETE' if cfg['diagnostic'] else
                       ('TRAIN_COMPLETE' if stop == cfg['epochs'] else 'PILOT_COMPLETE'),
                       'epoch': stop, 'best_epoch': checkpoint['epoch'], 'diagnostic': cfg['diagnostic'],
                       'best_validation_mA': best, 'wall_seconds_this_session': elapsed,
                       'training_gpu_hours': sum(h['train']['seconds'] for h in history)/3600
                                             if device.type == 'cuda' else 0.,
                       'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device.type == 'cuda' else 0,
                       'timing_is_shared_gpu': True})
        except BaseException as exc:
            write_json(out/'status.json', {'state': 'FAILED', 'error': repr(exc), 'epoch_start': epoch_start})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True); parser.add_argument('--device', default='cuda')
    parser.add_argument('--stop-after', type=int, default=0); parser.add_argument('--resume', action='store_true')
    parser.add_argument('--memory-fraction', type=float, default=.30)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error('memory-fraction must be in (0, 1]')
    run(args)


if __name__ == '__main__':
    main()
