"""Five-epoch MSP60K validation pilots; no test loader."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset, DataLoader

from aq_visibility.dataset.clip_dataset import PARDataset
from eopar.datasets.interventions import encode, seed_for
from eopar.eval.metrics import par_metrics
from eopar.train.run import load_config
from eopar.train.runtime import (ROOT, atomic_save, capture_rng, digest, environment_identity, manifest,
                                 restore_rng, write_json)
from experiments.par_quality_recovery.amp import update, next_streak, audit_steps
from experiments.par_quality_train.run import model_and_loss, identity
from experiments.par_resolution.core import degraded
from .model import GateModel, image_statistics
from .protocol import HELD_OUT, perturb

VARIANTS = ('B0', 'B1', 'B1_pair', 'B2', 'P0', 'P1')
PAIRED = ('B1_pair', 'B2', 'P0', 'P1')


class Images(Dataset):
    def __init__(self, cfg, split, variant, tag='clean'):
        self.base = PARDataset(cfg['pkl_path'], cfg['img_dir'], split, transform=None)
        self.split, self.variant, self.tag = split, variant, tag
        self.attributes = list(self.base.attributes)
        self.epoch = 0

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label, name, tokens = self.base[index]
        image = image.convert('RGB')
        if self.split=='train':
            rng = random.Random(seed_for(42, self.split, self.epoch, name))
            if rng.random()<.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(.8, 1.2))
            if self.variant in PAIRED:
                rng = random.Random(seed_for(42, 'paired-resolution', self.epoch, name))
                (second, _) = degraded(image, rng.choice((2,4,8)))
            elif self.variant=='B1':
                rng = random.Random(seed_for(42, 'quality-scale', self.epoch, name))
                image,_ = degraded(image, rng.choice((1,2,4,8)))
        if self.tag.startswith('x'):
            image,_ = degraded(image,int(self.tag[1:]))
        elif self.tag in HELD_OUT:
            image = perturb(image, self.tag, name)
        values = dict(image=encode(image,448), y=torch.as_tensor(np.asarray(label).copy(),dtype=torch.float32),
                      domain=torch.as_tensor(tokens), name=str(name))
        if self.split=='train' and self.variant in PAIRED:
            values['second'] = encode(second,448)
        return values


def consistency(teacher, student, valid):
    p = teacher.detach().float().sigmoid()
    target_entropy = torch.nn.functional.binary_cross_entropy_with_logits(teacher.detach().float(),p,reduction='none')
    cross = torch.nn.functional.binary_cross_entropy_with_logits(student.float(),p,reduction='none')
    return ((cross-target_entropy)*valid).sum()/valid.sum().clamp(min=1)


def forward(model, image, domain, attrs, statistics=None):
    with torch.amp.autocast('cuda'):
        result = model(image,domain,attrs) if statistics is None else model(image,domain,attrs,statistics)
    return result['attr_logits'].float()


@torch.no_grad()
def evaluate(model, loader, shuffle=False, limit=0):
    model.eval()
    predictions, labels, names = [], [], []
    gates = []
    for step,b in enumerate(loader):
        if limit and step>=limit:
            break
        image, domain = b['image'].cuda(),b['domain'].cuda()
        statistics = None
        if shuffle:
            statistics = image_statistics(image).roll(1,0)
        logits = forward(model,image,domain,loader.dataset.attributes,statistics)
        predictions.append(logits.sigmoid().cpu().numpy())
        labels.append(b['y'].numpy())
        names.extend(b['name'])
        if isinstance(model,GateModel):
            gates.append(model.model.baseline.query_decoder.last_gate.cpu().numpy())
    p,y = np.concatenate(predictions),np.concatenate(labels)
    scores = par_metrics(p,y)
    if gates:
        g = np.concatenate(gates)
        scores['gate_mean_by_attribute'] = g.mean(0).tolist()
        scores['gate_sample_std_by_attribute'] = g.std(0).tolist()
    return scores,(p,y,names)


def epoch_step(model, criterion, loader, optimizer, scheduler, scaler, epoch, variant, accumulation, limit):
    model.train()
    loader.dataset.epoch = epoch
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    n_batches = min(limit or len(loader),len(loader))
    losses = []
    streak,skips = 0,0
    for i,b in enumerate(loader):
        if i>=n_batches:
            break
        attrs = loader.dataset.attributes
        image,domain,target = b['image'].cuda(),b['domain'].cuda(),b['y'].cuda()
        if not ((target==0)|(target==1)).all():
            raise ValueError('MSP60K pilot expects binary labels')
        first = forward(model,image,domain,attrs)
        loss,_ = criterion(first,target)
        if 'second' in b:
            other = forward(model,b['second'].cuda(),domain,attrs)
            secondary,_ = criterion(other,target)
            loss = (loss+secondary)/2
            if variant!='B1_pair':
                loss = loss+.1*consistency(first,other,torch.ones_like(target))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        left = i//accumulation*accumulation
        right = min(left+accumulation,n_batches)
        samples = min(right*loader.batch_size,len(loader.dataset))-left*loader.batch_size
        scaler.scale(loss*len(target)/samples).backward()
        if (i+1)==right:
            result = update(model,optimizer,scheduler,scaler)
            streak = next_streak(streak,result['skipped'])
            skips += int(result['skipped'])
        losses.append(float(loss.detach()))
        if i%100==0 or i+1==n_batches:
            print(json.dumps(dict(epoch=epoch+1,batch=i+1,total=n_batches,
                                  loss=losses[-1],seconds=time.monotonic()-start)),flush=True)
    return dict(loss=float(np.mean(losses)),seconds=time.monotonic()-start,amp_skips=skips,
                optimizer_steps=scheduler.last_epoch)


def run(args):
    cfg = load_config(ROOT/'eopar/configs/B0.json')
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    evidence = dict(source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
                    base=identity(), split_sha256=digest(cfg['pkl_path']),variant=args.variant,
                    batch=args.batch, seed=42, smoke=args.smoke, horizon=30,
                    environment=environment_identity())
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    generator = torch.Generator().manual_seed(42)
    train = Images(cfg,'train',args.variant)
    kwargs = dict(batch_size=args.batch,num_workers=4,pin_memory=True)
    loader = DataLoader(train,shuffle=True,generator=generator,**kwargs)

    def val(tag):
        dataset = Images(cfg,'val',args.variant,tag)
        if dataset.attributes!=train.attributes:
            raise ValueError('Attribute ordering changed')
        return DataLoader(dataset,**kwargs)

    model,criterion = model_and_loss(cfg,out)
    evidence['pretrained'] = manifest(cfg,model)['pretrained_hashes']
    if args.variant in ('P0','P1'):
        model = GateModel(model,dynamic=args.variant=='P1')
    model.cuda()
    criterion.cuda()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-5,weight_decay=.05)
    accumulation = 64//args.batch
    steps = math.ceil(len(loader)/accumulation)

    def multiplier(step):
        return step/(2*steps) if step<2*steps else .5*(1+math.cos(math.pi*min(1,(step-2*steps)/(28*steps))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    scaler = torch.amp.GradScaler('cuda')
    path = out/'latest.pth'
    start,best = 0,-1
    if path.exists():
        state = torch.load(path,map_location='cpu',weights_only=False)
        if state['evidence']!=evidence:
            raise ValueError('Checkpoint provenance mismatch')
        audit_steps(state)
        model.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'],generator)
        start,best = state['epoch'],state['best']
        if state['improved']:
            atomic_save(state,out/'best.pth')
        del state
    else:
        write_json(out/'manifest.json',evidence)
    limit = 2*accumulation if args.smoke else 0
    val_limit = 2 if args.smoke else 0
    end = 1 if args.smoke else 5
    for epoch in range(start,end):
        torch.cuda.reset_peak_memory_stats()
        training = epoch_step(model,criterion,loader,optimizer,scheduler,scaler,epoch,args.variant,accumulation,limit)
        m,_ = evaluate(model,val('clean'),limit=val_limit)
        improved = m['mA']>best
        best = max(best,m['mA'])
        state = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(),rng=capture_rng(generator),evidence=evidence,epoch=epoch+1,
                     best=best,improved=improved)
        audit_steps(state)
        atomic_save(state,path)
        if improved:
            atomic_save(state,out/'best.pth')
        write_json(out/f'epoch{epoch+1:02}.json',dict(validation=m,training=training,
                   peak_reserved=torch.cuda.max_memory_reserved(),samples=len(train)))
    chosen = torch.load(out/'best.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(chosen['model'],strict=True)
    del chosen['model'],chosen['optimizer']
    tags = ('clean','x2','x4','x8') if not args.smoke else ('clean','x8','area8','motion15')
    metrics = {}
    from eopar.eval.artifacts import save_predictions
    for tag in tags:
        for shuffled in (False,True) if args.variant=='P1' and tag.startswith('x') else (False,):
            name = tag+'_shuffled' if shuffled else tag
            metrics[name],(p,y,ids) = evaluate(model,val(tag),shuffle=shuffled,limit=val_limit)
            file = out/f'val_{name}.npz'
            save_predictions(file,dict(clean=p,labels=y,names=np.asarray(ids),attributes=np.asarray(train.attributes)))
            metrics[name]['predictions_sha256'] = digest(file)
    write_json(out/'complete.json',dict(state='PASS_SMOKE' if args.smoke else 'PILOT_COMPLETE',
               epoch=chosen['epoch'],evidence=evidence,checkpoint_sha256=digest(out/'best.pth'),metrics=metrics))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--batch',choices=(8,16),type=int,default=16)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
