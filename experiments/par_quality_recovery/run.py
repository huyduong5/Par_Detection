import argparse,json,math,random,pickle
from pathlib import Path
import numpy as np
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.train.runtime import ROOT,digest,environment_identity,atomic_save,capture_rng,restore_rng,write_json
from eopar.train.run import load_config,to_device
from experiments.par_quality_train.run import identity as original_identity,datasets,model_and_loss,specification,validate
from experiments.par_quality_continue.run import restore,lr_multiplier
from .amp import train_epoch,loss_for,update,audit_steps


def identity():return {str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'experiments/par_quality_recovery').rglob('*.py'))}


def source_state(path,mode):
    state=torch.load(path,map_location='cpu',weights_only=False)
    ext=state.get('extension',{})
    if ext.get('training_source_hashes')!=original_identity() or ext.get('environment')!=environment_identity():raise ValueError('Original model/data source or environment changed')
    actual_mode=ext.get('mode','clean')
    if actual_mode!=mode or state.get('diagnostic_only') or not 5<=state['epoch']<30:raise ValueError('Wrong recovery checkpoint/mode')
    for group in ['model','optimizer']:
        values=state[group].values() if group=='model' else [v for s in state[group]['state'].values() for v in s.values()]
        for value in values:
            if torch.is_tensor(value) and not torch.isfinite(value).all():raise ValueError('Nonfinite saved '+group+' tensor')
    audit_steps(state)
    return state


def run(mode,source,best_source,output,cpu_report,action,resume=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);cpu=json.loads(Path(cpu_report).read_text())
    if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Recovery CPU preflight stale/failed')
    initial=source_state(source,mode);spec=specification(mode);c=load_config(ROOT/'eopar/configs/B0.json')
    c.update(augment=False)
    parent_manifest=Path(initial['extension']['parent']['latest_path']).parent/'manifest.json'
    parent_evidence=json.loads(parent_manifest.read_text())['classification_control']
    if parent_evidence['split_sha256']!=digest(c['pkl_path']) or parent_evidence['config_hash']!=digest(ROOT/'eopar/configs/B0.json'):raise ValueError('Original data/config changed')
    with open(c['pkl_path'],'rb') as handle:metadata=pickle.load(handle)
    if initial['attributes']!=list(metadata.attributes):raise ValueError('Attributes changed')
    proof=dict(kind='classification_amp_recovery',mode=mode,source_checkpoint_sha256=digest(source),best_source_sha256=digest(best_source),start_epoch=initial['epoch'],end_epoch=30,recovery_source_hashes=identity(),model_source_hashes=original_identity(),environment=environment_identity(),split_sha256=digest(c['pkl_path']),loader_workers=8,prefetch_factor=4,batch_size=16,grad_accum=4,amp_policy='GradScaler skips nonfinite AMP updates; LR advances only on optimizer updates; FP32 nonfinite/missing gradients remain fatal')
    gate=output.parent/'smoke/recovery_gate.json'
    if action=='train':
        g=json.loads(gate.read_text())
        if g.get('state')!='PASS' or g.get('proof')!=proof:raise ValueError('Real GPU AMP recovery gate missing/stale')
    if (output/'manifest.json').exists() and not resume:raise FileExistsError('Use resume; preserve recovery output')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);generator=torch.Generator().manual_seed(42)
    tr,va=datasets(mode,c);loader=DataLoader(tr,batch_size=16,shuffle=True,num_workers=8,prefetch_factor=4,generator=generator,pin_memory=True);val_loader=DataLoader(va,batch_size=16,num_workers=8,prefetch_factor=4,pin_memory=True)
    model,criterion=model_and_loss(c,output);device=torch.device('cuda');model.to(device);criterion.to(device)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=spec['lr'],weight_decay=.05);steps=math.ceil(len(loader)/4);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:lr_multiplier(step,steps));scaler=GradScaler('cuda')
    state=initial
    if resume:
        state=torch.load(output/'latest.pth',map_location='cpu',weights_only=False)
        if state.get('recovery')!=proof:raise ValueError('Recovery resume provenance changed')
    audit_steps(state);restore(state,model,opt,sched,scaler,generator);start=state['epoch'];best=state['best'];skips_total=state.get('amp_skips_cumulative',0)
    if not resume:
        write_json(output/'manifest.json',dict(proof=proof,source_extension=initial.get('extension'),source_optimizer_step=sched.last_epoch,source_scaler=scaler.state_dict()))
        if action=='train':
            selected=torch.load(best_source,map_location='cpu',weights_only=False)
            if selected['attributes']!=va.attributes:raise ValueError('Best checkpoint attributes differ')
            selected['recovery']=proof;atomic_save(selected,output/'best.pth');del selected
    del initial,state
    if action=='smoke':
        model.eval();tr.epoch=start;b=to_device(next(iter(loader)),device)
        # Correctly inject overflow BEFORE unscale, so GradScaler detects it.
        opt.zero_grad(set_to_none=True);loss=loss_for(model,criterion,b,tr.attributes,device);scaler.scale(loss).backward()
        first=next(p for p in model.parameters() if p.requires_grad);first.grad[(0,)*first.grad.ndim]=float('inf')
        copies={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad};step_before=sched.last_epoch
        skipped=update(model,opt,sched,scaler)
        if not skipped['skipped'] or sched.last_epoch!=step_before or any(not torch.equal(p,copies[n]) for n,p in model.named_parameters() if p.requires_grad):raise AssertionError('Overflow updated model/LR')
        del copies
        # A finite FP32 backward proves the underlying objective/gradient is valid.
        opt.zero_grad(set_to_none=True);fp32=loss_for(model,criterion,b,tr.attributes,device,amp=False);fp32.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):raise FloatingPointError('FP32 backward failed')
        opt.zero_grad(set_to_none=True)
        recovered=None
        for attempt in range(8):
            loss=loss_for(model,criterion,b,tr.attributes,device);scaler.scale(loss).backward();recovered=update(model,opt,sched,scaler)
            if not recovered['skipped']:break
        if recovered['skipped'] or sched.last_epoch!=step_before+1:raise AssertionError('AMP did not recover')
        relative_error=abs(float(loss.detach())-float(fp32.detach()))/max(abs(float(fp32.detach())),1e-8)
        if relative_error>.02:raise AssertionError('AMP/FP32 loss mismatch beyond 2%')
        expected=validate(model,val_loader,device,limit=2)
        saved=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(generator),epoch=start,best=best,attributes=va.attributes,diagnostic_only=True)
        atomic_save(saved,output/'diagnostic.pth');loaded=torch.load(output/'diagnostic.pth',map_location='cpu',weights_only=False);audit_steps(loaded);restore(loaded,model,opt,sched,scaler,generator)
        if validate(model,val_loader,device,limit=2)!=expected:raise AssertionError('Recovery checkpoint parity failed')
        write_json(output/'recovery_gate.json',dict(state='PASS',proof=proof,overflow_skip=skipped,fp32_loss=float(fp32.detach()),amp_fp32_loss_relative_error=relative_error,amp_recovery=recovered,optimizer_step_before=step_before,optimizer_step_after=sched.last_epoch,checkpoint_parity=True,note='Smoke changes discarded; real run restores original saved checkpoint/scaler'))
        return
    write_json(output/'status.json',dict(state='RUNNING',completed_epochs=start,maximum_epochs=30))
    for epoch in range(start,30):
        training=train_epoch(model,criterion,loader,opt,sched,scaler,spec,device,epoch);skips_total+=training['scaler_skips'];validation=validate(model,val_loader,device);score=validation['metrics']['par']['mA'];improved=score>best;best=max(best,score)
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(generator),epoch=epoch+1,best=best,attributes=va.attributes,recovery=proof,amp_skips_cumulative=skips_total)
        audit_steps(payload);atomic_save(payload,output/'latest.pth')
        if improved:atomic_save(payload,output/'best.pth')
        write_json(output/f'epoch{epoch+1:02d}.json',dict(training=training,validation=validation,lr=opt.param_groups[0]['lr'],optimizer_steps=sched.last_epoch,amp_skips_cumulative=skips_total))
        write_json(output/'status.json',dict(state='RUNNING',completed_epochs=epoch+1,maximum_epochs=30,amp_skips_cumulative=skips_total))
    write_json(output/'status.json',dict(state='TRAIN_COMPLETE',completed_epochs=30,maximum_epochs=30,not_eopar=True,amp_skips_cumulative=skips_total))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['clean','mixed'],required=True);p.add_argument('--source',required=True);p.add_argument('--best-source',required=True);p.add_argument('--output',required=True);p.add_argument('--cpu-report',required=True);p.add_argument('--action',choices=['smoke','train'],required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    try:run(a.mode,a.source,a.best_source,a.output,a.cpu_report,a.action,a.resume)
    except Exception as e:
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True);f=out/'status.json';old=json.loads(f.read_text()) if f.exists() else {};write_json(f,dict(old,state='FAILED',error=repr(e)));raise
