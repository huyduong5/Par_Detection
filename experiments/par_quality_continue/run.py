import argparse,json,math,random
from pathlib import Path
import numpy as np
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.train.runtime import ROOT,digest,environment_identity,atomic_save,capture_rng,restore_rng,write_json
from eopar.train.run import load_config
from experiments.par_quality_train.run import identity as training_identity,datasets,model_and_loss,train_epoch,validate,specification
from experiments.par_quality_eval.evaluate import completed_checkpoint


def identity():return {str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'experiments/par_quality_continue').rglob('*.py'))}


def lr_multiplier(step,steps):
    if step<2*steps:return step/max(1,2*steps)
    return .5*(1+math.cos(math.pi*min(1.,(step-2*steps)/(28*steps))))


def restore(state,model,opt,scheduler,scaler,generator):
    model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler']);restore_rng(state['rng'],generator)


def parent(pilot,mode='clean'):
    pilot=Path(pilot)
    best_path,best_hash,best,reference=completed_checkpoint(pilot,mode)
    latest_path=pilot/'latest.pth';latest_hash=digest(latest_path);state=torch.load(latest_path,map_location='cpu',weights_only=False)
    if state['epoch']!=5 or state['attributes']!=best['attributes'] or state['evidence']!=best['evidence']:raise ValueError('Invalid parent latest checkpoint')
    if not np.isfinite(state['best']) or state['best']!=best['best']:raise ValueError('Parent best score changed')
    return state,best,dict(latest_path=str(latest_path),latest_sha256=latest_hash,best_path=str(best_path),best_sha256=best_hash,epoch=5,clean_mA=state['best'])


def run(pilot,output,cpu_report,validation_complete,action,resume=False,mode='clean'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cpu=json.loads(Path(cpu_report).read_text())
    if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Missing/stale continuation CPU verification')
    evaluation=json.loads(Path(validation_complete).read_text())
    if evaluation.get('state')!='COMPLETE' or evaluation['evidence']['mode']!=mode:raise ValueError('Clean degradation validation is incomplete')
    initial,best_state,parent_proof=parent(pilot,mode)
    if evaluation['evidence']['checkpoint_sha256']!=parent_proof['best_sha256']:raise ValueError('Validation belongs to another checkpoint')
    eval_root=Path(validation_complete).parent
    for tag,expected in evaluation['results'].items():
        marker=eval_root/f'val_{tag}.json'
        if digest(marker)!=expected:raise ValueError('Validation result changed')
        result=json.loads(marker.read_text())
        if digest(marker.with_suffix('.npz'))!=result['predictions_sha256']:raise ValueError('Validation prediction changed')
    if set(evaluation['results'])!={'clean','x2','x4','x8'}:raise ValueError('Missing degradation validation level')
    c=load_config(ROOT/'eopar/configs/B0.json');c.update(augment=False);spec=specification(mode)
    if initial['evidence']['source_hashes']!=training_identity() or initial['evidence']['environment']!=environment_identity():raise ValueError('Parent training source/environment mismatch')
    if digest(c['pkl_path'])!=initial['evidence']['split_sha256'] or digest(ROOT/'eopar/configs/B0.json')!=initial['evidence']['config_hash']:raise ValueError('Parent dataset/config changed')
    proof=dict(kind='classification_control_continuation',mode=mode,parent=parent_proof,source_hashes=identity(),
               training_source_hashes=training_identity(),environment=environment_identity(),start_epoch=5,end_epoch=30,
               validation_complete_sha256=digest(validation_complete),schedule_epochs=30,hyperparameters_unchanged=True)
    gate=output.parent/'resume_smoke/resume_gate.json'
    if action=='train':
        report=json.loads(gate.read_text())
        if report.get('state')!='PASS' or report.get('proof')!=proof:raise ValueError('Real GPU resume smoke gate missing/stale')
    if (output/'manifest.json').exists() and not resume:raise FileExistsError('Existing continuation; use --resume')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    generator=torch.Generator().manual_seed(42);train,val=datasets(mode,c)
    loader=DataLoader(train,batch_size=16,shuffle=True,num_workers=4,generator=generator,pin_memory=True)
    val_loader=DataLoader(val,batch_size=16,num_workers=4,pin_memory=True)
    model,criterion=model_and_loss(c,output);device=torch.device('cuda');model.to(device);criterion.to(device)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=spec['lr'],weight_decay=.05)
    steps=math.ceil(len(loader)/4);scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:lr_multiplier(step,steps));scaler=GradScaler('cuda')
    start=5;best=initial['best']
    if resume:
        state=torch.load(output/'latest.pth',map_location='cpu',weights_only=False)
        if state.get('extension')!=proof or state['attributes']!=val.attributes:raise ValueError('Continuation resume provenance mismatch')
        start=state['epoch'];best=state['best'];restore(state,model,opt,scheduler,scaler,generator)
    else:
        if initial['attributes']!=val.attributes:raise ValueError('Attribute order changed')
        restore(initial,model,opt,scheduler,scaler,generator)
        write_json(output/'manifest.json',dict(proof=proof,action=action,parent_evidence=initial['evidence']))
        if action=='train':
            best_state['extension']=proof;atomic_save(best_state,output/'best.pth')
    del initial,best_state
    if scheduler.last_epoch!=start*steps:raise ValueError('Scheduler step count does not match epoch; cannot reset LR schedule')
    if action=='smoke':
        before_lr=opt.param_groups[0]['lr'];before_step=scheduler.last_epoch
        before=validate(model,val_loader,device,limit=2)
        # Reuse the tested production loop for one real accumulated optimizer step.
        torch.cuda.reset_peak_memory_stats()
        result=train_epoch(model,criterion,loader,opt,scheduler,scaler,spec,device,5,limit=4)
        if scheduler.last_epoch!=before_step+1 or result['scaler_skips']:raise ValueError('Resume optimizer/scheduler did not advance exactly once')
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(generator),epoch=5,best=best,evidence=proof,attributes=val.attributes,diagnostic_only=True)
        atomic_save(payload,output/'diagnostic.pth')
        expected=validate(model,val_loader,device,limit=2)
        saved=torch.load(output/'diagnostic.pth',map_location='cpu',weights_only=False);restore(saved,model,opt,scheduler,scaler,generator)
        actual=validate(model,val_loader,device,limit=2)
        if actual!=expected:raise ValueError('GPU resume checkpoint parity failed')
        peak=torch.cuda.max_memory_reserved();total=torch.cuda.get_device_properties(0).total_memory
        if peak>.85*total:raise MemoryError('Less than 15% VRAM headroom')
        write_json(output/'resume_gate.json',dict(state='PASS',proof=proof,parent_epoch=5,lr_before=before_lr,lr_after=opt.param_groups[0]['lr'],scheduler_step_before=before_step,scheduler_step_after=scheduler.last_epoch,peak_reserved=peak,headroom=1-peak/total,checkpoint_parity=True,note='Diagnostic update discarded; real continuation restarts exactly from parent epoch 5'))
        return
    if not 5<=start<30:raise ValueError('No authorized remaining epochs')
    write_json(output/'status.json',dict(state='RUNNING',completed_epochs=start,maximum_epochs=30,parent_pilot_epochs=5))
    for epoch in range(start,30):
        result=train_epoch(model,criterion,loader,opt,scheduler,scaler,spec,device,epoch)
        metrics=validate(model,val_loader,device);score=metrics['metrics']['par']['mA'];improved=score>best;best=max(best,score)
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(generator),epoch=epoch+1,best=best,evidence=proof,extension=proof,attributes=val.attributes)
        atomic_save(state,output/'latest.pth')
        if improved:atomic_save(state,output/'best.pth')
        write_json(output/f'epoch{epoch+1:02d}.json',dict(training=result,validation=metrics,lr=opt.param_groups[0]['lr']))
        write_json(output/'status.json',dict(state='RUNNING',completed_epochs=epoch+1,maximum_epochs=30,parent_pilot_epochs=5))
    write_json(output/'status.json',dict(state='TRAIN_COMPLETE',completed_epochs=30,maximum_epochs=30,parent_pilot_epochs=5,additional_epochs=25,not_eopar=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--output',required=True);p.add_argument('--cpu-report',required=True);p.add_argument('--validation-complete',required=True);p.add_argument('--action',choices=['smoke','train'],required=True);p.add_argument('--resume',action='store_true');p.add_argument('--mode',choices=['clean','mixed'],default='clean');a=p.parse_args()
    try:run(a.pilot,a.output,a.cpu_report,a.validation_complete,a.action,a.resume,a.mode)
    except Exception as e:
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True);status=out/'status.json';old=json.loads(status.read_text()) if status.exists() else {};write_json(status,dict(old,state='FAILED',error=repr(e)));raise
