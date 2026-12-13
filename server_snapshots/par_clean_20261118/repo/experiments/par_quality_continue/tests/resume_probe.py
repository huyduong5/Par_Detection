import argparse,math
from pathlib import Path
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.tests.test_interventions_extended import Images
from eopar.tests.test_verification import criterion
from eopar.train.runtime import capture_rng,atomic_save
from experiments.par_quality_train.tests.resume_probe import Model
from experiments.par_quality_train.run import QualityDataset,train_epoch
from experiments.par_quality_continue.run import restore,lr_multiplier
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['clean','mixed'],default='clean');p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
 torch.manual_seed(42);g=torch.Generator().manual_seed(42);ds=QualityDataset(Images(),a.mode,'train',size=32);loader=DataLoader(ds,batch_size=5,shuffle=True,generator=g,num_workers=0)
 model=Model();crit=criterion();crit.lambda_v=0;crit.lambda_c=0;crit.use_visibility=False
 opt=torch.optim.AdamW(model.parameters(),lr=.001);steps=math.ceil(len(loader)/4);sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:lr_multiplier(step,steps));scaler=GradScaler('cpu',enabled=False);start=0
 if a.resume:
  state=torch.load(a.out,weights_only=False);restore(state,model,opt,sch,scaler,g);start=state['epoch']
 for epoch in range(start,a.epochs):train_epoch(model,crit,loader,opt,sch,scaler,{'grad_accum':4},torch.device('cpu'),epoch)
 atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(g),epoch=a.epochs),a.out)
