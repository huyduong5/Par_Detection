"""Fresh-process deterministic CPU fixture for the production quality trainer."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.tests.test_interventions_extended import Images
from eopar.tests.test_verification import criterion
from eopar.train.runtime import atomic_save,capture_rng,restore_rng
from experiments.par_quality_train.run import QualityDataset,train_epoch

class Model(nn.Module):
    def __init__(self):super().__init__();self.linear=nn.Linear(3,5)
    def forward(self,x,t,a):return {'attr_logits':self.linear(x.mean((2,3)))}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.manual_seed(42);g=torch.Generator().manual_seed(42)
    model=Model();crit=criterion();crit.use_visibility=False;crit.lambda_c=0;crit.lambda_v=0
    ds=QualityDataset(Images(),'mixed','train',size=32)
    loader=DataLoader(ds,batch_size=5,shuffle=True,generator=g,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=.001);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1/(1+i*.01));scaler=GradScaler('cpu',enabled=False);start=0
    if a.resume:
        s=torch.load(a.out,weights_only=False);model.load_state_dict(s['model']);opt.load_state_dict(s['opt']);sched.load_state_dict(s['scheduler']);scaler.load_state_dict(s['scaler']);restore_rng(s['rng'],g);start=s['epoch']
    for e in range(start,a.epochs):train_epoch(model,crit,loader,opt,sched,scaler,{'grad_accum':4},torch.device('cpu'),e)
    atomic_save(dict(model=model.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),rng=capture_rng(g),epoch=a.epochs),a.out)
