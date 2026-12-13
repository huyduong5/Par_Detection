"""Compare actual FP32, raw FP16 and production GradScaler gradients."""
import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--variant',required=True);p.add_argument('--output',required=True);a=p.parse_args()
release=Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition/eopar/releases/20261103_v3/repo');sys.path.insert(0,str(release))
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.verification.gpu import seed,forward_loss
from eopar.train.run import load_config,build,make_dataset,to_device
seed();cfg=load_config(release/f'eopar/configs/{a.variant}.json');cfg['augment']=False
ds=make_dataset(cfg,'val');make_dataset.attributes=ds.attributes
batch=to_device(next(iter(DataLoader(ds,batch_size=2))),torch.device('cuda'))
model,crit=build(cfg,Path(a.output).parent/'probe_model');model.cuda().eval();crit.cuda()
param=next(x for x in model.parameters() if x.requires_grad)
(loss,_),_=forward_loss(model,crit,batch,cfg,False);loss.backward();ref=param.grad.detach().clone();fp_loss=float(loss.detach());model.zero_grad(set_to_none=True)
report=dict(variant=a.variant,fp32_loss=fp_loss,reference_gradient_norm=float(ref.norm()),modes={})
for scaled in (False,True):
 opt=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg['lr']);scaler=GradScaler('cuda')
 (loss,_),_=forward_loss(model,crit,batch,cfg,True)
 if scaled:scaler.scale(loss).backward();scaler.unscale_(opt)
 else:loss.backward()
 grad=param.grad.detach();diff=grad-ref
 report['modes']['gradscaler' if scaled else 'unscaled']=dict(loss=float(loss.detach()),relative_loss_error=abs(float(loss.detach())-fp_loss)/max(abs(fp_loss),1e-6),relative_gradient_error=float(diff.norm()/ref.norm().clamp_min(1e-6)),max_absolute_error=float(diff.abs().max()),cosine=float(torch.nn.functional.cosine_similarity(grad.flatten(),ref.flatten(),dim=0)),gradient_norm=float(grad.norm()))
 model.zero_grad(set_to_none=True)
Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
