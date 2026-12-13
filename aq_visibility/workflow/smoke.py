"""Real CUDA backbone diagnostics on synthetic tensors; never scientific supervision."""
import argparse
import json
import os
from pathlib import Path
import torch
from aq_visibility.workflow.protocol import resolve, dump, source_hashes, sha
from aq_visibility.workflow.run import objective, seed_all
from aq_visibility.losses.climpar_loss import CLIMPPARLoss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',default='C3'); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--vision-weights',required=True)
    p.add_argument('--output',required=True); p.add_argument('--pretrained-lock',required=True)
    p.add_argument('--pkl',required=True)
    a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    cfg=resolve(a.variant,vmamba_pretrained_path=a.vision_weights)
    from aq_visibility.workflow.data import load_split
    _,attrs,_=load_split(a.pkl)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    from aq_visibility.workflow.model import build_model
    lock=json.loads(Path(a.pretrained_lock).read_text())
    for path,expected in lock.items():
        if sha(path)!=expected: raise ValueError(f'Pretrained mismatch: {path}')
    model=build_model(cfg).cuda().train()
    if not set(model.pretrained_files.values()).issubset(set(lock.values())): raise ValueError('Unverified weights')
    seed_all(42)
    # Artificial tensor labels exclusively test graph/AMP; never exported as dataset annotations.
    n=a.batch_size
    b=dict(img_clean=torch.randn(n,3,448,448,device='cuda'),domain_token=torch.zeros(n,32,768,device='cuda'),
        labels=torch.randint(0,2,(n,57),device='cuda').float(),vis_target=torch.full((n,57),.5,device='cuda'),
        vis_valid=torch.ones(n,57,device='cuda'),consist_mask=torch.ones(n,57,device='cuda'))
    b['img_occ']=b['img_clean'].clone(); b['img_occ'][:,:,150:250]=0
    criterion=CLIMPPARLoss(config=cfg).cuda()
    with torch.amp.autocast('cuda'):
        loss,parts=objective(model,b,criterion,attrs,cfg)
    loss.backward()
    checks={}
    for group in ('query_decoder','query_heads.attr_head','query_heads.vis_head','ms_tokenizer','mlp_head'):
        ps=[p for n,p in model.named_parameters() if n.startswith(group+'.') and p.requires_grad]
        if ps:
            checks[group]=bool(all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
                               and any(p.grad.abs().sum()>0 for p in ps if p.grad is not None))
    frozen=[p for p in model.parameters() if not p.requires_grad]
    checks['frozen_no_gradient']=all(p.grad is None for p in frozen)
    checks['frozen_eval']=not model.vision_encoder.backbone.training and not model.text_encoder.backbone.training
    checks['finite_loss']=bool(torch.isfinite(loss))
    model.eval()
    with torch.no_grad(),torch.amp.autocast('cuda'):
        z,features=model(b['img_clean'],b['domain_token'],attrs)
        checks['logit_shape']=list(z.shape)==[n,57]
        if cfg.use_attr_queries: checks['query_shape']=list(features['query_feats'].shape)==[n,57,768]
        if cfg.use_multiscale: checks['multiscale_tokens']=features['ms_num_tokens']==160
    report=dict(kind='synthetic_tensor_diagnostic_only',variant=a.variant,batch_size=n,checks=checks,passed=all(checks.values()),
        losses={k:float(v.detach()) for k,v in parts.items()},peak_vram_bytes=torch.cuda.max_memory_allocated(),
        pretrained=model.pretrained_files,source=source_hashes(Path(__file__).resolve().parents[2]),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    dump(a.output,report); print(json.dumps(report,indent=2))
    if not report['passed']: raise SystemExit(2)

if __name__=='__main__': main()
