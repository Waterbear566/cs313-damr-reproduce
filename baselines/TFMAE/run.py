"""Run TFMAE temporal-frequency masked autoencoder adapter."""
import torch
import torch.nn.functional as F
from baselines._shared_runner import base_parser,run_adapter
from baselines.TFMAE.model import TFMAEAdapter
MODEL='TFMAE'
def loss_fn(model,x,args):
    rt,rf,zt,zf,_,_=model(x)
    rec=F.mse_loss(rt,x)+F.mse_loss(rf,x)
    # Contrastive alignment of temporal/frequency representations.
    zt=F.normalize(zt,dim=-1); zf=F.normalize(zf,dim=-1)
    align=1-(zt*zf).sum(-1).mean()
    return rec+0.1*align
def score_fn(model,x,args):
    rt,rf,zt,zf,_,_=model(x)
    rec=((rt-x).pow(2).mean((1,2))+(rf-x).pow(2).mean((1,2)))/2
    dis=1-F.cosine_similarity(zt,zf,dim=-1)
    return rec+0.1*dis
if __name__=='__main__':
    a=base_parser('TFMAE temporal-frequency masked autoencoder baseline').parse_args()
    a.d_model=max(32,a.d_model); a.d_model=(a.d_model+3)//4*4
    run_adapter(MODEL,TFMAEAdapter,loss_fn,score_fn,a)
