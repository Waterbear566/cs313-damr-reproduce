"""Run MtsCID coarse-grained dependency adapter."""
import torch
import torch.nn.functional as F
from baselines._shared_runner import base_parser,run_adapter
from baselines.MtsCID.model import MtsCIDAdapter
MODEL='MtsCID'
def loss_fn(model,x,args):
    rec,h,v=model(x); recon=F.mse_loss(rec,x)
    # Encourage stable coarse representations across adjacent temporal crops.
    h1=F.normalize(h.mean(1),dim=-1); v1=F.normalize(v.mean(1),dim=-1)
    dep=1-F.cosine_similarity(h1,v1,dim=-1).mean()
    return recon+0.05*dep
def score_fn(model,x,args):
    rec,h,v=model(x); err=(rec-x).pow(2).mean((1,2))
    dep=1-F.cosine_similarity(F.normalize(h.mean(1),dim=-1),F.normalize(v.mean(1),dim=-1),dim=-1)
    return err+0.05*dep
if __name__=='__main__':
    a=base_parser('MtsCID coarse-grained intra/inter-variate dependency baseline').parse_args()
    a.d_model=max(32,a.d_model); a.d_model=(a.d_model+3)//4*4
    run_adapter(MODEL,MtsCIDAdapter,loss_fn,score_fn,a)
