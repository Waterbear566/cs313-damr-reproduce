"""Run the E3b DCdetector paper-guided adapter from repository root."""
import torch
import torch.nn.functional as F
from baselines._shared_runner import base_parser,run_adapter
from baselines.DCdetector.model import DCdetectorAdapter
MODEL='DCdetector'
def loss_fn(model,x,args):
    z,_,_=model(x); sim=z@z.T; target=torch.arange(len(z),device=z.device)
    # Instance-discrimination contrastive objective; avoid a degenerate constant embedding.
    if len(z)<2: return (1-(z*z).sum(-1)).mean()
    sim=sim/0.1; sim=sim.masked_fill(torch.eye(len(z),device=z.device,dtype=torch.bool),-1e4)
    # Positive is a lightly perturbed second view of the same window.
    z2,_,_=model(x+0.01*torch.randn_like(x)); pos=(z*z2).sum(-1)/0.1
    logits=torch.cat([pos[:,None],sim],dim=1)
    return F.cross_entropy(logits,torch.zeros(len(z),dtype=torch.long,device=z.device))
def score_fn(model,x,args):
    z,_,_=model(x); z2,_,_=model(torch.roll(x,shifts=1,dims=1))
    return 1-F.cosine_similarity(z,z2,dim=-1)
if __name__=='__main__':
    a=base_parser('DCdetector dual-attention contrastive baseline').parse_args()
    a.d_model=max(32,a.d_model); a.d_model=(a.d_model+3)//4*4
    run_adapter(MODEL,DCdetectorAdapter,loss_fn,score_fn,a)
