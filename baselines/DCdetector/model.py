"""Paper-guided DCdetector adapter: multi-scale patch and variate attention views.

This is an independent compact reimplementation of the paper's dual-attention,
contrastive representation idea for the group's 60-step window protocol; it is
not a byte-for-byte port of the authors' repository.
"""
import torch
from torch import nn
import torch.nn.functional as F

class AttnBlock(nn.Module):
    def __init__(self,d_model,heads,dropout):
        super().__init__(); self.attn=nn.MultiheadAttention(d_model,heads,dropout=dropout,batch_first=True)
        self.norm1=nn.LayerNorm(d_model); self.ff=nn.Sequential(nn.Linear(d_model,d_model*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model*2,d_model)); self.norm2=nn.LayerNorm(d_model)
    def forward(self,x):
        y,a=self.attn(x,x,x,need_weights=True,average_attn_weights=False)
        x=self.norm1(x+y); x=self.norm2(x+self.ff(x)); return x,a

class DCdetectorAdapter(nn.Module):
    def __init__(self,n_sensor,win_size=60,d_model=64,dropout=.1,patch_sizes=(5,10,15),heads=4):
        super().__init__(); self.patch_sizes=patch_sizes
        self.patch_proj=nn.ModuleDict({str(p):nn.Linear(p,d_model) for p in patch_sizes})
        self.temporal=nn.ModuleList([AttnBlock(d_model,heads,dropout) for _ in patch_sizes])
        self.var_proj=nn.Linear(win_size,d_model); self.var_attn=AttnBlock(d_model,heads,dropout)
        self.out=nn.Sequential(nn.Linear(d_model*2,d_model),nn.GELU(),nn.Linear(d_model,d_model))
    def forward(self,x): # B,T,C
        b,t,c=x.shape; temp_vec=[]; temp_att=[]
        for p,blk in zip(self.patch_sizes,self.temporal):
            z=x.transpose(1,2).reshape(b*c,t).unfold(-1,p,p) # B*C,N,p
            z=self.patch_proj[str(p)](z)
            z,a=blk(z); temp_vec.append(z.mean(1).reshape(b,c,-1).mean(1)); temp_att.append(a)
        tv=torch.stack(temp_vec).mean(0)
        v=self.var_proj(x.transpose(1,2)); v,va=self.var_attn(v)
        vv=v.mean(1)
        z=self.out(torch.cat([tv,vv],dim=-1)); z=F.normalize(z,dim=-1)
        return z,temp_att,va
