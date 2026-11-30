"""Compact MtsCID-style dual network for coarse intra/inter-variate dependencies.
This adapter is an independent paper-guided implementation, not the authors' full code port.
"""
import math, torch
from torch import nn
import torch.nn.functional as F
class MtsCIDAdapter(nn.Module):
    def __init__(self,n_sensor,win_size=60,d_model=64,dropout=.1):
        super().__init__(); self.n_sensor=n_sensor; self.win_size=win_size; self.d=d_model
        self.tem_embed=nn.Linear(n_sensor,d_model)
        self.tem_blocks=nn.ModuleList([nn.TransformerEncoderLayer(d_model,4,d_model*2,dropout,batch_first=True,norm_first=True,activation='gelu') for _ in range(2)])
        self.var_conv=nn.Sequential(nn.Conv1d(win_size,d_model,kernel_size=3,padding=1),nn.GELU(),nn.Conv1d(d_model,d_model,kernel_size=3,padding=1),nn.GELU())
        pos=torch.arange(n_sensor).float().unsqueeze(1); div=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        proto=torch.zeros(n_sensor,d_model); proto[:,0::2]=torch.sin(pos*div); proto[:,1::2]=torch.cos(pos*div[:proto[:,1::2].shape[1]])
        self.register_buffer('prototypes',proto)
        self.var_gate=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Linear(d_model,d_model))
        self.decoder=nn.Sequential(nn.Linear(d_model*2,d_model),nn.GELU(),nn.Linear(d_model,n_sensor))
    def forward(self,x): # B,T,C
        h=self.tem_embed(x)
        for layer in self.tem_blocks: h=layer(h)
        # Channel tokens aggregate coarse temporal behavior, then interact with sinusoidal prototypes.
        v=self.var_conv(x).transpose(1,2) # B,C,D
        p=self.prototypes.unsqueeze(0).expand(x.size(0),-1,-1)
        v=self.var_gate(v+p)
        vg=v.mean(1,keepdim=True).expand(-1,x.size(1),-1)
        rec=self.decoder(torch.cat([h,vg],dim=-1))
        return rec,h,v
