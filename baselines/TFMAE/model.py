"""Compact TFMAE-style temporal/frequency masked autoencoder.
Independent adapter following the dual temporal-frequency masked AE design.
"""
import torch
from torch import nn
import torch.nn.functional as F
class Encoder(nn.Module):
    def __init__(self,d,heads=4,layers=2,dropout=.1):
        super().__init__(); self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d,heads,d*2,dropout,batch_first=True,norm_first=True,activation='gelu') for _ in range(layers)])
        self.attn=nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        for layer in self.layers: x=layer(x)
        _,a=self.attn(x,x,x,need_weights=True,average_attn_weights=False)
        return self.norm(x),a
class TFMAEAdapter(nn.Module):
    def __init__(self,n_sensor,win_size=60,d_model=64,dropout=.1):
        super().__init__(); self.embed=nn.Linear(n_sensor,d_model); self.mask_token=nn.Parameter(torch.zeros(1,1,d_model))
        self.tem=Encoder(d_model,4,2,dropout); self.fre=Encoder(d_model,4,2,dropout)
        self.tem_dec=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Linear(d_model,n_sensor))
        self.fre_dec=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Linear(d_model,n_sensor))
    def forward(self,x):
        e=self.embed(x); b,t,d=e.shape
        # Temporal masking: hide contiguous random positions; frequency masking: suppress low-amplitude bins.
        nmask=max(1,t//3); idx=torch.randperm(t,device=x.device)[:nmask]
        et=e.clone(); et[:,idx,:]=self.mask_token
        ft=torch.fft.rfft(e.transpose(1,2),dim=-1); mag=ft.abs(); q=torch.quantile(mag,.35,dim=-1,keepdim=True)
        ft=torch.where(mag<q,torch.zeros_like(ft),ft); ef=torch.fft.irfft(ft,n=t,dim=-1).transpose(1,2)
        ht,at=self.tem(et); hf,af=self.fre(ef)
        rt=self.tem_dec(ht); rf=self.fre_dec(hf)
        return rt,rf,ht.mean(1),hf.mean(1),at,af
