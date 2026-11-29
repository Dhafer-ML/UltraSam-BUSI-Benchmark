
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmpretrain.models.backbones import ViTSAM
from mmpretrain.registry import MODELS

class LoRAQKV(nn.Module):
    def __init__(self,linear,rank=4,alpha=4.0,dropout=0.0):
        super().__init__()
        if linear.out_features!=3*linear.in_features: raise ValueError('Expected SAM qkv Linear')
        self.in_features=linear.in_features; self.out_features=linear.out_features; self.embed_dim=linear.in_features
        self.rank=int(rank); self.alpha=float(alpha); self.scaling=self.alpha/self.rank
        self.weight=nn.Parameter(linear.weight.detach().clone(),requires_grad=False)
        if linear.bias is not None: self.bias=nn.Parameter(linear.bias.detach().clone(),requires_grad=False)
        else: self.register_parameter('bias',None)
        self.dropout=nn.Dropout(float(dropout)) if dropout>0 else nn.Identity()
        self.lora_A_q=nn.Linear(self.in_features,self.rank,bias=False); self.lora_B_q=nn.Linear(self.rank,self.embed_dim,bias=False)
        self.lora_A_v=nn.Linear(self.in_features,self.rank,bias=False); self.lora_B_v=nn.Linear(self.rank,self.embed_dim,bias=False)
        nn.init.kaiming_uniform_(self.lora_A_q.weight,a=math.sqrt(5)); nn.init.zeros_(self.lora_B_q.weight)
        nn.init.kaiming_uniform_(self.lora_A_v.weight,a=math.sqrt(5)); nn.init.zeros_(self.lora_B_v.weight)
    def forward(self,x):
        base=F.linear(x,self.weight,self.bias); d=self.embed_dim
        q,k,v=base[...,:d],base[...,d:2*d],base[...,2*d:]
        xx=self.dropout(x)
        dq=self.lora_B_q(self.lora_A_q(xx))*self.scaling
        dv=self.lora_B_v(self.lora_A_v(xx))*self.scaling
        return torch.cat([q+dq,k,v+dv],dim=-1)

@MODELS.register_module(force=True)
class LoRAViTSAM(ViTSAM):
    def __init__(self,lora_rank=4,lora_alpha=4.0,lora_dropout=0.0,**kwargs):
        super().__init__(**kwargs)
        replaced=0
        for layer in self.layers:
            old=layer.attn.qkv
            if not isinstance(old,nn.Linear): raise TypeError(type(old))
            layer.attn.qkv=LoRAQKV(old,lora_rank,lora_alpha,lora_dropout); replaced+=1
        if replaced!=12: raise RuntimeError(f'Expected 12 qkv layers, got {replaced}')
        self.lora_replaced_qkv_layers=replaced
        for name,p in self.named_parameters(): p.requires_grad=('lora_' in name)
