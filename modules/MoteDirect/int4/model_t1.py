"""Matched-parameter baseline causal SDPA and Mote-hybrid microdecoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F

VOCAB=256
WIDTH=96
HEADS=4
LAYERS=3
CONTEXT=128
FF=192
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(WIDTH,3*WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,WIDTH,bias=False)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(x).view(b,t,3,HEADS,d//HEADS).unbind(2)
        y=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True)
        return self.out(y.transpose(1,2).reshape(b,t,d))
class CausalGate(nn.Module):
    """Three causal taps (now, -1, -3), per-channel gate, pointwise output.
    No Python time loop, no quadratic attention matrix in this layer.
    """
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(WIDTH,2*WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,WIDTH,bias=False)
        self.taps=nn.Parameter(torch.tensor([1.,.25,.25])[:,None].repeat(1,WIDTH))
    def forward(self,x):
        value,gate=self.inp(x).chunk(2,dim=-1)
        padded=F.pad(value,(0,0,3,0))
        length=value.shape[1]
        z=self.taps[0]*value + self.taps[1]*padded[:,2:2+length] + self.taps[2]*padded[:,:length]
        return self.out(z*torch.sigmoid(gate))
class Block(nn.Module):
    def __init__(self,local=False):
        super().__init__()
        self.norm=nn.RMSNorm(WIDTH)
        self.mixer=CausalGate() if local else Attention()
        self.norm2=nn.RMSNorm(WIDTH)
        # Match baseline's 1×WIDTH² saved by local projections.
        hidden=FF+(WIDTH//3 if local else 0)
        self.up=nn.Linear(WIDTH,hidden*2,bias=False)
        self.down=nn.Linear(hidden,WIDTH,bias=False)
    def forward(self,x):
        x=x+self.mixer(self.norm(x))
        a,b=self.up(self.norm2(x)).chunk(2,dim=-1)
        return x+self.down(F.silu(a)*b)
class MicroDecoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        if variant not in ("transformer","mote-hybrid"):raise ValueError("Unknown micro variant")
        self.embed=nn.Embedding(VOCAB,WIDTH)
        self.blocks=nn.ModuleList([Block(local=variant=="mote-hybrid" and i==1) for i in range(LAYERS)])
        self.norm=nn.RMSNorm(WIDTH)
        pos=torch.arange(CONTEXT,dtype=torch.float32)[:,None]
        freq=torch.exp(torch.arange(0,WIDTH,2,dtype=torch.float32)*(-math.log(10000)/WIDTH))
        pe=torch.empty(CONTEXT,WIDTH);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
        self.register_buffer("pos",pe,persistent=False)
        self.apply(self.init)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
    def hidden(self,tokens):
        x=self.embed(tokens)+.1*self.pos[:tokens.shape[1]]
        for layer in self.blocks:x=layer(x)
        return self.norm(x)
    def forward(self,tokens,all_logits=False):
        h=self.hidden(tokens)
        return F.linear(h if all_logits else h[:,-1],self.embed.weight)
