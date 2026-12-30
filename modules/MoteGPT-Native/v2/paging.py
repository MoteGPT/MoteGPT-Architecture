"""Bounded sparse embedding prototype. Absent rows return zero in eval."""
import torch
from torch import nn


class PagedMemory(nn.Module):
    def __init__(self,bits=23,width=64,page_bits=9,max_pages=1024):
        super().__init__()
        if not (type(bits) is type(width) is type(page_bits) is type(max_pages) is int
                and 1<=page_bits<=bits<=23 and 1<=width<=256 and 1<=max_pages<=1024):
            raise ValueError("Unsupported paged-memory dimensions")
        self.count=1<<bits
        self.size=1<<page_bits
        self.width=width
        self.max_pages=min(max_pages,self.count//self.size,max(1,(128*1024**2)//(4*self.size*self.width)))
        self.pages=nn.ModuleDict()
        self.register_buffer("_device",torch.empty(0),persistent=False)

    def _indices(self,indices):
        if not isinstance(indices,torch.Tensor) or indices.dtype!=torch.long or indices.numel()>1048576:
            raise ValueError("PagedMemory expects a bounded int64 tensor")
        return indices.to(self._device.device).remainder(self.count)

    def allocate(self,indices):
        pages=(self._indices(indices).flatten()//self.size).unique().tolist()
        missing=[str(p) for p in pages if str(p) not in self.pages]
        if len(self.pages)+len(missing)>self.max_pages:
            raise ValueError("PagedMemory physical budget exhausted")
        added=[]
        for key in missing:
            m=nn.Embedding.from_pretrained(torch.zeros(self.size,self.width,device=self._device.device),freeze=False,sparse=True)
            self.pages[key]=m
            added.append(m.weight)
        return added

    def forward(self,indices):
        flat=self._indices(indices).flatten()
        pages=flat//self.size
        result=torch.zeros(len(flat),self.width,device=self._device.device,dtype=self._device.dtype)
        for page in pages.unique().tolist():
            key=str(page)
            if key not in self.pages:
                if self.training:raise RuntimeError("Allocate and register page parameters before training")
                continue
            rows=torch.where(pages==page)[0]
            result.index_copy_(0,rows,self.pages[key](flat[rows]%self.size).to(result.dtype))
        return result.view(*indices.shape,self.width)
