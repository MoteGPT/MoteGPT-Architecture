"""Prefix-invariant backbone segmentation. Never infer geometry from future length."""
import torch

FIRST=2048
WINDOW=1024
OVERLAP=256
MAX_MEMORY=16384
PROFILE="prefix2048-1024-256-v2"


def intervals(length,window=WINDOW,overlap=OVERLAP,first=FIRST):
    if not 1<=length<=MAX_MEMORY or not 1<=first<=2048 or not 1<=window<=2048 or not 0<=overlap<min(first,window) or window+overlap>2048:
        raise ValueError("Invalid segmented context")
    # The first full-capacity native prefix is always intact, independent of
    # a hidden teacher-forced suffix or requested generation budget.
    result=[(0,0,min(length,first))]
    result.extend((start-overlap,start,min(length,start+window)) for start in range(first,length,window))
    return result


def segment_start(position,window=WINDOW,first=FIRST):
    if position<0:
        raise ValueError("Negative position")
    return 0 if position<first else first+(position-first)//window*window


def cache_capacity(start,window=WINDOW,overlap=OVERLAP,first=FIRST):
    return first if start==0 else window+overlap


def hidden(backbone,ids,*,force=False,window=WINDOW,overlap=OVERLAP,first=FIRST,stop=None):
    if ids.ndim!=2:
        raise ValueError("Expected token matrix")
    length=ids.size(1)
    if force and first==FIRST:
        # Explicit test/research geometry; production always uses FIRST.
        first=window
    pieces=[]
    for lo,start,hi in intervals(length,window,overlap,first):
        if stop is not None: stop()
        h=backbone(ids[:,lo:hi],2)[0]
        pieces.append(h[:,start-lo:])
    return pieces[0] if len(pieces)==1 else torch.cat(pieces,1)
