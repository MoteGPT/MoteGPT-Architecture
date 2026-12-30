"""Request-local causal interpolation with observed continuations of a suffix."""
from collections import Counter,deque
from math import log
import torch

class PhraseMemory:
    """Bound the work per token even when one phrase repeats thousands of times."""
    def __init__(self):
        self.history=[]
        self.entries={}

    def push(self,token):
        h=self.history
        if token in (30000,30001,30002):
            self.entries.clear()
            h.clear()
        if len(h)>=2:
            key=(h[-2],h[-1])
            self.entries.setdefault(key,deque(maxlen=32)).append(len(h))
        h.append(token)

    def distribution(self):
        h=self.history
        if len(h)<3:return {}
        best=2
        counts=Counter()
        for i in self.entries.get((h[-2],h[-1]),()):
            n=2
            while n<min(16,i) and h[i-n-1]==h[-n-1]:n+=1
            if n>best:
                best=n
                counts.clear()
            if n==best:counts[h[i]]+=1
        if best<3:return {}
        support=sum(counts.values())
        # Longer matches and consistent continuations earn a larger share.
        confidence=max(counts.values())/(support+1)
        weight=min(.85,(best-2)/(best+2)*confidence)
        return {token:weight*number/support for token,number in counts.items()}

    def predict(self,scores):
        weights=self.distribution()
        if not weights:return scores
        return mix(scores,[weights])

def mix(scores,rows):
    """Return log probabilities. Keys only come from the already observed prefix."""
    index=[];tokens=[];values=[]
    for i,weights in enumerate(rows):
        for token,mass in weights.items():
            index.append(i);tokens.append(token);values.append(mass)
    out=scores.float().log_softmax(-1)
    if not values:return out
    decay=out.new_tensor([log(1-sum(row.values())) for row in rows])
    out=out+decay[:,None]
    ii=torch.tensor(index,device=out.device)
    jj=torch.tensor(tokens,device=out.device)
    out[ii,jj]=torch.logaddexp(out[ii,jj],out.new_tensor(values).log())
    return out
