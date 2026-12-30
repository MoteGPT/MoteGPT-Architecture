"""Frozen V2, causal next-token test. No optimizers, file retrieval or tuned thresholds."""
import json
from pathlib import Path
import torch
from .long_loss import sequence
from .stream import StreamingRequest,Engine25,Profile
from .phrase_memory import PhraseMemory,mix
from v25.architecture import load_reviewed

@torch.inference_mode()
def run(long=False):
    length=65536 if long else 8192
    offsets=(3034512,29467361) if long else (352662,5110062,13865252,18865077,26544357,33279050)
    model=load_reviewed('cuda')
    engine=Engine25(model,Profile())
    results=[]
    for offset in offsets:
        ids,stamp=sequence(offset,length,'cuda')
        src=ids[0].tolist()
        memory=PhraseMemory()
        request=StreamingRequest(model,length,2,'mixed',engine.bank)
        total=dict(offset=offset,sha=stamp,n=length,used=0,base=0,augmented=0,fixed=0,lost=0,nll=0.,augmented_nll=0.)
        with engine.autocast():
            for i in range(0,length,256):
                h=request.feed(ids[:,i:i+256],last_only=False)
                scores=model.head(h[0]).float()
                rows=[]
                for token in src[i:i+256]:
                    memory.push(token)
                    rows.append(memory.distribution())
                total['used']+=sum(bool(w) for w in rows)
                aug=mix(scores,rows)
                gold=ids[0,i+1:i+257]
                baseline=scores.log_softmax(-1)
                a=baseline.argmax(-1)==gold
                b=aug.argmax(-1)==gold
                total['base']+=int(a.sum())
                total['augmented']+=int(b.sum())
                total['fixed']+=int((~a&b).sum())
                total['lost']+=int((a&~b).sum())
                total['nll']-=baseline.gather(1,gold[:,None]).sum().item()/length
                total['augmented_nll']-=aug.gather(1,gold[:,None]).sum().item()/length
        print(offset,total['fixed'],total['lost'],round(total['nll'],4),round(total['augmented_nll'],4),flush=True)
        results.append(total)
    name='phrase64.json' if long else 'phrase.json'
    Path(__file__).with_name('results').joinpath(name).write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--long',action='store_true')
    run(parser.parse_args().long)
