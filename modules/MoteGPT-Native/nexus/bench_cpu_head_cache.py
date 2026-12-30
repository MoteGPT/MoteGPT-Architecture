"""Small repeat-vs-unique native training comparison. Generated fixtures; no model-quality claims."""
import json, statistics, time
import torch
from .test_cpu_head_cache import make,do,deep_eq,state
from .fixture import base

def examples(repeats):
    p=base.prompt("Return code.","Value=green. "+(" text"*76))
    rows=[(p+[i+5,7376,30001], len(p)) for i in range(10)]
    return rows,([rows[0]]*10 if repeats else rows)

def arm(repeats,cache):
    src,usage=examples(repeats)
    st=make(src,1024**2 if cache else None);e=st[3]
    # One unmeasured identical call on a row outside admission; all ten measured rows start cold.
    do(st,[(list(src[0][0]),src[0][1])])
    times=[]; consumed=targets=0
    for row in usage:
        a=time.perf_counter(); _,t=do(st,[row]);times.append(time.perf_counter()-a)
        consumed+=len(row[0])-1;targets+=t
    elapsed=sum(times)
    return st,dict(elapsed_s=elapsed,examples=len(usage),input_tokens=consumed,assistant_targets=targets,
                   input_tps=consumed/elapsed,assistant_tps=targets/elapsed,
                   cache=e.hidden_cache.stats() if cache else None)

def main():
    torch.set_num_threads(1);out={}
    for repeated in (True,False):
        record=[]
        for order in ((False,True),(True,False),(False,True)):
            opts={}
            for flag in order:opts[flag]=arm(repeated,flag)
            assert deep_eq(state(opts[False][0]),state(opts[True][0]))
            record.append({"reference":opts[False][1],"cached":opts[True][1]})
        out["repeat" if repeated else "unique"]=record
    print(json.dumps({"torch":str(torch.__version__),"threads":1,"runs":out},sort_keys=True))
if __name__=="__main__":main()
