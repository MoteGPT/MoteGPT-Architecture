"""Fresh Linux process memory and isolated forward timing."""
import argparse, json, statistics, time, resource
from motememory import *
a=argparse.ArgumentParser();a.add_argument('--arm',choices=['dense','memory'],required=True);a.add_argument('--checkpoint',required=True);a.add_argument('--batch',type=int,default=256);args=a.parse_args()
with np.load(args.checkpoint,allow_pickle=False) as z:p=dict(z)
r=np.random.default_rng(42);x=r.integers(0,256,size=(args.batch,4),dtype=np.int64)
for _ in range(32):forward(p,x,args.arm)
times=[]
for j in range(7):
    t=time.perf_counter()
    for i in range(128):forward(p,x,args.arm)
    times.append((time.perf_counter()-t)/128*1000)
print(json.dumps({'arm':args.arm,'batch':args.batch,'forward_ms':times,'median_ms':statistics.median(times),'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'parameter_payload_bytes':sum(v.nbytes for v in p.values())}))
