"""Separate-process peak RSS, not used as latency evidence."""
from run_utils import *
import argparse,resource,dataclasses,statistics
import psutil

def hwm():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def main():
    a=argparse.ArgumentParser();a.add_argument('--arm',choices=('baseline','candidate'),required=True);a.add_argument('--mode',choices=('lora','qlora'),default='lora');a.add_argument('--micro',type=int,default=1);a.add_argument('--p',type=int,default=768);a.add_argument('--b',type=int,default=8);a.add_argument('--out',required=True,type=Path);args=a.parse_args();assert not args.out.exists()
    cur=psutil.Process();st=state(seed=841,mode=args.mode,micro=args.micro);data=rows(args.p,args.b,seed=979);before_hwm=hwm();before_rss=cur.memory_info().rss/(2**20)
    x=step(st,data,args.arm);after_hwm=hwm();after_rss=cur.memory_info().rss/(2**20)
    result=dict(profile=p.PROFILE,code_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),arm=args.arm,mode=args.mode,micro=args.micro,prefix=args.p,batch=args.b,before_peak_mib=before_hwm,after_peak_mib=after_hwm,peak_increase_mib=after_hwm-before_hwm,before_rss_mib=before_rss,after_rss_mib=after_rss,loss=x[0][0],targets=x[0][1],stats=None if x[1] is None else dataclasses.asdict(x[1]),scope='fresh Linux process peak RSS includes Torch/imports/model/optimizer allocations, not isolated activation memory')
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
