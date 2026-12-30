"""CPU-only generated data, real native Tiny graph and AdamW; never loads user assets."""
import copy, io, json, sys, tempfile, unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import torch
from . import checkpoint_rc as ck, fixture, train_rc as driver
from .cpu_head_cache import CPUHeadCache
from .engine import HiddenCache, StepCancelled, hidden_groups
from .production_engine import optimize_step
from .test_checkpoint_rc import deep_eq

def rows():
    p=fixture.base.prompt("What is the code?","Code=violet.")
    q=fixture.base.prompt("Copy the value exactly.","Value=green. "+(" text"*32))
    return [(p+[5,7376,30001],len(p)),(q+[19,15,7376,30001],len(q))]

def make(source,limit=None):
    n,h,o,e,c=fixture.create("head","source")
    e.backbone_mode="reference"
    c["checkpoint_contract"]=ck.CONTRACT
    if limit is not None:
        e.hidden_cache=CPUHeadCache(n,e,source,limit)
        c["cpu_frozen_cache"]=e.hidden_cache.receipt()
    return n,h,o,e,c

def do(s,rs,stop=None):
    n,h,o,e,_=s
    rng=torch.get_rng_state().clone()
    result=optimize_step(n,h,o,rs,"cpu",e,stop)
    if not torch.equal(rng,torch.get_rng_state()):raise AssertionError("FP32 head reference consumed RNG")
    return result

def state(st):
    n,h,o,_,_=st
    return (n.state_dict(),h.state_dict(),tuple(p.grad for p in (*n.parameters(),*h.parameters())),
            o.state_dict(),getattr(o,"_nexus_rc_active_slots",()),torch.get_rng_state())

class CacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_exact_hits_misses_eviction_and_foreign_row_bypass(self):
        src=rows();s=make(src);t=make(src,32768);c=t[3].hidden_cache
        clone=(list(src[0][0]),src[0][1])
        for batch in ([src[0],src[1],src[0]],[src[1],clone],[src[0],src[1]]):
            self.assertEqual(do(s,batch),do(t,batch))
            self.assertTrue(deep_eq(state(s),state(t)))
        self.assertEqual((c.hits,c.misses,c.bypassed),(4,2,1))
        with c.step(t[0],t[3],"cpu"):
            for row in src:
                reference,_=hidden_groups(s[0],[row],"cpu",s[3])
                self.assertTrue(torch.equal(c.get(row),reference[0]))
        cap=max((len(r[0])-1)*24*4 for r in src)
        u=make(src,cap)
        do(u,[src[0],src[1],src[0]])
        c=u[3].hidden_cache
        self.assertEqual((c.evicted,c.hits,c.misses),(2,0,3))
        self.assertLessEqual(c.bytes,cap)

    def test_source_geometry_runtime_row_mutations_refused(self):
        src=rows();n,h,o,e,_=s=make(src,32768);c=e.hidden_cache
        do(s,[src[0]])
        e.microbatch=2
        with self.assertRaisesRegex(ValueError,"identity"):do(s,[src[0]])
        e.microbatch=1
        with torch.autocast("cpu"):
            with self.assertRaisesRegex(ValueError,"autocast"):do(s,[src[0]])
        src[0][0][2]+=1
        with self.assertRaisesRegex(ValueError,"row changed"):do(s,[src[0]])
        src[0][0][2]-=1
        n.window+=1
        with self.assertRaisesRegex(ValueError,"backbone changed"):do(s,[src[0]])
        n.window-=1
        n.train()
        with self.assertRaisesRegex(ValueError,"eval-only"):do(s,[src[0]])
        n.eval()
        # Even writes bypassing the version counter are rejected before reuse.
        n.base.cos.data[0,0]+=1
        with self.assertRaisesRegex(ValueError,"backbone changed"):do(s,[src[0]])
        replacement=make(src)
        replacement[3].hidden_cache=c
        with self.assertRaisesRegex(ValueError,"identity"):do(replacement,[src[0]])
        e.hidden_cache=HiddenCache(src,32768)
        with self.assertRaisesRegex(ValueError,"foreign"):do(s,[src[0]])

    def test_no_aliases_shape_or_optimizer_mode_escape(self):
        src=rows();n,h,o,e,_=s=make(src,32768);c=e.hidden_cache;do(s,[src[0]])
        with self.assertRaisesRegex(ValueError,"outside"):c.get(src[0])
        with c.step(n,e,"cpu"):
            a=c.get(src[0]);a.zero_()
            self.assertNotEqual(float(c.get(src[0]).abs().sum()),0.)
            with self.assertRaisesRegex(ValueError,"geometry"):c.put(src[1],torch.zeros(3,3))
        for mode in ("lora","qlora"):
            n,h,o,e,_=fixture.create(mode,"all")
            with self.assertRaises(ValueError):CPUHeadCache(n,e,src,32768)

    def test_exact_stop_retry_and_cold_native_resume(self):
        src=rows();control=make(src);cached=make(src,32768)
        for s in (control,cached):do(s,[src[0],src[1]])
        n,h,o,e,c=cached;count=sum(len(r[0])-r[1] for r in src)
        before=copy.deepcopy((h.state_dict(),o.state_dict(),torch.get_rng_state()))
        ticks=[0]
        def stop():
            ticks[0]+=1
            return ticks[0]>=6
        with self.assertRaises(StepCancelled):do(cached,[src[0],src[1]],stop=stop)
        self.assertTrue(deep_eq(before,(h.state_dict(),o.state_dict(),torch.get_rng_state())))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ck.save_state(p,h,o,c,1,count,base_model=n)
            resumed=make(src,32768);n2,h2,o2,e2,c2=resumed
            self.assertEqual(c,c2)
            self.assertEqual(ck.load_state(p,h2,optimizer=o2,configuration=c2,base_model=n2,allow_fixture=True),(1,count))
            self.assertEqual(e2.hidden_cache.bytes,0)
            for batch in ([src[1],src[0]],[src[0],src[1],src[1]]):
                a=do(control,batch)
                self.assertEqual(a,do(cached,batch)); self.assertEqual(a,do(resumed,batch))
                self.assertTrue(deep_eq(state(control),state(cached)))
                self.assertTrue(deep_eq(state(control),state(resumed)))

    def test_train_driver_receipt_and_cold_resume(self):
        src=[rows()[0]]
        def load(spec,device,**kw):return fixture.create(spec.mode,"all")[0]
        def head(**kw):return fixture.NexusHead(fixture.Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
        args=["rc","--run","tiny","--manifest-sha","0"*64,"--device","cpu","--mode","head","--threads","1",
              "--microbatch","1","--context","128","--batch","1","--deadline",(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
              "--hidden-cache-mib","1"]
        good=[dict(ids=r[0],resp_start=r[1]) for r in src]
        with tempfile.TemporaryDirectory() as tmp,patch.object(driver,"HOME",Path(tmp)),patch.object(driver,"verify_source"),patch.object(driver,"prepared",return_value=(good,driver.frozen.TRAIN_SHA)),patch.object(driver.frozen,"load_for",side_effect=load),patch.object(driver,"NexusHead",side_effect=head):
            outs=[]
            for extra in (["--max-steps","2"],["--max-steps","3","--resume"]):
                with patch.object(sys,"argv",args+extra),redirect_stdout(io.StringIO()) as out:driver.main()
                stats=[x for x in out.getvalue().splitlines() if x.startswith("CPU frozen cache observations")]
                outs.append(json.loads(stats[0].split(": ",1)[1]))
            self.assertEqual([(i["hits"],i["misses"]) for i in outs],[(1,1),(0,1)])
            with self.assertRaises(ValueError),patch.object(sys,"argv",args[:-2]+["--max-steps","4","--resume"]),redirect_stdout(io.StringIO()):driver.main()

if __name__=="__main__":unittest.main()
