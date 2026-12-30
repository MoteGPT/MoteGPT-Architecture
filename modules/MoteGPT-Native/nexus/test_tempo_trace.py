"""Public CPU-only functional and differential tests. No trained data, quality or latency benchmark."""
from dataclasses import replace
import io,math,unittest
import torch
import torch.nn.functional as F
from nexus.head import Config,NexusHead,DecodeMemory
from nexus import fixture,peft,chat,base
from .tempo_trace import TempoConfig,TempoTrace,TempoMemory,side_nll,teacher_rows

def serial_fp64(side,h,m,initial=None):
    """Independent literal per-event recurrence; no block scan and no padded affine map."""
    x=h.double();b,r=len(side.cfg.half_lives),side.cfg.rank
    n=x.new_zeros(b,r) if initial is None else initial[:,:r].double()
    mass=x.new_zeros(b,1) if initial is None else initial[:,r:].double()
    means=[];tape=[]
    for i,write in enumerate(m.tolist()):
        if write:
            z=x[i]*(x[i].square().mean()+1e-6).rsqrt()
            value=torch.tanh(side.value.weight.double()@z)
            speed=.25+1.5*torch.sigmoid(side.rate.weight.double()@z)
            f=torch.pow(2.,-speed/x.new_tensor(side.cfg.half_lives))[:,None]
            n=f*n+(1-f)*value[None];mass=f*mass+(1-f)
        tape.append(torch.cat((n,mass),-1))
    return torch.stack(tape)

class TempoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173);torch.set_num_threads(1)
        self.s=TempoTrace(TempoConfig(24,7,(1,4,19,256),8))
        with torch.no_grad():
            for p in (self.s.rate,self.s.contrast,self.s.output):p.weight.normal_(0,.1)
        self.h=torch.randn(79,24);self.mask=torch.rand(79)>.35
    def test_exact_capacity_and_validated_geometry(self):
        s=TempoTrace();self.assertEqual(sum(p.numel() for p in s.parameters()),54528)
        self.assertEqual(s.zero().numel()*4,528)
        for kw in (dict(rank=True),dict(rank=769),dict(block=0),dict(half_lives=[4,16]),dict(half_lives=(4,4)),dict(half_lives=(0,4))):
            self.assertRaises(ValueError,lambda:TempoConfig(**kw))
        self.assertRaises(ValueError,lambda:self.s.scan(self.h,self.mask[:,None]))
    def test_scan_serial_oracle_with_nonzero_carry(self):
        init=torch.rand(4,8)
        out,end=self.s.scan(self.h,self.mask,init)
        ref=serial_fp64(self.s,self.h,self.mask,init)
        torch.testing.assert_close(out.double(),ref,rtol=3e-5,atol=2e-6)
        torch.testing.assert_close(end,out[-1],rtol=0,atol=0)
        self.assertEqual(end.untyped_storage().nbytes(),end.numel()*4)
    def test_gradients_vs_serial_oracle(self):
        h=self.h.clone().requires_grad_();params=[h,self.s.value.weight,self.s.rate.weight]
        tape,_=self.s.scan(h,self.mask);weights=torch.randn_like(tape)
        ref=serial_fp64(self.s,h,self.mask)
        left=torch.autograd.grad((tape*weights).sum(),params)
        right=torch.autograd.grad((ref*weights.double()).sum(),params)
        for l,r in zip(left,right):torch.testing.assert_close(l,r,rtol=2e-4,atol=2e-5)
        self.assertEqual(left[0][~self.mask].abs().sum(),0)
    def test_suffix_nondisclosure(self):
        end=27
        h2=self.h.clone();h2[end:]*=9
        m2=self.mask.clone();m2[end:]=~m2[end:]
        a,_=self.s.scan(self.h,self.mask);b,_=self.s.scan(h2,m2)
        torch.testing.assert_close(a[:end],b[:end],rtol=0,atol=0)
        # Truncation mid-block can alter matmul reduction order within tolerance.
        t,_=self.s.scan(self.h[:end],self.mask[:end])
        torch.testing.assert_close(t,a[:end],rtol=2e-6,atol=2e-7)
    def test_ragged_partition_and_state_alias(self):
        all_rows,end=self.s.scan(self.h,self.mask);state=None;pieces=[]
        for a,b in [(0,1),(1,8),(8,25),(25,26),(26,79)]:
            p,state=self.s.scan(self.h[a:b],self.mask[a:b],state);pieces.append(p)
        torch.testing.assert_close(torch.cat(pieces),all_rows,rtol=2e-5,atol=3e-7)
        torch.testing.assert_close(state,end,rtol=2e-5,atol=3e-7)
        v,stream=self.s.scan(self.h,self.mask,all_rows=False);self.assertIsNone(v)
        torch.testing.assert_close(stream,end,rtol=0,atol=0)
    def test_empty_skip_nan_and_skip_holds(self):
        empty,z=self.s.scan(self.h[:0],self.mask[:0]);self.assertEqual(empty.shape,(0,4,8))
        h=self.h.clone();h[~self.mask]=float("nan")
        a,end=self.s.scan(h,self.mask);b,_=self.s.scan(self.h,self.mask)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        rr,s=self.s.scan(h,torch.zeros_like(self.mask),end)
        torch.testing.assert_close(s,end,rtol=0,atol=0);self.assertTrue(torch.isfinite(rr).all())
        _,initial=self.s.scan(h,torch.zeros_like(self.mask),z)
        self.assertTrue(torch.equal(initial,z));self.assertEqual(self.s.delta(self.h[:1],z[None]).abs().sum(),0)
    def test_order_changes_trace(self):
        h=torch.randn(6,24);m=torch.ones(6,dtype=torch.bool)
        _,a=self.s.scan(h,m);_,b=self.s.scan(h.flip(0),m)
        self.assertGreater((a-b).abs().max().item(),.001)
    def test_bf16_outer_amp_and_large_causal_window(self):
        h=torch.randn(16384,24);mask=torch.arange(len(h)).remainder(19)==0
        with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16):
            _,a=self.s.scan(h,mask,all_rows=False)
        self.assertEqual(a.dtype,torch.float32);self.assertTrue(a.isfinite().all())
        self.assertEqual(a.untyped_storage().nbytes(),4*4*8)
    def test_teacher_pointer_exact_and_zero_neutral(self):
        H=NexusHead(Config(width=24,heads=2,head_dim=6,vocab=30003),copy_policy="source",reader_policy="source-first-v1")
        ids=torch.tensor([30000,30002,13,16,2,7376,7375,71,7376,7374,15,9])
        h=self.h[:len(ids)];p=torch.tensor([3,5,9,10])
        old,succ=H.rows(h,ids,p);new,s2=teacher_rows(self.s,H,h,ids,p)
        self.assertTrue(torch.equal(succ,s2))
        for l,r in zip(old[1:],new[1:]):self.assertTrue(torch.equal(l,r))
        self.assertGreater((old[0]-new[0]).abs().max(),.001)
        with torch.no_grad():self.s.output.weight.zero_()
        neutral,_=teacher_rows(self.s,H,h,ids,p)
        for l,r in zip(old,neutral):self.assertTrue(torch.equal(l,r))
        self.assertRaises(ValueError,lambda:teacher_rows(self.s,H,h,ids,torch.tensor([-1])))
    def test_bounds_and_index_label_rejections(self):
        H=NexusHead(Config(width=24,heads=2,head_dim=6,vocab=128,context=32))
        h=self.h[:12];ids=torch.arange(12);p=torch.tensor([10]);proj=torch.nn.Linear(24,128)
        for bad in (torch.tensor([],dtype=torch.long),torch.zeros(129,dtype=torch.long),torch.tensor([12])):
            self.assertRaises(ValueError,lambda:teacher_rows(self.s,H,h,ids,bad))
        for bad in (torch.tensor([-1]),torch.tensor([128])):
            self.assertRaises(ValueError,lambda:side_nll(self.s,H,h,ids,p,bad,proj))
        self.assertRaises(ValueError,lambda:teacher_rows(self.s,H,h,ids+128,p))
        self.assertRaises(ValueError,lambda:teacher_rows(self.s,H,self.h,torch.zeros(79,dtype=torch.long),p))
    def test_request_parity_source_and_all(self):
        for policy in ("source","all"):
            for compact in (True,False):
                H=NexusHead(Config(width=24,heads=2,head_dim=6,vocab=30003),copy_policy=policy).eval()
                project=torch.nn.Linear(24,30003,bias=False);side=self.s.eval()
                ids=torch.tensor([30000,30002,13,16,2,7376,7375,71,7376,7374,15,9,11])
                h=self.h[:len(ids)]
                with torch.inference_mode():
                    mem=TempoMemory(H,h[:2],ids[:2],32,compact=compact,side=side)
                    mem.append_chunk(h[2:6],ids[2:6]);mem.append_chunk(h[6:10],ids[6:10])
                    for j in range(9,13):
                        if j>=10:mem.append(h[j:j+1],int(ids[j]))
                        (mod,ptr,g),succ=teacher_rows(side,H,h[:j+1],ids[:j+1],torch.tensor([j]))
                        ref=H.mixed_probs(mod,ptr,g,succ,project)
                        torch.testing.assert_close(mem.probabilities(project),ref,rtol=4e-5,atol=5e-8)
                        self.assertAlmostEqual(float(ref.sum()),1.,places=5)
    def test_source_absent_nonzero_side_neutral(self):
        H=NexusHead(Config(width=24,heads=2,head_dim=6),copy_policy="source")
        ids=torch.tensor([30000,7375,88,7376,7374]);h=self.h[:5];p=torch.tensor([4])
        old,_=H.rows(h,ids,p);new,_=teacher_rows(self.s,H,h,ids,p)
        for l,r in zip(old,new):self.assertTrue(torch.equal(l,r))
    def test_chunked_teacher_stream_full_16k(self):
        # Full context bound, with low-width state and a tiny 128-vocabulary
        # projection for ordinary-ID mode. Real N24 bank / chunk seam.
        H=NexusHead(Config(width=24,heads=2,head_dim=6,vocab=128,context=16384),copy_policy="all").eval()
        proj=torch.nn.Linear(24,128,bias=False);side=self.s.eval();L=16384
        h=torch.randn(L,24);ids=torch.randint(0,128,(L,))
        with torch.inference_mode():
            mem=TempoMemory(H,h[:2048],ids[:2048],L,compact=True,side=side)
            for i in range(2048,L-1,1024):
                stop=min(L-1,i+1024);mem.append_chunk(h[i:stop],ids[i:stop])
            mem.append(h[-1:],int(ids[-1]))
            (mod,ptr,g),succ=teacher_rows(side,H,h,ids,torch.tensor([L-1]))
            expected=H.mixed_probs(mod,ptr,g,succ,proj)
            torch.testing.assert_close(expected,mem.probabilities(proj),rtol=5e-5,atol=5e-7)
    def test_checked_checkpoint_roundtrip_and_lineage(self):
        from .tempo_checkpoints import Binding,pack,restore
        bind=Binding("1"*64,"2"*64,"3"*64,"source","source-first-v1",fixture=True)
        x=io.BytesIO();torch.save(pack(self.s,bind),x);x.seek(0)
        data=torch.load(x,weights_only=True);rng=torch.random.get_rng_state()
        o=restore(data,binding=bind,config=self.s.cfg);self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        a,_=self.s.scan(self.h,self.mask);b,_=o.scan(self.h,self.mask)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for kw in (dict(fixture=False),dict(source_chain_sha="4"*64),dict(adapter_sha="5"*64),dict(tokenizer_sha="6"*64),dict(reader_policy="mixed-v1")):
            self.assertRaises(ValueError,lambda:restore(data,binding=replace(bind,**kw),config=self.s.cfg))
        for kw in (dict(half_lives=(1,3,7,256)),dict(block=64),dict(rank=2)):
            self.assertRaises(ValueError,lambda:restore(data,binding=bind,config=replace(self.s.cfg,**kw)))
        self.assertRaises(ValueError,lambda:restore(dict(data,binding=dict(data["binding"],fixture=1)),binding=bind,config=self.s.cfg))
        self.assertRaises(ValueError,lambda:restore(dict(data,base_release="f"*64),binding=bind,config=self.s.cfg))
        for t in (torch.zeros(4,24,dtype=torch.float64),torch.full((4,24),float("nan")),torch.zeros(8,24)):
            self.assertRaises(ValueError,lambda:restore(dict(data,weights=dict(data["weights"],**{"rate.weight":t})),binding=bind,config=self.s.cfg))
    def test_pack_bf16_float_preserves_derived_decay(self):
        from .tempo_checkpoints import Binding,pack,restore
        bind=Binding("1"*64,"2"*64,"3"*64,"source","mixed-v1",fixture=True)
        s=self.s.bfloat16().float();other=restore(pack(s,bind),binding=bind,config=s.cfg)
        a,_=s.scan(self.h,self.mask);b,_=other.scan(self.h,self.mask)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        s._decay_bits[0]+=1
        self.assertRaisesRegex(ValueError,"geometry/decay",lambda:pack(s,bind))
        s.cfg=replace(s.cfg,rank=3)
        self.assertRaisesRegex(ValueError,"geometry/decay",lambda:pack(s,bind))
    def test_restore_does_not_inherit_float64_default(self):
        from .tempo_checkpoints import Binding,pack,restore
        bind=Binding("1"*64,"2"*64,"3"*64,"source","mixed-v1",fixture=True)
        data=pack(self.s,bind);prior=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            other=restore(data,binding=bind,config=self.s.cfg)
            self.assertTrue(all(p.dtype==torch.float32 and p.device.type=="cpu" for p in other.parameters()))
            a,_=self.s.scan(self.h,self.mask);b,_=other.scan(self.h,self.mask)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        finally:torch.set_default_dtype(prior)
    def test_guard_after_yield_and_request_isolation(self):
        net,H,_,_,_=fixture.create("head","source");peft.training(net,False);H.eval()
        ids=base.prompt("Explain.","The tag is LIME.")
        s=self.s.eval();t=TempoTrace(self.s.cfg).eval()
        first=chat.generate(net,H,ids,5,tempo_side=s);second=chat.generate(net,H,ids,5,tempo_side=t)
        self.assertIsInstance(next(first),str);self.assertIsInstance(next(second),str)
        with torch.no_grad():s.rate.weight.add_(.01)
        self.assertRaisesRegex(ValueError,"TempoTrace changed",lambda:next(first))
        list(second)
        baseline=list(chat.generate(net,H,ids,5))
        self.assertEqual(baseline,list(chat.generate(net,H,ids,5,tempo_side=t)))
        self.assertRaisesRegex(ValueError,"TempoTrace must",lambda:list(chat.generate(net,H,ids,1,tempo_side=t.train())))

if __name__=="__main__":unittest.main()
