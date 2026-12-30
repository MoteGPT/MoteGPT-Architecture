"""Functional invariants, not speed or task-quality evaluations."""
import copy
import unittest
from unittest.mock import patch
import torch
from torch import nn
from .head import NexusHead,Config,DecodeMemory
from .engine import Execution,HiddenCache,StepCancelled,accumulate_row,groups,optimize_step
from . import engine
from .encoder import paired,grouped
from v25.architecture import Slot
import torch.nn.functional as F

class GradTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614)
        torch.set_num_threads(2)
        self.cfg=Config(width=24,heads=2,head_dim=8,vocab=31,context=32)
        self.net=NexusHead(self.cfg)
        with torch.no_grad():
            self.net.output.weight.normal_(std=.03)
            self.net.copy_gate.weight.normal_(std=.06)
        self.h=torch.randn(11,24)
        self.ids=torch.tensor([1,4,5,4,8,2,8,12,17,2,4])
        self.positions=torch.tensor([0,2,4,6,9,10])
        self.labels=torch.tensor([4,8,30,12,4,1])
        self.project=nn.Linear(24,31,bias=False).requires_grad_(False)

    def test_projected_bank_gradient_matches_direct(self):
        reference=copy.deepcopy(self.net)
        loss=reference.loss_rows(self.h,self.ids,self.positions,self.labels,self.project)/len(self.labels)
        loss.backward()
        for remat in (False,True):
            candidate=copy.deepcopy(self.net)
            got=accumulate_row(candidate,self.h,self.ids,self.positions,self.labels,
                    self.project,len(self.labels),Execution(query_chunk=2,activation_checkpoint=remat),"cpu")
            torch.testing.assert_close(got,loss.detach(),rtol=2e-5,atol=2e-6)
            for (name,p),(name2,q) in zip(reference.named_parameters(),candidate.named_parameters()):
                self.assertEqual(name,name2)
                torch.testing.assert_close(p.grad,q.grad,rtol=1e-4,atol=2e-6)
            self.assertGreater(candidate.key.weight.grad.abs().sum().item(),0)
            self.assertGreater(candidate.value.weight.grad.abs().sum().item(),0)

    @torch.no_grad()
    def test_compressed_memory_and_sparse_argmax(self):
        fp=DecodeMemory(self.net,self.h[:5],self.ids[:5],len(self.ids))
        bf=DecodeMemory(self.net,self.h[:5],self.ids[:5],len(self.ids),torch.bfloat16)
        for i in range(5,len(self.ids)):
            fp.append(self.h[i:i+1],int(self.ids[i]))
            bf.append(self.h[i:i+1],int(self.ids[i]))
            p,q=fp.probabilities(self.project),bf.probabilities(self.project)
            torch.testing.assert_close(p.sum(-1),torch.ones(1))
            torch.testing.assert_close(q.sum(-1),torch.ones(1))
            torch.testing.assert_close(p,q,rtol=.02,atol=.002)
            self.assertEqual(fp.next_token(self.project).item(),fp.predict(self.project).argmax(-1).item())
        self.assertEqual(bf.keys.element_size(),2)

    @torch.no_grad()
    def test_streamed_prefill_keeps_boundary_transitions(self):
        for dtype in (torch.float32,torch.bfloat16):
            ref=DecodeMemory(self.net,self.h,self.ids,len(self.ids),dtype)
            short=DecodeMemory(self.net,self.h[:1],self.ids[:1],len(self.ids),dtype)
            short.append_chunk(self.h[1:6],self.ids[1:6])
            short.append_chunk(self.h[6:],self.ids[6:])
            torch.testing.assert_close(short.keys,ref.keys,rtol=.02,atol=.002)
            torch.testing.assert_close(short.values,ref.values,rtol=.02,atol=.002)
            self.assertTrue(torch.equal(short.previous_ids,ref.previous_ids))
            self.assertTrue(torch.equal(short.valid,ref.valid))
            torch.testing.assert_close(short.predict(self.project),ref.predict(self.project),rtol=.02,atol=.002)

    def test_groups_and_oom_retry_only_before_update(self):
        rows=[([1]*n,2) for n in (33,53,257,2051,21)]
        plan=list(groups(rows,Execution(microbatch=2,token_budget=128)))
        self.assertEqual([x for g in plan for x in g],rows)
        self.assertEqual(len(plan[2]),1) # long independently
        model=nn.Linear(1,1,bias=False)
        opt=torch.optim.SGD(model.parameters(),lr=.1)
        p=model.weight
        attempts=[]
        def accumulate(*args):
            attempts.append(1)
            self.assertIsNone(p.grad)
            p.grad=torch.ones_like(p)
            if len(attempts)==1:
                raise torch.cuda.OutOfMemoryError("synthetic test upstream")
            return p.new_tensor(1.)
        with patch.object(engine,"accumulate_step",side_effect=accumulate),patch.object(torch.cuda,"empty_cache"),patch.object(opt,"step",wraps=opt.step) as step:
            before=p.detach().clone()
            optimize_step(None,model,opt,[([1]*3,2)],"cuda",Execution(microbatch=2))
            self.assertEqual(step.call_count,1)
            self.assertEqual(len(attempts),2)
            torch.testing.assert_close(p,before-.1)

        def one(*args):
            p.grad=torch.ones_like(p)
            return p.new_tensor(1.)
        with patch.object(engine,"accumulate_step",side_effect=one) as acc,patch.object(opt,"step",side_effect=torch.cuda.OutOfMemoryError("synthetic optimizer failure")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                optimize_step(None,model,opt,[([1]*3,2)],"cuda",Execution())
            self.assertEqual(acc.call_count,1)

    def test_exact_host_cache_and_deadline(self):
        r1=([4,8,7,9],2)
        r2=([4,8,7,10],2)
        natural=[r1,r2]
        cache=HiddenCache(natural,3*24*4)
        hidden=torch.randn(3,24)
        reference=hidden.clone()
        cache.put(r1,hidden)
        hidden.zero_()
        torch.testing.assert_close(cache.get(r1),reference)
        cache.put(([99,2,3],2),hidden[:2]) # procedural row is not admitted
        self.assertIsNotNone(cache.get(r1))
        cache.put(r2,hidden)
        # Input histories are equal here; labels differ but frozen features match.
        self.assertIsNotNone(cache.get(r2))
        r3=([4,8,99,10],2)
        other=HiddenCache([r1,r3],3*24*4)
        other.put(r1,reference);other.put(r3,hidden)
        self.assertIsNone(other.get(r1))
        self.assertEqual(other.bytes,3*24*4)
        class FakeBase:
            def __init__(self): self.calls=0
            def __call__(self,x,passes):
                self.calls+=1
                return x.float().unsqueeze(-1).expand(-1,-1,24)/100,None
        fake=FakeBase()
        execution=Execution(hidden_cache=HiddenCache([r1],1024))
        with patch.object(engine.frozen,"project",side_effect=lambda _,z:self.project(z)):
            self.net.zero_grad(set_to_none=True)
            a=engine.accumulate_step(fake,self.net,[r1],"cpu",execution,len(r1[0])-r1[1])
            ref=[p.grad.clone() for p in self.net.parameters()]
            self.net.zero_grad(set_to_none=True)
            b=engine.accumulate_step(fake,self.net,[r1],"cpu",execution,len(r1[0])-r1[1])
        self.assertEqual(fake.calls,1)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for p,g in zip(self.net.parameters(),ref):
            torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
        opt=torch.optim.SGD(self.net.parameters(),lr=.01)
        with patch.object(opt,"step") as update:
            with self.assertRaises(StepCancelled):
                optimize_step(fake,self.net,opt,[r1],"cpu",execution,stop=lambda:True)
            update.assert_not_called()
        self.assertTrue(all(p.grad is None for p in self.net.parameters()))


class AttentionTests(unittest.TestCase):
    def test_paired_grouped_matches_exact_mask(self):
        torch.manual_seed(21)
        for T in (5,8,9,16,19,25):
            q=torch.randn(2,4,T,8)
            k=torch.randn(2,2,T,8)
            v=torch.randn(2,2,T,8)
            expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),
                attn_mask=(torch.arange(T)[None,:]<=torch.arange(T)[:,None])&
                (torch.arange(T)[None,:]>=(torch.arange(T)[:,None]//8-1)*8))
            torch.testing.assert_close(paired(q,k,v,8),expected,rtol=2e-5,atol=2e-6)
        k2=k.clone();v2=v.clone();k2[:,:,17:]+=10;v2[:,:,17:]-=10
        torch.testing.assert_close(paired(q,k,v,8)[:,:,:17],paired(q,k2,v2,8)[:,:,:17])

    def test_ring_evicts_only_old_spans(self):
        values=torch.arange(14,dtype=torch.float).view(1,1,14,1)
        slot=Slot(values,values,8,True)
        slot.write(0,values[:,:,:11],values[:,:,:11])
        slot.write(11,values[:,:,11:],values[:,:,11:])
        actual,_=slot.range(6,14)
        torch.testing.assert_close(actual,values[:,:,6:])
        with self.assertRaises(ValueError):
            slot.range(5,14)

if __name__=="__main__":
    unittest.main(verbosity=2)
