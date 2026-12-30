"""Refinement-budget invariants; no quality or latency benchmark."""
import copy
import math
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from .head import NexusHead,Config,ordinary,norm,DecodeMemory
from .train import HOME,step_depth,save_state,load_state


class RefineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614)
        torch.set_num_threads(2)
        self.cfg=Config(width=24,heads=2,head_dim=8,vocab=31,context=64)
        self.model=NexusHead(self.cfg)
        with torch.no_grad():
            self.model.output.weight.normal_(std=.03)
            self.model.copy_gate.weight.normal_(std=.03)
        self.h=torch.randn(11,24)
        self.ids=torch.tensor([1,4,5,4,8,2,8,12,17,2,4])
        self.project=nn.Linear(24,31,bias=False).requires_grad_(False)

    def test_exact_legacy_two_hops(self):
        # Reference equation from pre-budget Nexus N1, preserving order of operations.
        m=self.model
        bank=m.transitions(self.h,self.ids)
        positions=torch.tensor([0,5,10])
        h=self.h[positions].float();q_ids=self.ids[positions]
        prev=self.ids[(positions-1).clamp_min(0)].masked_fill(positions.eq(0),-1)
        allowed=torch.arange(len(self.ids)-1)[None,:]<positions[:,None]
        allowed=allowed & bank.valid[None,:]
        exists=allowed.any(-1,keepdim=True)
        nh=norm(h);z0=m.state(nh).float();z=z0
        lexical=(q_ids[:,None]==bank.key_ids[None,:])&ordinary(q_ids)[:,None]
        pair=lexical & (prev[:,None]==bank.prev_ids[None,:]) & prev[:,None].ge(0) & ordinary(prev)[:,None]
        bias=lexical.float()*F.softplus(m.match[0])+pair.float()*F.softplus(m.match[1])
        initial=m.query(nh).float();delta=torch.zeros_like(initial)
        for i in range(2):
            q=(initial+delta).reshape(len(h),m.cfg.heads,m.cfg.head_dim).transpose(0,1)
            scores=torch.matmul(q.to(bank.keys.dtype),bank.keys.transpose(-1,-2)).float()/math.sqrt(m.cfg.head_dim)+bias[None,:,:]
            masked=scores.masked_fill(~allowed[None],-torch.inf)
            masked=torch.where(exists[None],masked,torch.zeros_like(masked))
            a=masked.softmax(-1)*allowed[None].float()
            aggregate=torch.matmul(a.to(bank.values.dtype),bank.values).float().transpose(0,1).reshape(len(h),m.cfg.inner)
            delta=torch.tanh(m.update(torch.cat((norm(z),aggregate),-1)).float()+m.hop[i])
            z=z+.5*delta*exists
        ptr=a.mean(0)
        out=h+m.output(z-z0).float()*exists
        peak=ptr.max(-1,keepdim=True).values
        entropy=-(ptr*ptr.clamp_min(1e-8).log()).sum(-1,keepdim=True)
        gate=torch.sigmoid(m.copy_gate(torch.cat((nh,aggregate,peak,entropy),-1)).float()).clamp_max(.98)*exists
        actual,_=m.rows(self.h,self.ids,positions)
        for a,b in zip(actual,(out,ptr,gate)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_budget_counts_and_gradients(self):
        for depth in (0,1,2):
            m=copy.deepcopy(self.model);m.set_refine_steps(depth)
            with patch.object(m.update,"forward",wraps=m.update.forward) as updates,patch.object(m.state,"forward",wraps=m.state.forward) as states:
                loss=m.loss_rows(self.h,self.ids,torch.tensor([5,7,10]),torch.tensor([8,17,3]),self.project)
                loss.backward()
                self.assertEqual(updates.call_count,depth)
                self.assertEqual(states.call_count,int(depth>0))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertGreater(m.output.weight.grad.abs().sum().item(),0)
            self.assertGreater(m.query.weight.grad.abs().sum().item(),0)
            for p in m.update.parameters():
                self.assertEqual(p.grad is not None,depth>0)

    def test_chunk_and_causal_each_depth(self):
        for depth in (0,1,2):
            m=self.model;m.set_refine_steps(depth)
            changed=self.h.clone();changed[8:]=torch.randn_like(changed[8:])*100
            a,_=m.rows(self.h,self.ids,torch.tensor([7]))
            b,_=m.rows(changed,self.ids,torch.tensor([7]))
            for x,y in zip(a,b):torch.testing.assert_close(x,y)
            with torch.no_grad():
                mem=DecodeMemory(m,self.h[:5],self.ids[:5],len(self.ids))
                other=DecodeMemory(m,self.h[:5],self.ids[:5],len(self.ids))
                before=other.probabilities(self.project)
                mem.append_chunk(self.h[5:],self.ids[5:])
                torch.testing.assert_close(other.probabilities(self.project),before)
                (h,p,g),s=m.rows(self.h,self.ids,torch.tensor([10]))
                torch.testing.assert_close(mem.probabilities(self.project),m.mixed_probs(h,p,g,s,self.project),rtol=1e-5,atol=1e-6)

    def test_schedule_and_legacy_checkpoint(self):
        stages=[step_depth(2,"mixed-v1",i,17) for i in range(1,15)]
        self.assertEqual(set(stages),{0,1,2})
        self.assertEqual(stages[:7],stages[7:])
        self.assertEqual(stages[9:],[step_depth(2,"mixed-v1",i,17) for i in range(10,15)])
        with self.assertRaises(ValueError): step_depth(0,"mixed-v1",1,17)
        m=NexusHead(self.cfg,refine_steps=1)
        with self.assertRaises(ValueError):m.set_refine_steps(2)
        m.set_refine_steps(0)
        with tempfile.TemporaryDirectory(prefix="refine_qa_",dir=HOME) as dn:
            path=Path(dn).resolve()
            original={"fixture":True}
            opt=torch.optim.AdamW(self.model.parameters(),lr=1e-3)
            save_state(path,self.model,opt,original,1,3)
            loaded=NexusHead(self.cfg)
            ropt=torch.optim.AdamW(loaded.parameters(),lr=1e-3)
            current=dict(original,refine_steps=2,refine_schedule="fixed")
            self.assertEqual(load_state(path,loaded,optimizer=ropt,configuration=current,allow_fixture=True),(1,3))
            with self.assertRaises(ValueError):load_state(path,m,allow_fixture=True)
            with self.assertRaises(ValueError):load_state(path,loaded,optimizer=ropt,
                configuration=dict(current,refine_schedule="mixed-v1"),allow_fixture=True)

if __name__=="__main__":
    unittest.main(verbosity=2)
