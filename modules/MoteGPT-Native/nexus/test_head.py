"""Unit/correctness checks only: no task suites, quality or speed metrics."""
import unittest
import torch
from .head import NexusHead,Config,DecodeMemory
from .chunks import intervals,hidden as chunk_hidden

class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        torch.set_num_threads(2)
        self.cfg=Config(width=24,heads=2,head_dim=8,iterations=2,vocab=31,context=32)
        self.net=NexusHead(self.cfg)
        self.h=torch.randn(9,24)
        self.ids=torch.tensor([1,4,5,4,8,2,8,12,17])
        self.project=torch.nn.Linear(24,31,bias=False).requires_grad_(False)

    def test_empty_and_control_only(self):
        result=self.net.rows(self.h[:1],self.ids[:1],torch.tensor([0]))
        h,p,g=result[0]
        self.assertTrue(torch.equal(h,self.h[:1]))
        self.assertEqual(p.numel(),0)
        self.assertEqual(g.item(),0)
        h,p,g=self.net.rows(self.h[:3],torch.tensor([7375,7376,7374]),torch.tensor([2]))[0]
        self.assertTrue(torch.equal(h,self.h[2:3]))
        self.assertEqual(p.sum().item(),0)
        self.assertEqual(g.item(),0)

    def test_future_not_read(self):
        pos=torch.tensor([3])
        (h,p,g),_=self.net.rows(self.h,self.ids,pos)
        newer=self.h.clone()
        newer[4:]=torch.randn_like(newer[4:])*1000
        changed=self.ids.clone()
        changed[4:]=torch.randint(0,31,(5,))
        (h2,p2,g2),_=self.net.rows(newer,changed,pos)
        torch.testing.assert_close(h,h2)
        torch.testing.assert_close(p,p2)
        torch.testing.assert_close(g,g2)
        self.assertEqual(p[:,3:].sum().item(),0)

    def test_probability_and_loss(self):
        pos=torch.tensor([2,4,8])
        labels=torch.tensor([4,8,30])
        (h,p,g),s=self.net.rows(self.h,self.ids,pos)
        lp=self.net.logprobs(h,p,g,s,self.project)
        torch.testing.assert_close(lp.exp().sum(-1),torch.ones(3))
        loss=self.net.loss_rows(self.h,self.ids,pos,labels,self.project,anchor=0)
        torch.testing.assert_close(loss,-lp[torch.arange(3),labels].sum())
        loss.backward()
        self.assertTrue(all(x.grad is None or torch.isfinite(x.grad).all() for x in self.net.parameters()))
        self.assertGreater(self.net.copy_gate.weight.grad.abs().sum().item(),0)

    @torch.no_grad()
    def test_incremental_memory_same_as_full(self):
        # Exercise trained-shaped nonzero residual and gate, not only initialization.
        self.net.output.weight.normal_(std=.03)
        self.net.copy_gate.weight.normal_(std=.03)
        bank=DecodeMemory(self.net,self.h[:1],self.ids[:1],len(self.ids))
        for i in range(len(self.ids)):
            if i:
                bank.append(self.h[i:i+1],int(self.ids[i]))
            (h,p,g),s=self.net.rows(self.h[:i+1],self.ids[:i+1],torch.tensor([i]))
            expected=self.net.logprobs(h,p,g,s,self.project)
            torch.testing.assert_close(bank.predict(self.project),expected,rtol=1e-5,atol=1e-5)
        with self.assertRaises(ValueError):
            bank.append(self.h[-1:],1)

    @torch.no_grad()
    def test_memory_isolation(self):
        first=DecodeMemory(self.net,self.h[:4],self.ids[:4],5)
        second=DecodeMemory(self.net,self.h[:2],self.ids[:2],5)
        before=second.predict(self.project)
        first.append(self.h[4:5],int(self.ids[4]))
        torch.testing.assert_close(second.predict(self.project),before)

class ChunkTests(unittest.TestCase):
    def test_partition_and_no_future(self):
        plan=intervals(25,8,4,8)
        self.assertEqual(plan,[(0,0,8),(4,8,16),(12,16,24),(20,24,25)])
        def fake(ids,passes):
            # Dependency on segment's previous observed tokens, not future.
            return ids.float().cumsum(1).unsqueeze(-1),None
        ids=torch.arange(25).view(1,-1)
        result=chunk_hidden(fake,ids,force=True,window=8,overlap=4)
        reference=torch.cat([fake(ids[:,lo:hi],2)[0][:,start-lo:] for lo,start,hi in plan],1)
        torch.testing.assert_close(result,reference)
        changed=ids.clone();changed[:,18:]=99
        changed_result=chunk_hidden(fake,changed,force=True,window=8,overlap=4)
        torch.testing.assert_close(result[:,:18],changed_result[:,:18])
        self.assertEqual(result.shape,(1,25,1))

if __name__=="__main__":
    unittest.main(verbosity=2)
