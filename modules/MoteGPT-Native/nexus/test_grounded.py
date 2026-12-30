"""Correctness tests for opt-in role-restricted copy, no quality scoring."""
import random
import unittest
import torch
from torch import nn
from .head import NexusHead,Config,DecodeMemory,Memory
from . import base,chat
from .train import procedural

class GroundedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614)
        torch.set_num_threads(2)
        self.head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=64),copy_policy="source")
        self.ids=torch.tensor([30000,30002,4,5,4,7376,7375,5,8,7376,7374,7,5])
        self.hidden=torch.randn(len(self.ids),24)
        self.project=nn.Linear(24,30003,bias=False).requires_grad_(False)
        with torch.no_grad():
            self.head.output.weight.normal_(std=.03)
            self.head.copy_gate.weight.normal_(std=.03)

    def test_mask_and_generation(self):
        p=torch.tensor([1,4,7,12])
        (h,ptr,g),s=self.head.rows(self.hidden,self.ids,p)
        self.assertEqual(ptr[0].sum().item(),0)
        self.assertEqual(g[0].item(),0)
        self.assertTrue(torch.equal(ptr[:,4:],torch.zeros_like(ptr[:,4:])))
        self.assertTrue(torch.equal(ptr[:,0],torch.zeros_like(ptr[:,0])))
        torch.testing.assert_close(ptr[1:].sum(-1),torch.ones(3))
        probs=self.head.mixed_probs(h,ptr,g,s,self.project)
        torch.testing.assert_close(probs.sum(-1),torch.ones(4))
        expected=self.project(h).softmax(-1)*(1-g)
        # Duplicated token ID 4 at two distinct source positions must sum mass.
        torch.testing.assert_close(probs[:,4]-expected[:,4],g[:,0]*(ptr[:,1]+ptr[:,3]))
        # Source-free inputs retain a learned generative reader, but no pointer.
        no=torch.tensor([30000,7375,5,8,7376,7374])
        (h2,p2,g2),_=self.head.rows(self.hidden[:6],no,torch.tensor([5]))
        self.assertEqual(g2.item(),0)
        self.assertEqual(p2.sum().item(),0)
        self.assertTrue(torch.isfinite(h2).all())

    def test_causality_and_prefill_roles(self):
        pos=torch.tensor([3])
        (h,p,g),_=self.head.rows(self.hidden,self.ids,pos)
        ids=self.ids.clone();ids[4:]=torch.randint(1,20,(len(ids)-4,))
        hidden=self.hidden.clone();hidden[4:]=torch.randn_like(hidden[4:])*100
        (h2,p2,g2),_=self.head.rows(hidden,ids,pos)
        for a,b in ((h,h2),(p,p2),(g,g2)): torch.testing.assert_close(a,b)
        with torch.no_grad():
            full=DecodeMemory(self.head,self.hidden[:11],self.ids[:11],len(self.ids))
            chunked=DecodeMemory(self.head,self.hidden[:2],self.ids[:2],len(self.ids))
            chunked.append_chunk(self.hidden[2:4],self.ids[2:4])
            chunked.append_chunk(self.hidden[4:11],self.ids[4:11])
            self.assertTrue(torch.equal(full.valid[:10],chunked.valid[:10]))
            for i in (11,12):
                full.append(self.hidden[i:i+1],int(self.ids[i]))
                chunked.append(self.hidden[i:i+1],int(self.ids[i]))
            self.assertTrue(torch.equal(full.valid,chunked.valid))
            self.assertFalse(full.valid[10:].any().item())
            torch.testing.assert_close(full.probabilities(self.project),chunked.probabilities(self.project))
        # Chat history must not be put into explicit source text in source mode.
        framed=chat.pack("now?","source data",[("old?","history data")],1,copy_policy="source")
        source=[t for t,m in zip(framed,self.head.eligible(torch.tensor(framed))) if m.item()]
        self.assertEqual(source,base.TOKEN.encode("source data").ids)

    def test_duplicate_bank_normalization(self):
        bank=self.head.transitions(self.hidden,self.ids)
        h=self.hidden[-1:]
        query=self.ids[-1:]
        prev=self.ids[-2:-1]
        allowed=torch.ones((1,len(bank.successors)),dtype=torch.bool)
        modified,p,g=self.head.read(h,query,prev,bank,allowed)
        # Replicating the same complete bank must not increase copy gate solely
        # because there are more addresses. Position-sensitive content is fixed.
        duplicate=Memory(bank.keys.repeat(1,2,1),bank.values.repeat(1,2,1),
            bank.key_ids.repeat(2),bank.prev_ids.repeat(2),bank.successors.repeat(2),bank.valid.repeat(2))
        m2,p2,g2=self.head.read(h,query,prev,duplicate,allowed.repeat(1,2))
        torch.testing.assert_close(modified,m2)
        torch.testing.assert_close(p,p2[:,:p.shape[-1]]+p2[:,p.shape[-1]:])
        torch.testing.assert_close(g,g2)

    def test_procedural_source_alignment(self):
        for width in (128,384,1024,3072,8192):
            for seed in range(32):
                ids,start=procedural(random.Random(seed),width)
                if base.TOKEN.decode(ids[start:-2]) in ("UNKNOWN","AMBIGUOUS","НЕИЗВЕСТНО","НЕОДНОЗНАЧНО"):
                    continue
                context=ids[2:ids.index(7376)]
                target=ids[start:-2]
                self.assertTrue(any(context[i:i+len(target)]==target for i in range(len(context)-len(target)+1)))

if __name__=="__main__":
    unittest.main(verbosity=2)
