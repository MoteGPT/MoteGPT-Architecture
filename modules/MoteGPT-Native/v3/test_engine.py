"""Regression tests for the opt-in compatible inference path. CPU only."""
import unittest
import torch
from v25.architecture import load_reviewed,Engine25
from .ablation import low_priority
from .stream import StreamingRequest,StreamEngine,format_prompt,position_table,attention
from .graph import DecodeGraph
from .long_probe import make,check

class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        low_priority()
        cls.m=load_reviewed('cpu')
        cls.m.eval()
        cls.engine=Engine25(cls.m)

    def test_mask(self):
        for size,total in [(1,10),(10,10),(3,10)]:
            k,v=[torch.randn(1,2,total,64) for _ in range(2)]
            q=torch.randn(1,12,size,64)
            keep=torch.arange(total)[None,:]<=torch.arange(total-size,total)[:,None]
            ref=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(6,1),v.repeat_interleave(6,1),attn_mask=keep)
            torch.testing.assert_close(attention(q,k,v),ref,atol=2e-6,rtol=1e-5)

    def test_long_bounds(self):
        m=self.m
        for mode in ('linear','native','mixed'):
            a,b=position_table(m,2048,mode)
            self.assertTrue(torch.equal(m.base.cos,a))
            self.assertTrue(torch.equal(m.base.sin,b))
            a,b=position_table(m,65536,mode)
            self.assertEqual(a.shape,(65536,32))
            self.assertTrue(torch.isfinite(a+b).all())
            self.assertEqual(m.base.cos.size(0),2048)
        with self.assertRaises(ValueError):StreamingRequest(m,65537)
        with self.assertRaises(ValueError):format_prompt('hey','<|bot|>')
        with self.assertRaises(ValueError):StreamEngine(m).generate_ids([0]*65536,limit=1)

    def test_portable(self):
        self.assertEqual(check(self.m)['greedy_last12'],12)
        a,b=format_prompt('Что такое книга?'),format_prompt('Where is London?')
        e=StreamEngine(self.m)
        out=e.generate_ids(a,limit=5)
        e.generate_ids(b,limit=5)
        self.assertEqual(out,e.generate_ids(a,limit=5))
        self.assertEqual(out,self.engine.generate_ids(a,limit=5))

    @torch.inference_mode()
    def test_graph_state(self):
        # Static replay math without CUDA, across block and ring boundaries.
        g=DecodeGraph(self.m,capacity=640,capture=False)
        for n in (128,255,511,512,534):
            seq,_=make(n,.5,n)
            req,x=self.engine.begin(seq,6,2)
            with g.request(seq,6):
                for i in range(6):
                    x=self.m.head(req.step(x)[:,-1]).argmax(-1)[:,None]
                    if i:g.advance()
                    self.assertEqual(int(x.item()),int(g.token.item()))
                with self.assertRaises(ValueError):g.advance()
            self.assertEqual(int(g.position.item()),0)
            with self.assertRaises(ValueError):g.advance()
            self.assertFalse(any(bool(t.any()) for pair in g.slots.values() for t in pair))
        with self.assertRaises(ValueError):g.generate_ids([1]*641)
        with self.assertRaises(ValueError):g.generate_ids([-1])

if __name__=='__main__':unittest.main()
