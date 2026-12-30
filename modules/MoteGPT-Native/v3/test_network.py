import unittest

import torch

from .network import MoteV3,Config,desktop_config,MoteV3Research

class NetworkTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.cfg=Config(vocab=45,d=32,layers=4,q=4,kv=1,f=64,window=24,global_every=2,max_positions=620)
        self.ids=torch.randint(0,45,(2,612))
        self.model=MoteV3(self.cfg).eval()

    @torch.inference_mode()
    def test_control_and_leakage(self):
        c=self.cfg
        ref=MoteV3Research(c).eval()
        ref.load_state_dict({k:v for k,v in self.model.state_dict().items() if k not in ('mix','input_resid')})
        out=self.model(self.ids)[0]
        self.assertTrue(torch.equal(out,ref(self.ids)[0]))
        changed=self.ids.clone()
        changed[:,311:]=0
        self.model.mix.normal_(std=.09)
        self.model.input_resid.normal_(std=.09)
        base=self.model(self.ids)[0]
        perturbed=self.model(changed)[0]
        torch.testing.assert_close(base[:,:311],perturbed[:,:311])

    @torch.inference_mode()
    def test_wrap_and_mix(self):
        self.model.mix.normal_(std=.05)
        self.model.input_resid.normal_(std=.3)
        whole=self.model(self.ids)[0]
        pieces=[]
        state=None
        for data in self.ids.split([1,17,524,70],1):
            logits,state=self.model(data,state,use_cache=True)
            pieces.append(logits)
        torch.testing.assert_close(torch.cat(pieces,1),whole,atol=2e-6,rtol=3e-5)
        tail,_=self.model(self.ids,use_cache=True,last_only=True)
        torch.testing.assert_close(tail,whole[:,-1:],atol=2e-6,rtol=3e-5)
        self.assertEqual(self.cfg.kv_planned_bytes(612,2,4),sum(v.untyped_storage().nbytes() for pair in state.layers for v in pair))
        with self.assertRaises(ValueError):self.model(self.ids[:,:9],state,use_cache=True)
        with self.assertRaises(ValueError):self.model(self.ids[:1,:1],state,use_cache=True)

    def test_gradient_and_count(self):
        with self.assertRaises(ValueError):self.model(self.ids,use_cache=True)
        self.model.train()
        self.model(self.ids[:,:72])[0].square().mean().backward()
        for p in (self.model.mix,self.model.input_resid):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max()>0)
        c=desktop_config()
        with torch.device('meta'):full=MoteV3(c)
        self.assertEqual(sum(p.numel() for p in full.parameters()),c.parameters_formula()+c.d+c.layers)
        self.assertEqual(c.vocab,30003)

    @torch.inference_mode()
    def test_static(self):
        from .static_decode import StaticDecoder
        self.model.mix.normal_(std=.08)
        self.model.input_resid.normal_(std=.1)
        ids=self.ids[:1]
        expected=self.model(ids)[0]
        decoder=StaticDecoder(self.model,612)
        for piece in ids.split([1,23,1,257,329,1],dim=1):
            out=decoder.feed(piece)
            torch.testing.assert_close(out[:,0],expected[:,decoder.seen-1],atol=2e-6,rtol=3e-5)
        self.assertEqual(decoder.kv_bytes,self.cfg.kv_planned_bytes(612,1,4))
        with self.assertRaises(ValueError):decoder.feed(ids[:,:1])

    def test_supervised(self):
        x=self.ids[:,:52]
        for stride in [1,8]:
            labels=torch.full_like(x,-100)
            labels[:,::stride]=self.ids[:,1:53:stride]
            self.model.zero_grad(set_to_none=True)
            expected=torch.nn.functional.cross_entropy(self.model(x)[0].flatten(0,1),labels.flatten())
            expected.backward()
            gradients=[p.grad.clone() for p in self.model.parameters()]
            self.model.zero_grad(set_to_none=True)
            actual=self.model(x,targets=labels,chunk=11)
            torch.testing.assert_close(actual,expected)
            actual.backward()
            for p,g in zip(self.model.parameters(),gradients):
                torch.testing.assert_close(p.grad,g,atol=2e-6,rtol=3e-5)
        with self.assertRaises(ValueError):self.model(x,targets=torch.full_like(x,-100))
