"""Fixed-Q residual init mathematical and lineage invariants; no quality scoring."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
from . import peft,nf4,base
from .train import HOME,save_state,load_state


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614)
        torch.set_num_threads(2)

    def layer(self,out_features,in_features,rank=4,alpha=9.):
        src=nn.Linear(in_features,out_features,bias=False).requires_grad_(False)
        spec=peft.Spec.create("qlora",rank,alpha,0.,"all",14)
        q=nf4.NF4Linear.from_linear(src)
        return src,peft.LoRALinear(q,spec)

    def test_exact_thin_svd_scale_and_gradients(self):
        src,layer=self.layer(17,13)
        original=src.weight.clone();codes=layer.base_layer.packed.clone();scales=layer.base_layer.scales.clone()
        residual=original-layer.base_layer.dense()
        u,s,vh=torch.linalg.svd(residual,full_matrices=False)
        expected=(u[:,:4]*s[:4])@vh[:4]
        rng=torch.get_rng_state().clone()
        peft.initialize_residual(layer,src,42)
        delta=(layer.B@layer.A)*layer.scale
        torch.testing.assert_close(delta,expected,rtol=2e-5,atol=2e-7)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(src.weight,original))
        self.assertTrue(torch.equal(codes,layer.base_layer.packed))
        self.assertTrue(torch.equal(scales,layer.base_layer.scales))
        self.assertLess(float((residual-delta).norm().detach()),float(residual.norm()))
        x=torch.randn(3,13,requires_grad=True)
        reference=nn.functional.linear(x,layer.base_layer.dense()+delta)
        torch.testing.assert_close(layer(x),reference,rtol=1e-4,atol=1e-6)
        layer(x).square().sum().backward()
        self.assertGreater(layer.A.grad.abs().sum().item(),0)
        self.assertGreater(layer.B.grad.abs().sum().item(),0)
        self.assertIsNone(src.weight.grad)

    def test_randomized_range_rng_and_no_regression(self):
        src,l1=self.layer(160,144)
        l2=peft.LoRALinear(nf4.NF4Linear.from_linear(src),peft.Spec.create("qlora",4,9.,0.,"all",14))
        rng=torch.get_rng_state().clone()
        with patch.object(torch,"svd_lowrank",wraps=torch.svd_lowrank) as svd:
            peft.initialize_residual(l1,src,123)
            peft.initialize_residual(l2,src,123)
            self.assertEqual(svd.call_count,2)
            self.assertEqual(svd.call_args.kwargs["q"],12)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        d1=(l1.B@l1.A)*l1.scale;d2=(l2.B@l2.A)*l2.scale
        torch.testing.assert_close(d1,d2,rtol=0,atol=0)
        R=src.weight-l1.base_layer.dense()
        self.assertLess(float((R-d1).norm().detach()),float(R.norm()))

    def test_mismatch_and_missing_source_fail_closed(self):
        src,layer=self.layer(17,13)
        oldA=layer.A.detach().clone();oldB=layer.B.detach().clone()
        with torch.no_grad(): src.weight.mul_(2.)
        with self.assertRaisesRegex(ValueError,"do not correspond"):
            peft.initialize_residual(layer,src)
        self.assertTrue(torch.equal(oldA,layer.A))
        self.assertTrue(torch.equal(oldB,layer.B))
        with self.assertRaises(ValueError):
            peft.initialize_residual(layer,src.half())
        spec=peft.Spec.create("qlora")
        with self.assertRaisesRegex(ValueError,"checksum-verified"):
            peft.attach(nn.Module(),spec,initialization="residual-svd-v1")
        with tempfile.TemporaryDirectory(prefix="no_source_qa_",dir=HOME) as dn:
            with patch.object(base,"ROOT",Path(dn)):
                with self.assertRaisesRegex(FileNotFoundError,"exact original FP32"):
                    base.load_for(spec,initialization="residual-svd-v1")
        with self.assertRaises(ValueError):peft.validate_initialization("lora","residual-svd-v1")

    def test_residual_checkpoint_reloads_without_reinitializing(self):
        # The QA fixture uses synthetic source matrices, never user weights.
        # Initialize one real attached packed layer, take a true optimizer
        # update, and verify independent re-attachment plus checkpoint restore.
        from .fixture import Tiny,create,update
        state=create("qlora","source")
        net,head,opt,execution,cfg=state
        torch.manual_seed(614)
        original=Tiny().requires_grad_(False)
        name="base.blocks.13.attn.q_proj"
        peft.initialize_residual(net.get_submodule(name),original.get_submodule(name),614)
        cfg["qlora_init"]="residual-svd-v1"
        count=update(state,2)
        with tempfile.TemporaryDirectory(prefix="svd_qa_",dir=HOME) as dn:
            path=Path(dn).resolve()
            save_state(path,head,opt,cfg,1,count,base_model=net)
            rnet,rhead,ropt,_,rcfg=create("qlora","source") # standard zero-B attach
            with self.assertRaises(ValueError):
                load_state(path,rhead,optimizer=ropt,configuration=dict(rcfg,qlora_init="standard"),base_model=rnet,allow_fixture=True)
            rcfg["qlora_init"]="residual-svd-v1"
            self.assertEqual(load_state(path,rhead,optimizer=ropt,configuration=rcfg,base_model=rnet,allow_fixture=True),(1,count))
            for a,b in zip((*net.parameters(),*head.parameters()),(*rnet.parameters(),*rhead.parameters())):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_exactly_representable_residual_leaves_learnable_adapter(self):
        source=nn.Linear(8,8,bias=False).requires_grad_(False)
        with torch.no_grad(): source.weight.copy_(torch.tensor(nf4.CODE).repeat(4).reshape(8,8))
        layer=peft.LoRALinear(nf4.NF4Linear.from_linear(source),peft.Spec.create("qlora",4,8.,0.,"all",14))
        A=layer.A.detach().clone()
        self.assertTrue(torch.equal(source.weight,layer.base_layer.dense()))
        peft.initialize_residual(layer,source)
        self.assertTrue(torch.equal(A,layer.A))
        self.assertEqual(layer.B.abs().sum().item(),0.)
        layer(torch.randn(4,8)).square().sum().backward()
        self.assertGreater(layer.B.grad.abs().sum().item(),0.)

if __name__=="__main__":
    unittest.main(verbosity=2)
