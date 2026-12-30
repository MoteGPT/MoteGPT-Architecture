"""PEFT correctness tests on generated tensors, no real weight or benchmark data."""
import copy
from dataclasses import asdict
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from . import nf4,peft,portable,chat
from .head import NexusHead,Config,DecodeMemory
from .engine import Execution,accumulate_row,optimize_step
from .chunks import hidden,intervals
from .runlock import open_run,acquire
from .train import HOME,save_state,load_state
from model import ModelConfig,Nano1M


class NF4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614)
        torch.set_num_threads(2)

    def test_packed_codes_and_frozen_input_gradient(self):
        table=torch.tensor(nf4.CODE)
        weight=table.repeat(4).reshape(8,8)
        codes,scale=nf4.quantize(weight)
        self.assertEqual(codes.numel(),32)
        self.assertEqual(codes.dtype,torch.uint8)
        self.assertEqual(int(codes[0]),0x10)
        unit=nf4.NF4Linear(8,8,codes,scale)
        torch.testing.assert_close(unit.dense(),weight,rtol=0,atol=0)
        x=torch.randn(3,8,requires_grad=True)
        a=x.detach().clone().requires_grad_()
        saved=[]
        with torch.autograd.graph.saved_tensors_hooks(lambda v:(saved.append(tuple(v.shape)) or v),lambda v:v):
            y=unit(x)
            y.sum().backward()
        F.linear(a,unit.dense()).sum().backward()
        torch.testing.assert_close(y,F.linear(a,unit.dense()))
        torch.testing.assert_close(x.grad,a.grad)
        self.assertNotIn((8,8),saved)
        self.assertFalse(list(unit.parameters()))
        z,s=nf4.quantize(torch.zeros(3,7))
        self.assertTrue(torch.equal(nf4.NF4Linear(3,7,z,s).dense(),torch.zeros(3,7)))

    def test_lora_gradient_and_nf4_merged_equivalence(self):
        dense=nn.Linear(64,32,bias=False).requires_grad_(False)
        orig=dense.weight.detach().clone()
        spec=peft.Spec.create("qlora",8,16.,0.,"all",14)
        q=nf4.NF4Linear.from_linear(dense)
        codes=q.packed.clone(); scales=q.scales.clone()
        self.assertLess(q.packed_bytes,orig.numel()*4)
        l=peft.LoRALinear(q,spec)
        x=torch.randn(5,64)
        torch.testing.assert_close(l(x),q(x),rtol=0,atol=0)
        with torch.no_grad(): l.B.normal_(std=.03)
        a=x.clone().requires_grad_()
        a2=x.clone().requires_grad_()
        A=l.A.detach().clone().requires_grad_()
        B=l.B.detach().clone().requires_grad_()
        result=l(a)
        ref=F.linear(a2,q.dense())+F.linear(F.linear(a2,A),B)*l.scale
        result.square().sum().backward()
        ref.square().sum().backward()
        torch.testing.assert_close(result,ref)
        torch.testing.assert_close(a.grad,a2.grad)
        torch.testing.assert_close(l.A.grad,A.grad)
        torch.testing.assert_close(l.B.grad,B.grad)
        merged=F.linear(x,q.dense()+l.B@l.A*l.scale)
        torch.testing.assert_close(l(x),merged,rtol=1e-4,atol=2e-6)
        self.assertTrue(torch.equal(q.packed,codes))
        self.assertTrue(torch.equal(q.scales,scales))
        self.assertTrue(torch.equal(dense.weight,orig))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        self.config=Config(width=24,heads=2,head_dim=8,vocab=31,context=32)
        self.project=nn.Linear(24,31,bias=False).requires_grad_(False)

    def make(self,dropout=0.):
        class Fixture(nn.Module):
            def __init__(self):
                super().__init__()
                spec=peft.Spec.create("lora",4,8.,dropout,"qv",14)
                self._nexus_peft=spec;self._nexus_quant_id=None
                self.l=peft.LoRALinear(nn.Linear(24,24,bias=False).requires_grad_(False),spec)
            def forward(self,x):
                return checkpoint(self.l,x,use_reentrant=False,preserve_rng_state=True)
        return Fixture(),NexusHead(self.config)

    def test_logical_target_weight_and_lora_vjp(self):
        model,head=self.make()
        with torch.no_grad():
            model.l.B.normal_(std=.02)
            head.output.weight.normal_(std=.02)
        other,h2=copy.deepcopy(model),copy.deepcopy(head)
        inputs=torch.randn(2,13,24)
        tokens=torch.randint(1,30,(2,13))
        pos=[torch.tensor([8]),torch.arange(3,12)]
        labels=[torch.tensor([11]),torch.arange(1,10)]
        full=model(inputs)
        direct=sum(head.loss_rows(full[i],tokens[i],pos[i],labels[i],self.project) for i in range(2))/10
        direct.backward()
        execution=Execution(query_chunk=3,peft_train=True)
        total=0.
        for i in range(2):
            raw=other(inputs[i:i+1])[0]
            proxy=raw.detach().requires_grad_()
            total=total+accumulate_row(h2,proxy,tokens[i],pos[i],labels[i],self.project,10,execution,"cpu")
            raw.backward(proxy.grad)
        torch.testing.assert_close(total,direct.detach(),rtol=2e-5,atol=2e-6)
        for a,b in zip(list(model.parameters())+list(head.parameters()),list(other.parameters())+list(h2.parameters())):
            if a.requires_grad:
                torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=2e-6)
            else:
                self.assertIsNone(a.grad);self.assertIsNone(b.grad)

    def test_nonzero_dropout_resume_and_immutable_source(self):
        initial,head=self.make(.2)
        model,h=copy.deepcopy(initial),copy.deepcopy(head)
        other,h2=copy.deepcopy(initial),copy.deepcopy(head)
        opt=torch.optim.AdamW(list(h.parameters())+peft.trainable(model),lr=1e-3)
        opt2=torch.optim.AdamW(list(h2.parameters())+peft.trainable(other),lr=1e-3)
        values=torch.randn(9,24)
        tokens=torch.randint(1,30,(9,))
        positions=torch.tensor([2,4,8]);labels=torch.tensor([1,4,5])
        def step(m,head,optimizer,n):
            torch.manual_seed(71+n*7919)
            optimizer.zero_grad(set_to_none=True)
            out=m(values)
            head.loss_rows(out,tokens,positions,labels,self.project).backward()
            optimizer.step()
        step(model,h,opt,1);step(model,h,opt,2)
        step(other,h2,opt2,1)
        spec,quant=peft.metadata(other)
        cfg={"fixture":True,"peft":spec,"quantized":quant}
        with tempfile.TemporaryDirectory(prefix="peft_qa_",dir=HOME) as dn:
            path=Path(dn).resolve()
            self.assertEqual(path.parent,HOME.resolve())
            save_state(path,h2,opt2,cfg,1,3,base_model=other)
            resumed,rh=copy.deepcopy(initial),copy.deepcopy(head)
            ro=torch.optim.AdamW(list(rh.parameters())+peft.trainable(resumed),lr=1e-3)
            self.assertEqual(load_state(path,rh,optimizer=ro,configuration=cfg,base_model=resumed,allow_fixture=True),(1,3))
            step(resumed,rh,ro,2)
            for a,b in zip(list(model.parameters())+list(h.parameters()),list(resumed.parameters())+list(rh.parameters())):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertTrue(torch.equal(resumed.l.base_layer.weight,initial.l.base_layer.weight))

    def test_end_to_end_tiny_nf4_backbone_checkpointed_gradients(self):
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.base=Nano1M(ModelConfig(vocab_size=31,d_model=24,n_layer=14,n_head=4,n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=64,smear=True))
                self.gate=nn.Linear(24,1)
                self.memory=False
                self.moe=False
                self.window=8
                self.fp8=False
                self.extended=None
            def head(self,x): return F.linear(x,self.base.embed.weight)
        base=Tiny().requires_grad_(False)
        packed=peft.make_cache(base)
        cid=peft.content_id(packed)
        spec=peft.Spec.create("qlora",4,8.,0.,"all",14)
        peft.attach(base,spec,packed_state=packed,expected_content_id=cid)
        peft.training(base,True)
        head=NexusHead(self.config)
        params=list(head.parameters())+peft.trainable(base)
        optimizer=torch.optim.AdamW(params,lr=1e-3)
        row=([1,4,8,2,9,10,5,7,10,11,12,4,8,2,16,2],8)
        before={k:v.clone() for k,v in base.state_dict().items() if not k.endswith((".A",".B"))}
        loss,count=optimize_step(base,head,optimizer,[row],"cpu",Execution(peft_train=True,backbone_mode="grouped",query_chunk=3,microbatch=1))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(count,8)
        self.assertTrue(any(m.B.abs().sum().item()>0 for m in base.modules() if isinstance(m,peft.LoRALinear)))
        for k,v in before.items():
            self.assertTrue(torch.equal(v,base.state_dict()[k]))
        self.assertFalse(any(p.grad is not None for p in base.parameters() if not p.requires_grad))

    def test_crossplatform_lock_retry_empty_and_partial(self):
        with tempfile.TemporaryDirectory(prefix="lock_qa_",dir=HOME) as dn:
            path=Path(dn).resolve()/"run"
            self.assertEqual(path.parent.parent,HOME.resolve())
            with open_run(path,False):
                with self.assertRaises(RuntimeError): open_run(path,False)
            with open_run(path,False): pass
            (path/"adapter-0.pending").touch()
            with self.assertRaises(ValueError): open_run(path,False)


class PrefixTests(unittest.TestCase):
    def test_append_invariance_across_native_and_segment_boundaries(self):
        def fake(ids,passes):
            return ids.float().cumsum(1).unsqueeze(-1),None
        full=torch.ones(1,4099,dtype=torch.long)
        result=hidden(fake,full)
        self.assertEqual(result[0,1899,0].item(),1900)
        for n in (1024,1900,2048,2049,3071,3072,3073,4098):
            shorter=hidden(fake,full[:,:n])
            torch.testing.assert_close(shorter,result[:,:n],rtol=0,atol=0)
        self.assertEqual(intervals(2049),[(0,0,2048),(1792,2048,2049)])

    def test_first_distribution_independent_of_requested_limit(self):
        torch.manual_seed(21)
        model=nn.Module()
        model.base=nn.Module()
        model.base.embed=nn.Embedding(31,24).requires_grad_(False)
        model.head=nn.Linear(24,31,bias=False).requires_grad_(False)
        model.eval()
        memory=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=31,context=16384)).eval()
        class Cache:
            def __init__(self,model,passes,capacity,*args):
                self.model=model;self.last=None
            def step(self,ids):
                x=self.model.base.embed(ids).cumsum(1)
                if self.last is not None: x=x+self.last
                self.last=x[:,-1:]
                return x
        recorded=[]
        def record(bank,project,forbidden=()):
            recorded.append(bank.probabilities(project).clone())
            return torch.tensor([7376]) # stop after recording the first distribution
        with patch.object(chat,"Request25",Cache),patch.object(chat,"RequestKV",Cache),patch.object(DecodeMemory,"next_token",record):
            for limit in (32,256):
                list(chat.generate(model,memory,[1]*1900,limit))
        self.assertEqual(len(recorded),2)
        torch.testing.assert_close(recorded[0],recorded[1],rtol=0,atol=0)


class PortableTests(unittest.TestCase):
    def test_compact_synthetic_geometry(self):
        # Full Pilot20 shape but generated zero fixtures, NEVER user weights.
        cfg=asdict(ModelConfig(vocab_size=30003,d_model=768,n_layer=14,n_head=12,n_kv_head=2,head_dim=64,d_ff=5120,max_seq_len=2048,smear=True))
        meta=portable.template(cfg)
        heavy=portable.heavy_keys(meta)
        self.assertEqual(len(heavy),84)
        residual={name:torch.zeros(t.shape,dtype=t.dtype) for name,t in meta.state_dict().items() if name not in heavy}
        packed={}
        for name,_,_,layer in peft.layers(meta):
            n=nf4.sizes(layer.out_features,layer.in_features)
            packed[name]={"packed":torch.full((n*32,),0x77,dtype=torch.uint8),"scales":torch.zeros(n)}
        cid=peft.content_id(packed)
        spec=peft.Spec.create("qlora",2,4.,0.,"qv",1)
        model=portable.assemble(cfg,residual,packed,spec,cid)
        self.assertEqual(peft.metadata(model)[1],cid)
        self.assertEqual(sum(isinstance(m,nf4.NF4Linear) for m in model.modules()),84)
        self.assertEqual(sum(isinstance(m,peft.LoRALinear) for m in model.modules()),2)
        self.assertFalse(any(t.is_meta for t in (*model.parameters(),*model.buffers())))
        # Archived quantized matrices may not be replaced by random weights.
        self.assertEqual(model.base.blocks[0].mlp.up.packed[0].item(),0x77)


if __name__=="__main__":
    unittest.main(verbosity=2)
