"""Deployment correctness only; synthetic verified-loader fixtures, no real weights."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref
import torch
import torch.nn.functional as F
from . import tied_w8 as w8,peft,base,chat,train,nf4
from .fixture import create,Tiny
from .head import NexusHead,Config,DecodeMemory,SOURCE_READER
from .engine import Execution,optimize_step,accumulate_step,hidden_groups,teacher_hidden_group
from .encoder import forward
from .chunks import PROFILE as SEGMENT_PROFILE


class TiedW8Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    def test_row_math_tails_zero_bounds_gather_global_projection(self):
        w=torch.randn(131,13)
        w[0].zero_();w[1]=torch.arange(-6,7,dtype=torch.float32)*.125
        w[2,0]=-17;w[3,-1]=.003
        q,s=w8.quantize(w,tile_rows=64)
        q2,s2=w8.quantize(w,tile_rows=256)
        self.assertTrue(torch.equal(q,q2) and torch.equal(s,s2))
        self.assertTrue((q>=-127).all());self.assertEqual(q[0].sum().item(),0);self.assertEqual(s[0].item(),1)
        dense=q.float()*s[:,None]
        self.assertTrue(((dense-w).abs()<=s[:,None]/2+2e-6).all())
        layer=w8.PackedTiedEmbedding(q,s,tile_rows=64)
        self.assertEqual(layer.storage_bytes,w.numel()+4*w.size(0))
        self.assertFalse(isinstance(layer.weight,torch.Tensor))
        self.assertEqual(layer.weight.shape,tuple(w.shape));self.assertEqual(layer.weight.dtype,torch.float32)
        self.assertEqual(list(layer.parameters()),[])
        ids=torch.tensor([[0,130,2],[3,1,7]])
        x=torch.randn(3,5,26)[...,::2]
        with torch.inference_mode():
            torch.testing.assert_close(layer(ids),F.embedding(ids,dense),rtol=0,atol=0)
            torch.testing.assert_close(layer.project(x),F.linear(x,dense),rtol=1e-5,atol=1e-5)
            torch.testing.assert_close(layer.project(x).softmax(-1),F.linear(x,dense).softmax(-1),rtol=1e-5,atol=1e-6)
            with self.assertRaises((IndexError,RuntimeError)):layer(torch.tensor([-1]))
            with self.assertRaises((IndexError,RuntimeError)):layer(torch.tensor([131]))
            with self.assertRaises(TypeError):F.linear(x,layer.weight)
        with torch.inference_mode(),torch.autocast("cpu",dtype=torch.bfloat16):
            self.assertEqual(layer(ids).dtype,torch.float32)
            actual=layer.project(x);expected=F.linear(x,dense)
            self.assertEqual(actual.dtype,torch.bfloat16)
            torch.testing.assert_close(actual,expected,rtol=.02,atol=.008)
        with self.assertRaises(ValueError):layer(ids)
        with self.assertRaises(ValueError):layer.train(True)
        with self.assertRaises(ValueError):layer.state_dict()
        with self.assertRaises(ValueError):layer.half()
        self.assertEqual(layer.codes.dtype,torch.int8);self.assertEqual(layer.scales.dtype,torch.float32)
        with self.assertRaises(ValueError):w8.quantize(torch.tensor([[float("nan")]]))
        with self.assertRaises(ValueError):w8.quantize(torch.tensor([[1e-44]]))
        damaged=q.clone();damaged[1,2]=-128
        with self.assertRaises(ValueError):w8.PackedTiedEmbedding(damaged,s)
        damaged=s.clone();damaged[0]=2.
        with self.assertRaises(ValueError):w8.PackedTiedEmbedding(q,damaged)

    def test_cache_canonical_against_live_source_even_rehashed(self):
        weight=torch.randn(131,13);weight[0].zero_()
        identity=w8._identity(weight,"dense-pinned-pilot20")
        with tempfile.TemporaryDirectory() as dn,patch.object(w8,"CACHE",Path(dn).resolve()):
            q,s=w8._packed(weight,identity,tile_rows=64,persist=True)
            a,b=w8._packed(weight,identity,tile_rows=256,persist=True)
            self.assertTrue(torch.equal(q,a) and torch.equal(s,b))
            state=next(Path(dn).glob("*.pt"));manifest=next(Path(dn).glob("*.json"))
            ck=torch.load(state,weights_only=True);ck["codes"][1,0]=42 if ck["codes"][1,0]!=42 else 41
            torch.save(ck,state)
            info=json.loads(manifest.read_text())
            info["sha256"]=hashlib.sha256(state.read_bytes()).hexdigest()
            info["content_sha"]=w8.content_sha(ck["codes"],ck["scales"])
            manifest.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError,"not canonical"):w8._packed(weight,identity,tile_rows=64,persist=True)
            state.unlink();manifest.unlink()
            state.write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError,"Incomplete"):w8._packed(weight,identity,tile_rows=64,persist=True)
            self.assertEqual(state.read_bytes(),b"partial")

    @staticmethod
    def source(mode,*,policy="source",status=False):
        net,head,opt,execution,cfg=create(mode,policy)
        if policy=="source":
            head=NexusHead(head.cfg,copy_policy=policy,reader_policy=SOURCE_READER,answerability=status)
        with torch.no_grad():
            for module in net.modules():
                if isinstance(module,peft.LoRALinear):module.B.normal_(std=.002)
            head.copy_gate.bias.fill_(.25)
        opt=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
        peft.training(net,False);head.eval()
        # This is an explicit test-only substitution of verifier results for
        # tiny synthetic weights. Production CLI never contains a fixture flag.
        net._nexus_verified_source=dict(base.BASE_ID)
        cfg=dict(cfg,reader_policy=head.reader_policy,fixture=False,segments=SEGMENT_PROFILE)
        if status:
            from . import answerability
            cfg["answerability_supervision"]=dict(profile=answerability.PROFILE,weight=.03,
                implementation_sha=answerability.implementation_sha(),classes=list(answerability.CLASSES),scope="paired-grounded-v3",diagnostic_only=True)
            # Test receipt uses actual status weights, not a curriculum.
            # Build the fixture as nonstatus for real checkpoint paths below.
        return net,head,opt,cfg

    def deployment(self,mode,*,status=False,portable=False,with_checkpoint=True):
        model,head,opt,cfg=self.source(mode,status=status)
        if portable:
            from . import portable as p
            del model._nexus_verified_source
            model._nexus_verified_portable=p.ARCHIVE_SHA
        q,s=w8.quantize(model.base.embed.weight)
        ref=copy.deepcopy(model)
        refhead=copy.deepcopy(head)
        with torch.no_grad():ref.base.embed.weight.copy_(q.float()*s[:,None])
        with patch.object(w8,"CANONICAL_SHAPE",(30003,24)):
            w8.mark_source(model)
            if with_checkpoint:
                with tempfile.TemporaryDirectory() as dn:
                    path=Path(dn).resolve()
                    train.save_state(path,head,opt,cfg,1,10,base_model=model)
                    self.assertEqual(train.load_state(path,head,base_model=model,w8_ready=True),(1,10))
            else:
                w8.mark_adapter(model,head,dict(base=base.BASE_ID,training=cfg,sha256="9"*64,step=1))
            old=weakref.ref(model.base.embed.weight)
            # Source fixture optimizer may reference the LoRA/head params but
            # never the frozen tied weight.
            w8.prepare(model,head,"cpu",tile_rows=256)
            self.assertIsNone(old(),"Dense tied matrix retained after W8 conversion")
        return model,head,ref,refhead

    def test_source_receipt_mutation_or_unverified_and_checkpoint_reject(self):
        model,head,opt,cfg=self.source("lora")
        with patch.object(w8,"CANONICAL_SHAPE",(30003,24)):
            del model._nexus_verified_source
            with self.assertRaisesRegex(ValueError,"lacks verified"):w8.mark_source(model)
            model._nexus_verified_source=dict(base.BASE_ID)
            w8.mark_source(model)
            with self.assertRaisesRegex(ValueError,"adapter changed"):w8.prepare(model,head,"cpu")
            ck=dict(base=base.BASE_ID,training=cfg,sha256="9"*64,step=1)
            w8.mark_adapter(model,head,ck)
            with torch.no_grad():head.match.add_(.1)
            with self.assertRaisesRegex(ValueError,"adapter changed"):w8.prepare(model,head,"cpu")
            w8.mark_adapter(model,head,ck)
            with torch.no_grad():model.base.embed.weight[0].add_(.1)
            with self.assertRaisesRegex(ValueError,"source changed"):w8.prepare(model,head,"cpu")
        model,head,_,_=self.deployment("head")
        row=(base.prompt("a","b")+[4,7376,30001],len(base.prompt("a","b")))
        execution=Execution()
        for call in (lambda:peft.training(model,True),lambda:peft.merge_for_inference(model),
                     lambda:peft.attach(model,peft.Spec()),lambda:peft.state_dict(model),
                     lambda:peft.metadata(model),lambda:peft.residual_fingerprint(model),
                     lambda:peft.load_state(model,{}),lambda:peft.trainable(model),
                     lambda:train.apply_checkpoint({},head,base_model=model),
                     lambda:train.save_state(None,head,None,{},1,1,base_model=model),
                     lambda:train.load_state(None,head,base_model=model),
                     lambda:optimize_step(model,head,None,[row],"cpu",execution),
                     lambda:accumulate_step(model,head,[row],"cpu",execution,3),
                     lambda:hidden_groups(model,[row],"cpu",execution),
                     lambda:teacher_hidden_group(model,[row],[()], "cpu",execution),
                     lambda:forward(model,torch.tensor([row[0]])),
                     lambda:model.state_dict(),lambda:model.load_state_dict({}),
                     lambda:list(chat.generate(model,None,base.prompt("A",""),1))):
            with self.assertRaisesRegex(ValueError,"W8"):call()
        with torch.no_grad(),peft.frozen_teacher():
            with self.assertRaisesRegex(ValueError,"teacher"):base.project(model,torch.zeros(1,24))
        self.assertFalse(hasattr(model,"_nexus_vocab"))
        base.prepare_projection(model);self.assertFalse(hasattr(model,"_nexus_vocab"))
        with torch.inference_mode(),self.assertRaises(TypeError):model.head(torch.zeros(1,24))

    @staticmethod
    def _stream(model,head,prompt,*,mode="reference",cache=True,tiled=False,diagnostic=False):
        actual=[];reports=[]
        def record(bank,project,forbidden=()):
            p=bank.probabilities(project)
            actual.append(p.detach().cpu().clone())
            # Predetermine one ordinary token to test multiple observed
            # continuations, independently of near-tie numerical argmax.
            return torch.tensor([base.TOKEN.encode("a").ids[0]],device=p.device)
        with patch.object(DecodeMemory,"next_token",record):
            output=list(chat.generate(model,head,prompt,3,decode_profile=mode,ring_cache=cache,
                        nf4_profile="tiled" if tiled else "reference",nf4_tile_rows=64,
                        status_callback=reports.append if diagnostic else None))
        return output,actual,reports

    def test_actual_stream_all_modes_normal_long_and_global_mixture(self):
        prompts=[base.prompt("Question?",""),base.prompt("Code?","A"+" text"*2040+" Code=green.")]
        self.assertGreater(len(prompts[1]),2048)
        for peft_mode in ("head","lora","qlora"):
            model,head,ref,refhead=self.deployment(peft_mode,portable=peft_mode=="qlora")
            for ids in prompts:
                for mode,cache in (("reference",True),("compact",True),("reference",False)) if len(ids)<2048 else (("compact",True),):
                    a,pa,_=self._stream(model,head,ids,mode=mode,cache=cache,tiled=peft_mode=="qlora")
                    b,pb,_=self._stream(ref,refhead,ids,mode=mode,cache=cache,tiled=False)
                    self.assertEqual(a,b);self.assertEqual(len(pa),3)
                    for x,y in zip(pa,pb):
                        torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-7)
                        torch.testing.assert_close(x.sum(-1),torch.ones_like(x.sum(-1)),rtol=2e-5,atol=2e-6)
            self.assertFalse(hasattr(model,"_nexus_vocab"))
            self.assertEqual(model.base.embed.codes.numel(),30003*24)

    def test_actual_max_16k_all_modes_against_dequantized_reference(self):
        from .test_inference import LongParityTests
        ids=LongParityTests.prompt(16381)
        for mode in ("head","lora","qlora"):
            model,head,ref,refhead=self.deployment(mode)
            a,pa,_=self._stream(model,head,ids,mode="compact",tiled=mode=="qlora")
            b,pb,_=self._stream(ref,refhead,ids,mode="compact")
            self.assertEqual(a,b);self.assertEqual(len(pa),3)
            for x,y in zip(pa,pb):
                torch.testing.assert_close(x,y,rtol=3e-4,atol=2e-6)
                torch.testing.assert_close(x.sum(-1),y.sum(-1),rtol=2e-5,atol=2e-6)
                values,top=y.topk(2,-1)
                non_tie=(values[...,0]-values[...,1])>2*(x-y).abs().amax(-1)
                self.assertTrue(torch.equal(top[...,0][non_tie],x.argmax(-1)[non_tie]))

    def test_w8_diagnostic_and_paused_version_reject(self):
        model,head,ref,refhead=self.deployment("lora",status=True,with_checkpoint=False)
        ids=base.prompt("Code?","Code=green.")
        a,pa,ra=self._stream(model,head,ids,mode="compact",diagnostic=True)
        b,pb,rb=self._stream(ref,refhead,ids,mode="compact",diagnostic=True)
        self.assertEqual(a,b)
        self.assertEqual(len(ra),1);self.assertEqual(set(ra[0]),set(rb[0]))
        torch.testing.assert_close(torch.tensor(list(ra[0].values())),torch.tensor(list(rb[0].values())),atol=1e-6,rtol=1e-6)
        _,_,empty=self._stream(model,head,base.prompt("Hello",""),diagnostic=True)
        self.assertEqual(empty,[None])
        def record(bank,project,forbidden=()):
            return torch.tensor([base.TOKEN.encode("a").ids[0]])
        with patch.object(DecodeMemory,"next_token",record):
            g=chat.generate(model,head,ids,2)
            next(g)
            with torch.no_grad():model.base.embed.scales[0].mul_(2.)
            with self.assertRaisesRegex(ValueError,"changed during request"):next(g)
            with self.assertRaisesRegex(ValueError,"unchanged selected adapter"):list(chat.generate(model,head,ids,1))
        model,head,_,_=self.deployment("head")
        model.window=16
        with self.assertRaisesRegex(ValueError,"unchanged selected adapter"):list(chat.generate(model,head,ids,1))
        model._nexus_w8_profile="foreign"
        with self.assertRaisesRegex(ValueError,"unknown tied W8"):list(chat.generate(model,head,ids,1))

    def test_actual_cli_selected_adapter_source_and_cache_options(self):
        model,head,opt,cfg=self.source("lora")
        with tempfile.TemporaryDirectory() as dn:
            path=Path(dn).resolve()
            train.save_state(path,head,opt,cfg,1,10,base_model=model)
            def loader(spec,device,**kw):
                self.assertEqual(device,"cpu");self.assertIs(kw.get("w8_source"),True)
                return w8.mark_source(model)
            args=["chat","--adapter","fixture","--w8-vocab","--w8-cache","--prompt","Hello","--limit","1","--decode-profile","compact","--refine-steps","1"]
            def head_factory(*args,**kw):
                return NexusHead(head.cfg,*args,**kw)
            with patch.object(w8,"CANONICAL_SHAPE",(30003,24)),patch.object(w8,"CACHE",path/"cache"),patch.object(chat,"directory",return_value=path),patch.object(base,"load_for",side_effect=loader),patch.object(chat,"NexusHead",side_effect=head_factory),patch("sys.argv",args),patch("sys.stdout",new_callable=io.StringIO) as out:
                chat.main()
                self.assertIn("Tied W8 experimental deployment",out.getvalue())
                self.assertIn("MoteGPT>",out.getvalue())
            self.assertTrue(w8.active(model))
            self.assertEqual(len(list((path/"cache").glob("*.pt"))),1)
            for args in (["chat","--w8-vocab"],["chat","--w8-cache"],["chat","--adapter","x","--merge-peft","--w8-vocab"]):
                with patch("sys.argv",args),patch("sys.stderr",new_callable=io.StringIO),self.assertRaises(SystemExit):chat.main()


if __name__=="__main__":unittest.main()
