"""Nexus inference correctness, request isolation and memory bounds.
Synthetic weights only. No latency/throughput or task-quality benchmarking.
"""
import math
import hashlib
import io
import tempfile
import weakref
import zipfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from . import nf4,peft,chat,base,portable
from .head import NexusHead,Config,DecodeMemory
from .inference import physical_span,grouped_single,CompactRequest
from .fixture import Tiny,create
from .chunks import hidden as chunk_hidden
from .train import segment_contract
from v25.architecture import Slot,Request25


class TiledNF4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    @staticmethod
    def layer(inp,out,bias=False):
        return nf4.NF4Linear.from_linear(nn.Linear(inp,out,bias=bias).requires_grad_(False)).eval()

    def test_exact_row_tiles_all_codes_odd_width_zero_scale(self):
        weight=torch.tensor(nf4.CODE).repeat(5)[:65].reshape(13,5)
        weight[-1,4]=0
        packed,scales=nf4.quantize(weight)
        q=nf4.NF4Linear(13,5,packed,scales).eval()
        z=self.layer(7,3)
        z.packed.fill_(0x77);z.scales.zero_()
        for layer in (q,z,self.layer(13,17)):
            for tile in (1,4,8):
                for dtype in (torch.float32,torch.bfloat16):
                    lut=nf4.pair_lut(layer.table)
                    rows=[nf4.dequantize_rows(layer,i,min(i+tile,layer.out_features),dtype,lut)
                          for i in range(0,layer.out_features,tile)]
                    torch.testing.assert_close(torch.cat(rows),layer.dense(dtype),rtol=0,atol=0)
                    self.assertLessEqual(max(x.numel() for x in rows),tile*layer.in_features)
                    self.assertGreaterEqual(nf4.tiled_workspace_bound(layer,tile),max(x.numel()*x.element_size() for x in rows))

    def test_tiled_strided_linear_and_cpu_autocast_grad(self):
        q=self.layer(13,17,bias=True)
        x=torch.randn(2,7,26)[...,::2]
        self.assertFalse(x.is_contiguous())
        reference=q(x)
        runtime=nf4.RequestRuntime(q,tile_rows=4,cache_bytes=0)
        with torch.inference_mode(),nf4.use_runtime(runtime):
            tiled=q(x)
        self.assertEqual(tiled.dtype,reference.dtype)
        torch.testing.assert_close(tiled,reference,rtol=1e-5,atol=1e-6)
        self.assertEqual(runtime.resident_bytes,0)
        # Explicit CPU autocast must dispatch the same compute dtype as dense.
        a=x.detach().clone().requires_grad_();b=x.detach().clone().requires_grad_()
        with torch.autocast("cpu",dtype=torch.bfloat16):
            ref=q(a);expected=F.linear(b,q.dense(),q.bias)
        self.assertEqual(ref.dtype,torch.bfloat16)
        self.assertEqual(ref.dtype,expected.dtype)
        torch.testing.assert_close(ref,expected,rtol=.02,atol=.008)
        ref.float().sum().backward();expected.float().sum().backward()
        torch.testing.assert_close(a.grad,b.grad,rtol=.02,atol=.008)
        with torch.inference_mode(),torch.autocast("cpu",dtype=torch.bfloat16),nf4.use_runtime(runtime):
            amp=q(x)
        self.assertEqual(amp.dtype,torch.bfloat16)
        torch.testing.assert_close(amp,ref.detach(),rtol=.02,atol=.008)

    def test_pinned_cache_no_thrash_budget_invalidation_and_isolation(self):
        m=nn.Module()
        m.blocks=nn.ModuleList([self.layer(13,17) for _ in range(14)])
        m.eval()
        one=13*17*4
        rt=nf4.RequestRuntime(m,tile_rows=4,cache_bytes=2*one)
        self.assertEqual(len(rt.selected),2)
        self.assertTrue(all(any(x is m.blocks[i] for i in range(3,11)) for x in rt.selected))
        x=torch.randn(3,13)
        with torch.inference_mode(),nf4.use_runtime(rt):
            for layer in m.blocks:layer(x)
            self.assertEqual(rt.resident_bytes,2*one)
            self.assertEqual(set(rt.cache),rt.selected)
            old={layer:item[1] for layer,item in rt.cache.items()}
            for layer in m.blocks:layer(x)
            for layer,dense in old.items():self.assertIs(rt.cache[layer][1],dense)
            chosen=next(iter(rt.selected))
            expected=F.linear(x,chosen.dense())
            torch.testing.assert_close(chosen(x),expected)
            self.assertRaises(ValueError,lambda:self.layer(13,17)(x))
        with torch.no_grad():chosen.scales.mul_(2)
        with torch.inference_mode(),nf4.use_runtime(rt):
            changed=chosen(x)
            torch.testing.assert_close(changed,F.linear(x,chosen.dense()))
            self.assertIsNot(rt.cache[chosen][1],old[chosen])
            self.assertLessEqual(rt.resident_bytes,rt.cache_budget)
        with torch.inference_mode(),torch.autocast("cpu",dtype=torch.bfloat16),nf4.use_runtime(rt):
            updated=chosen(x)
            self.assertEqual(updated.dtype,torch.bfloat16)
            self.assertEqual(rt.cache[chosen][1].dtype,torch.bfloat16)
            self.assertLessEqual(rt.resident_bytes,rt.cache_budget)
        rt.clear();self.assertEqual(rt.resident_bytes,0);self.assertEqual(rt.cache,{})
        with self.assertRaises(ValueError):
            with nf4.use_runtime(rt):pass
        # The request cache must not escape to train/autograd.
        x=x.detach().requires_grad_()
        chosen(x).square().sum().backward()
        self.assertIsNotNone(x.grad)

    def test_invalidate_releases_old_dense_before_replacement(self):
        q=self.layer(129,65)
        size=129*65*4
        rt=nf4.RequestRuntime(q,tile_rows=16,cache_bytes=size)
        x=torch.randn(1,129)
        with torch.inference_mode(),nf4.use_runtime(rt):q(x)
        ref=weakref.ref(rt.cache[q][1])
        self.assertIsNotNone(ref())
        with torch.no_grad():q.scales.mul_(2)
        original=rt._fill
        def fill(*args):
            self.assertIsNone(ref(),"Old cache tensor survived into replacement allocation")
            self.assertEqual(rt.resident_bytes,0)
            return original(*args)
        with patch.object(rt,"_fill",side_effect=fill):
            with torch.inference_mode(),nf4.use_runtime(rt):q(x)
        self.assertEqual(rt.resident_bytes,size)
        self.assertIsNone(ref())

    def test_inference_created_source_not_cached(self):
        with torch.inference_mode():
            q=self.layer(13,17)
            rt=nf4.RequestRuntime(q,tile_rows=4,cache_bytes=13*17*4)
            x=torch.randn(2,13)
            with nf4.use_runtime(rt):out=q(x)
            self.assertEqual(rt.resident_bytes,0)
            torch.testing.assert_close(out,F.linear(x,q.dense()),rtol=1e-5,atol=1e-6)


class PortableDeployTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    def test_streamed_zip_member_and_exact_fingerprint_views(self):
        data={"sample":torch.randn(100,33)}
        buf=io.BytesIO();torch.save(data,buf)
        raw=buf.getvalue();digest=hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory(prefix="portable_stream_qa_",dir=Path(__file__).resolve().parent) as dn:
            path=Path(dn)/"fixture.zip"
            with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:z.writestr("fixture.pt",raw)
            with zipfile.ZipFile(path) as z:
                got=portable._load_member(z,"fixture.pt",digest,len(raw)+1,spool_mib=0)
                torch.testing.assert_close(got["sample"],data["sample"],rtol=0,atol=0)
                with self.assertRaises(ValueError):portable._load_member(z,"fixture.pt","0"*64,len(raw)+1,spool_mib=0)
                with self.assertRaises(ValueError):portable._load_member(z,"fixture.pt",digest,len(raw)-1,spool_mib=0)
        model=Tiny().requires_grad_(False)
        packed=peft.make_cache(model)
        ref=hashlib.sha256()
        for name in sorted(packed):
            ref.update(name.encode("ascii")+b"\x00")
            for key in ("packed","scales"):ref.update(packed[name][key].contiguous().cpu().numpy().tobytes())
        self.assertEqual(peft.content_id(packed),ref.hexdigest())
        omitted={name+".weight" for name,_,_,_ in peft.layers(model)}
        state=model.state_dict();ref=hashlib.sha256()
        for name in sorted(set(state)-omitted):
            value=state[name].detach().cpu().contiguous()
            ref.update((name+":"+str(tuple(value.shape))+":float32\0").encode("ascii"))
            ref.update(value.numpy().tobytes())
        self.assertEqual(peft.residual_fingerprint(model),ref.hexdigest())

    def test_portable_only_never_loads_dense_source(self):
        spec=peft.Spec.create("qlora",4,8.,0.,"qv",1)
        tiny=Tiny().requires_grad_(False).eval()
        with patch.object(portable,"load",return_value=tiny) as load,patch.object(base,"load") as dense:
            self.assertIs(base.load_for(spec,portable_only=True),tiny)
            load.assert_called_once_with(spec);dense.assert_not_called()
        with self.assertRaises(ValueError):base.load_for(peft.Spec(),portable_only=True)
        with self.assertRaises(ValueError):base.load_for(spec,portable_only=True,initialization="residual-svd-v1")


class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(617);torch.set_num_threads(2)

    def test_physical_ring_spans_grouped_reference(self):
        k=torch.randn(1,2,6,6);v=torch.randn_like(k)
        slot=Slot(k,v,8,True)
        slot.write(0,k,v)
        saw_wrap=False
        for offset in range(6,23):
            newk=torch.randn(1,2,1,6);newv=torch.randn_like(newk)
            slot.write(offset,newk,newv)
            for n in (1,3,min(8,offset+1)):
                lo=offset+1-n;hi=offset+1
                a,b=slot.range(lo,hi)
                pa,pb,mask=physical_span(slot,lo,hi)
                if mask is not None:
                    saw_wrap=True;self.assertEqual(mask.sum().item(),n)
                    self.assertEqual(pa.data_ptr(),slot.k.data_ptr())
                    self.assertEqual(pb.data_ptr(),slot.v.data_ptr())
                q=torch.randn(1,6,1,6)
                expected=F.scaled_dot_product_attention(q,a.repeat_interleave(3,1),b.repeat_interleave(3,1))
                actual=grouped_single(q,pa,pb,mask)
                torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        self.assertTrue(saw_wrap)
        with self.assertRaises(ValueError):physical_span(slot,0,1)

    def test_grouped_all_mask_amp_and_extreme(self):
        q=torch.randn(1,4,1,6)*100;k=torch.randn(1,2,17,6)*100;v=torch.randn_like(k)
        mask=torch.zeros(17,dtype=torch.bool)
        self.assertTrue(torch.equal(grouped_single(q,k,v,mask),torch.zeros_like(q)))
        mask[3:9]=True
        self.assertTrue(torch.isfinite(grouped_single(q,k,v,mask)).all())
        q=q/100;k=k/100
        expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask[None,:])
        torch.testing.assert_close(grouped_single(q,k,v,mask),expected,rtol=1e-5,atol=1e-6)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            a=grouped_single(q,k,v,mask)
            b=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=mask[None,:])
        self.assertEqual(a.dtype,torch.bfloat16)
        torch.testing.assert_close(a,b,rtol=.02,atol=.008)

    def test_amp_rounds_operands_and_stale_masked_nan(self):
        q=torch.tensor([[[[1000.1,1000.0]],[[1000.1,1000.0]]]])
        k=torch.tensor([[[[1000.,-1000.],[-1000.,1000.]]]])
        v=torch.tensor([[[[1.,1.],[-1.,-1.]]]])
        with torch.autocast("cpu",dtype=torch.bfloat16):
            expected=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1))
            actual=grouped_single(q,k,v)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        q=torch.ones(1,2,1,2)
        k=torch.tensor([[[[1.,1.],[float("nan"),float("nan")],[2.,2.]]]])
        v=torch.tensor([[[[3.,4.],[float("nan"),float("nan")],[float("nan"),float("nan")]]]])
        mask=torch.tensor([True,False,False])
        torch.testing.assert_close(grouped_single(q,k,v,mask),torch.tensor([[[[3.,4.]],[[3.,4.]]]]))
        self.assertTrue(torch.equal(grouped_single(q,k,v,torch.zeros(3,dtype=torch.bool)),torch.zeros_like(q)))

    @torch.no_grad()
    def test_source_free_exact_generation_only_skips_copy_gate(self):
        head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=64),copy_policy="source").eval()
        head.copy_gate.weight.normal_(std=.03);head.output.weight.normal_(std=.03)
        project=nn.Linear(24,30003,bias=False).requires_grad_(False)
        ids=torch.tensor([30000,7375,5,8,7376,7374])
        h=torch.randn(len(ids)+3,24)
        ref=DecodeMemory(head,h[:len(ids)],ids,len(ids)+3)
        compact=DecodeMemory(head,h[:len(ids)],ids,len(ids)+3,compact=True)
        for i in range(3):
            with patch.object(head.copy_gate,"forward",wraps=head.copy_gate.forward) as call:
                a=compact.probabilities(project);self.assertEqual(call.call_count,0)
                b=ref.probabilities(project);self.assertEqual(call.call_count,1)
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
            compact.append(h[len(ids)+i:len(ids)+i+1],4+i)
            ref.append(h[len(ids)+i:len(ids)+i+1],4+i)
        # A source that arrives in a later prefill segment enables pointer.
        with_source=torch.tensor([30000,30002,4,5,7376,7375,8,7376,7374])
        hs=torch.randn(len(with_source),24)
        bank=DecodeMemory(head,hs[:2],with_source[:2],len(with_source),compact=True)
        self.assertFalse(bank._copy_possible)
        bank.append_chunk(hs[2:],with_source[2:])
        self.assertTrue(bank._copy_possible)
        with patch.object(head.copy_gate,"forward",wraps=head.copy_gate.forward) as call:
            bank.probabilities(project);self.assertEqual(call.call_count,1)

    @torch.no_grad()
    def test_full_16k_bank_compact_source_and_no_future(self):
        cfg=Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384)
        head=NexusHead(cfg,copy_policy="source").eval()
        head.output.weight.normal_(std=.03);head.copy_gate.weight.normal_(std=.03)
        ids=torch.tensor([30000,30002]+[8,11,17]*5200+[7376,7375]+[5]*760+[7376,7374])
        self.assertLess(len(ids),16384)
        h=torch.randn(len(ids)+3,24)
        project=nn.Linear(24,30003,bias=False).requires_grad_(False)
        for dtype in (torch.float32,torch.bfloat16):
            ref=DecodeMemory(head,h[:len(ids)],ids,len(ids)+3,dtype)
            compact=DecodeMemory(head,h[:1],ids[:1],len(ids)+3,dtype,compact=True)
            for lo in range(1,len(ids),1024):
                hi=min(len(ids),lo+1024);compact.append_chunk(h[lo:hi],ids[lo:hi])
            n=len(ids)-1
            self.assertTrue(torch.equal(ref.valid[:n],compact.valid[:n]))
            self.assertTrue(torch.equal(ref.read_valid[:n],compact.read_valid[:n]))
            self.assertTrue(torch.equal(ref.previous_ids[:n],compact.previous_ids[:n]))
            self.assertTrue(torch.equal(ref.ids[:len(ids)],compact.ids[:len(ids)]))
            tolerance=(2e-5,2e-6) if dtype==torch.float32 else (.02,.002)
            for a,b in ((ref.keys[:,:n],compact.keys[:,:n]),(ref.values[:,:n],compact.values[:,:n])):
                torch.testing.assert_close(a,b,rtol=tolerance[0],atol=tolerance[1])
            torch.testing.assert_close(ref.probabilities(project),compact.probabilities(project),rtol=tolerance[0],atol=tolerance[1])
            # Generated/control IDs cannot re-open the explicit source region.
            before=compact.valid[:n].clone()
            for i,t in enumerate((30002,4,5)):
                ref.append(h[len(ids)+i:len(ids)+i+1],t)
                compact.append(h[len(ids)+i:len(ids)+i+1],t)
            self.assertTrue(torch.equal(compact.valid[:n],before))
            self.assertFalse(compact.valid[n:].any().item())
            torch.testing.assert_close(ref.probabilities(project),compact.probabilities(project),rtol=tolerance[0],atol=tolerance[1])
            with self.assertRaises(ValueError):compact.append_chunk(h[-1:],torch.tensor([5]))


class StreamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    @staticmethod
    def sample(mode):
        model,head,*_=create(mode,"source")
        peft.training(model,False);head.eval()
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m,peft.LoRALinear):m.B.normal_(std=.02)
            head.output.weight.normal_(std=.02);head.copy_gate.weight.normal_(std=.02)
        return model,head

    @staticmethod
    def force(bank,project,forbidden=()):
        p=bank.probabilities(project)
        if not torch.isfinite(p).all().item():raise AssertionError("Non-finite probability")
        return torch.tensor([base.TOKEN.encode("a").ids[0]],device=p.device)

    def test_stream_amp_reentered_after_every_yield(self):
        model,head=self.sample("head")
        flags=[]
        original=Request25.step
        def step(cache,ids):
            flags.append((torch.is_autocast_enabled("cpu"),torch.is_inference_mode_enabled()))
            return original(cache,ids)
        seq=base.prompt("Fixture","Source")
        with patch.object(chat,"runtime_amp",side_effect=lambda d:torch.autocast("cpu",dtype=torch.bfloat16)),patch.object(Request25,"step",step),patch.object(DecodeMemory,"next_token",self.force):
            stream=chat.generate(model,head,seq,3)
            pieces=[]
            for piece in stream:
                self.assertFalse(torch.is_autocast_enabled("cpu"))
                self.assertFalse(torch.is_inference_mode_enabled())
                self.assertIsNone(nf4._RUNTIME.get())
                pieces.append(piece)
            self.assertEqual("".join(pieces),"aaa")
        self.assertEqual(flags,[(True,True)]*3)

    def test_active_lora_and_merge_rejected_then_inference_only(self):
        model,head=self.sample("lora")
        peft.training(model,True)
        self.assertFalse(model.training)
        with self.assertRaises(ValueError):list(chat.generate(model,head,base.prompt("Q"),1))
        with self.assertRaises(ValueError):peft.merge_for_inference(model)
        peft.training(model,False)
        first=next(m for m in model.modules() if isinstance(m,peft.LoRALinear))
        first.dropout.train(True)
        with self.assertRaises(ValueError):list(chat.generate(model,head,base.prompt("Q"),1))
        peft.training(model,False)
        with patch.object(DecodeMemory,"next_token",self.force):self.assertEqual("".join(chat.generate(model,head,base.prompt("Q"),2)),"aa")
        peft.merge_for_inference(model)
        with self.assertRaises(ValueError):peft.metadata(model)
        with self.assertRaises(ValueError):peft.training(model,True)
        with patch.object(DecodeMemory,"next_token",self.force):self.assertEqual("".join(chat.generate(model,head,base.prompt("Q"),1)),"a")

    def test_paused_stream_model_dropout_weight_and_refine_change_rejected(self):
        prompt=base.prompt("Fixture","Source")
        for mutation in ("training","toggle","weight","depth","head-weight"):
            model,head=self.sample("lora")
            with patch.object(DecodeMemory,"next_token",self.force):
                g=chat.generate(model,head,prompt,3)
                self.assertEqual(next(g),"a")
                if mutation=="training":peft.training(model,True)
                elif mutation=="toggle":
                    peft.training(model,True);peft.training(model,False)
                elif mutation=="weight":
                    with torch.no_grad():next(m for m in model.modules() if isinstance(m,peft.LoRALinear)).B.add_(.01)
                elif mutation=="depth":head.set_refine_steps(1)
                else:
                    with torch.no_grad():head.output.weight.add_(.01)
                with self.assertRaises(ValueError):next(g)
                self.assertFalse(torch.is_inference_mode_enabled())
                self.assertIsNone(nf4._RUNTIME.get())

    def test_incomplete_merge_cannot_be_reused(self):
        model,_=self.sample("lora")
        original=peft.replace;calls=[]
        def interrupted(*a,**kw):
            calls.append(1)
            if len(calls)==2:raise RuntimeError("synthetic interrupt")
            return original(*a,**kw)
        with patch.object(peft,"replace",side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError,"synthetic interrupt"):peft.merge_for_inference(model)
        self.assertTrue(model._nexus_merge_incomplete)
        with self.assertRaises(ValueError):peft.ensure_inference(model)
        with self.assertRaises(ValueError):peft.metadata(model)
        with self.assertRaises(ValueError):peft.training(model,True)

    def test_interleaved_tiled_requests_context_isolated_and_clear(self):
        model,head=self.sample("qlora")
        seq=base.prompt("Fixture","Source")
        runtimes=[];original=nf4.RequestRuntime
        def factory(*args,**kw):
            runtime=original(*args,**kw);runtimes.append(runtime);return runtime
        options=dict(decode_profile="compact",nf4_profile="tiled",nf4_tile_rows=16,nf4_cache_mib=1)
        with patch.object(nf4,"RequestRuntime",side_effect=factory),patch.object(DecodeMemory,"next_token",self.force):
            g1=chat.generate(model,head,seq,3,**options)
            g2=chat.generate(model,head,seq,3,**options)
            self.assertEqual(next(g1),"a")
            self.assertIsNone(nf4._RUNTIME.get())
            self.assertEqual(next(g2),"a")
            self.assertIsNone(nf4._RUNTIME.get())
            self.assertEqual(len(runtimes),2)
            self.assertTrue(all(r.resident_bytes>0 for r in runtimes))
            shared=next(iter(set(runtimes[0].cache)&set(runtimes[1].cache)))
            self.assertIsNot(runtimes[0].cache[shared][1],runtimes[1].cache[shared][1])
            g1.close();self.assertEqual(runtimes[0].resident_bytes,0)
            self.assertGreater(runtimes[1].resident_bytes,0)
            self.assertEqual(next(g2),"a")
            g2.close();self.assertEqual(runtimes[1].resident_bytes,0)
        self.assertFalse(torch.is_inference_mode_enabled())

    def test_unicode_structural_validation_and_segment_guard(self):
        self.assertEqual(chat.scrub("А\xa0Б👩\u200d💻\x1b\x7f\x9b\x00\n\t"),"А\xa0Б👩\u200d💻\n\t")
        model,head=self.sample("head")
        with patch.object(chat.torch,"tensor",side_effect=AssertionError("allocated before validation")):
            for ids,limit in (([999999],1),([1],257),([],1),([True],1),
                              ([30000,7375,30002,4,5,7376,7374],1),
                              ([30000,30002,7376,7375,4,7376,7374],1),
                              ([30000,30002,4,7376,5,7375,6,7376,7374],1)):
                with self.assertRaises(ValueError):list(chat.generate(model,head,ids,limit))
        with torch.no_grad():
            mem=DecodeMemory(head,torch.zeros(1,24),torch.tensor([1]),2)
            def project(x):
                z=torch.zeros(len(x),30003);z[:,7374]=100;z[:,30001]=90;return z
            self.assertEqual(mem.next_token(project).item(),7374)
            self.assertEqual(mem.next_token(project,forbidden=(7374,7375,30000,30002)).item(),30001)
        with self.assertRaises(ValueError):segment_contract({"segments":"length-dependent-v1"})
        with self.assertRaises(ValueError):segment_contract({})
        segment_contract({"fixture":True},allow_fixture=True)
        with self.assertRaises(ValueError):segment_contract({"fixture":True,"segments":"foreign"},allow_fixture=True)

class LongParityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    @staticmethod
    def prompt(length):
        # Canonically framed long source and short question, no test answers
        # injected as metadata; repeated ordinary tokens only exercise cache.
        tail=[7376,7375,5,8,7376,7374]
        n=length-2-len(tail)
        return [30000,30002]+([4,8,11]*((n+2)//3))[:n]+tail

    @staticmethod
    def collect(model,head,prompt,tokens,**kw):
        seen=[]
        def record(bank,project,forbidden=()):
            probs=bank.probabilities(project).detach().clone()
            if not torch.isfinite(probs).all().item():raise AssertionError("Invalid decode probability")
            idx=len(seen);seen.append(probs)
            return torch.tensor([tokens[idx]],device=probs.device)
        with patch.object(DecodeMemory,"next_token",record):
            list(chat.generate(model,head,prompt,len(tokens),**kw))
        if len(seen)!=len(tokens):raise AssertionError("Missing streamed prediction")
        return torch.cat(seen,0)

    @staticmethod
    def teacher(model,head,prompt,tokens,**kw):
        seq=torch.tensor([prompt+tokens[:-1]],dtype=torch.long)
        with torch.inference_mode():
            h=chunk_hidden(model,seq,**kw)[0]
            positions=torch.arange(len(prompt)-1,len(prompt)-1+len(tokens))
            (modified,ptr,gate),successors=head.rows(h,seq[0],positions)
            return head.mixed_probs(modified,ptr,gate,successors,lambda z:base.project(model,z))

    def compare_distribution(self,a,b):
        torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-6)
        torch.testing.assert_close(a.sum(-1),torch.ones(a.shape[0]),rtol=2e-5,atol=2e-6)
        # Functional non-tie argmax invariant; near ties may round differently.
        vals,ids=a.topk(2,-1)
        error=(a-b).abs().amax(-1)
        selected=(vals[:,0]-vals[:,1])>2*error
        self.assertTrue(torch.equal(ids[:,0][selected],b.argmax(-1)[selected]))

    def test_head_lora_qlora_production_and_short_segment_parity(self):
        for mode in ("head","lora","qlora"):
            model,head=StreamTests.sample(mode)
            for prompt,options,teacher_kw in (
                    (self.prompt(127),dict(force_chunked=True,window=64,overlap=16),dict(force=True,window=64,overlap=16)),
                    (self.prompt(2047),{},{}),
                    (self.prompt(3071),{},{})):
                tokens=[6,7,8,9]
                expected=self.teacher(model,head,prompt,tokens,**teacher_kw)
                reference=self.collect(model,head,prompt,tokens,**options)
                bounded=self.collect(model,head,prompt,tokens,decode_profile="compact",**options)
                self.compare_distribution(expected,reference)
                self.compare_distribution(reference,bounded)
                if mode=="qlora":
                    tiled=self.collect(model,head,prompt,tokens,decode_profile="compact",
                        nf4_profile="tiled",nf4_tile_rows=16,nf4_cache_mib=1,**options)
                    self.compare_distribution(reference,tiled)

    def test_actual_max_16k_all_modes_streaming_teacher_parity(self):
        for mode in ("head","lora","qlora"):
            model,head=StreamTests.sample(mode)
            prompt=self.prompt(16382);tokens=[6,7]
            expected=self.teacher(model,head,prompt,tokens)
            settings=dict(nf4_profile="tiled",nf4_tile_rows=16,nf4_cache_mib=1) if mode=="qlora" else {}
            compact=self.collect(model,head,prompt,tokens,decode_profile="compact",**settings)
            self.compare_distribution(expected,compact)

if __name__=="__main__":unittest.main(verbosity=2)
