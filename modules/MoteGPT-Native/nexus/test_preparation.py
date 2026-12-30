"""Cancellation/receipt safety on Tiny synthetic NF4 and actual CLI. No benchmarks."""
import hashlib
import io
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch
from torch import nn
from . import peft,base,portable,train,engine
from .fixture import Tiny
from .head import NexusHead,Config


class PreparationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    @staticmethod
    def model():return Tiny().requires_grad_(False).eval()

    def test_cold_per_matrix_cancel_before_mutating_model_or_cache(self):
        net=self.model();before={k:v.clone() for k,v in net.state_dict().items()};flag=[False];calls=[]
        original=peft.quantize
        def quantize(w):
            calls.append(1);out=original(w);flag[0]=True;return out
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"quantize",side_effect=quantize):
            with self.assertRaisesRegex(peft.PreparationCancelled,"cold NF4 quantization"):
                peft.attach(net,peft.Spec.create("qlora"),persist_quant=True,stop=lambda:flag[0])
            self.assertEqual(len(calls),1)
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.pt").exists())
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.json").exists())
        self.assertFalse(hasattr(net,"_nexus_peft"));self.assertFalse(getattr(net,"_nexus_attach_incomplete",False))
        for k,v in before.items():self.assertTrue(torch.equal(v,net.state_dict()[k]))
        packed=peft.make_cache(net)
        peft.attach(net,peft.Spec.create("qlora"),packed_state=packed,expected_content_id=peft.content_id(packed))
        self.assertEqual(peft.metadata(net)[0]["mode"],"qlora")

    def test_stop_during_staged_state_no_publication_and_retry(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed);flag=[False]
        actual=peft.torch_state
        def published(path,state):
            sha=actual(path,state);flag[0]=True;return sha
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"CANONICAL_NF4_ID",cid),patch.object(peft,"make_cache",return_value=packed):
            with patch.object(peft,"torch_state",side_effect=published),self.assertRaisesRegex(peft.PreparationCancelled,"before durable NF4 receipt"):
                peft.quantized(net,persist=True,stop=lambda:flag[0])
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.pt").exists())
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.json").exists())
            flag[0]=False
            result,actual_cid=peft.quantized(net,persist=True,stop=lambda:flag[0])
            self.assertEqual(actual_cid,cid);self.assertEqual(peft.content_id(result),cid)
            checked,again=peft.quantized(net,persist=False)
            self.assertEqual(again,cid);self.assertEqual(peft.content_id(checked),cid)

    def test_stop_after_complete_receipt_keeps_valid_cache_not_attachment(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed);flag=[False]
        actual=peft.os.link
        def complete(source,path):
            result=actual(source,path)
            if path.name=="pilot20-nf4-g64.json":flag[0]=True
            return result
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"CANONICAL_NF4_ID",cid),patch.object(peft,"make_cache",return_value=packed):
            with patch.object(peft.os,"link",side_effect=complete),self.assertRaisesRegex(peft.PreparationCancelled,"after complete NF4 receipt"):
                peft.attach(net,peft.Spec.create("qlora"),persist_quant=True,stop=lambda:flag[0])
            self.assertTrue((Path(dn)/"pilot20-nf4-g64.pt").is_file())
            self.assertTrue((Path(dn)/"pilot20-nf4-g64.json").is_file())
            self.assertFalse(hasattr(net,"_nexus_peft"))
            flag[0]=False
            peft.attach(net,peft.Spec.create("qlora"),stop=lambda:flag[0])
            self.assertEqual(peft.metadata(net)[1],cid)

    def test_changed_partial_preserved_and_no_smoke_bypass(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed)
        actual=peft.os.link
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"CANONICAL_NF4_ID",cid),patch.object(peft,"make_cache",return_value=packed):
            path=Path(dn)/"pilot20-nf4-g64.pt"
            def replace_after_link(source,dest):
                actual(source,dest)
                if dest==path:
                    dest.unlink();dest.write_bytes(b"external fixture modification")
            with patch.object(peft.os,"link",side_effect=replace_after_link),self.assertRaisesRegex(ValueError,"identity changed"):
                peft.quantized(net,persist=True)
            self.assertEqual(path.read_bytes(),b"external fixture modification")
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.json").exists())
            for persist in (False,True):
                with self.assertRaisesRegex(ValueError,"Incomplete"):peft.quantized(net,persist=persist)
            self.assertEqual(path.read_bytes(),b"external fixture modification")

    def test_exclusive_publication_races_never_overwrite_foreign_files(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed)
        actual=peft.os.link
        for collision in ("pilot20-nf4-g64.pt","pilot20-nf4-g64.json"):
            with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"CANONICAL_NF4_ID",cid),patch.object(peft,"make_cache",return_value=packed):
                foreign=Path(dn)/collision
                def before_link(source,dest):
                    if dest==foreign:dest.write_bytes(b"foreign file must survive")
                    return actual(source,dest)
                with patch.object(peft.os,"link",side_effect=before_link),self.assertRaisesRegex(ValueError,"Exclusive NF4 publication refused"):
                    peft.quantized(net,persist=True)
                self.assertEqual(foreign.read_bytes(),b"foreign file must survive")
                with self.assertRaises((ValueError,json.JSONDecodeError)):peft.quantized(net,persist=False)
                self.assertEqual(foreign.read_bytes(),b"foreign file must survive")

    def test_unsupported_exclusive_publication_never_falls_back_to_replace(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed)
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(peft,"CANONICAL_NF4_ID",cid),patch.object(peft,"make_cache",return_value=packed):
            with patch.object(peft.os,"link",side_effect=OSError("unsupported exclusive filesystem")),self.assertRaisesRegex(ValueError,"Exclusive NF4 publication refused"):
                peft.quantized(net,persist=True)
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.pt").exists())
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.json").exists())
            self.assertFalse(list(Path(dn).glob(".nf4-prepare-*")))

    def test_mid_attachment_poisoned_object_rejected_at_all_entry_points(self):
        net=self.model();packed=peft.make_cache(net);cid=peft.content_id(packed);flag=[False]
        actual=peft.replace
        def replace(*a):
            actual(*a);flag[0]=True
        with patch.object(peft,"replace",side_effect=replace),self.assertRaisesRegex(peft.PreparationCancelled,"PEFT attachment"):
            peft.attach(net,peft.Spec.create("qlora"),packed_state=packed,expected_content_id=cid,stop=lambda:flag[0])
        self.assertTrue(net._nexus_attach_incomplete)
        self.assertIsInstance(net.base.blocks[0].attn.q_proj,peft.LoRALinear)
        self.assertIsInstance(net.base.blocks[0].attn.k_proj,nn.Linear)
        h=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384))
        row=(base.prompt("a","b")+[4,7376,30001],len(base.prompt("a","b")))
        for operation in (lambda:peft.ensure_inference(net),lambda:peft.training(net,False),lambda:peft.metadata(net),
                          lambda:peft.trainable(net),lambda:peft.state_dict(net),lambda:peft.merge_for_inference(net),
                          lambda:base.project(net,torch.randn(1,24)),lambda:base.prepare_projection(net),
                          lambda:engine.optimize_step(net,h,None,[row],"cpu"),
                          lambda:train.apply_checkpoint({},h,base_model=net),
                          lambda:train.save_state(None,h,None,{},1,1,base_model=net)):
            with self.assertRaisesRegex(ValueError,"Incomplete PEFT attachment"):operation()

    def test_portable_member_and_whole_archive_cancel_before_deserialize_or_attach(self):
        state={"tensor":torch.zeros(900000,dtype=torch.float32)}
        out=io.BytesIO();torch.save(state,out);raw=out.getvalue()
        archive=io.BytesIO()
        with zipfile.ZipFile(archive,"w") as z:z.writestr("member.pt",raw)
        archive.seek(0);calls=[]
        def stop():
            calls.append(1)
            return len(calls)>=3
        with zipfile.ZipFile(archive) as z,patch.object(torch,"load",side_effect=AssertionError("not deserialized")),self.assertRaisesRegex(peft.PreparationCancelled,"member spool"):
            portable._load_member(z,"member.pt",hashlib.sha256(raw).hexdigest(),8*1024**2,spool_mib=0,stop=stop)
        with tempfile.TemporaryDirectory() as dn:
            path=Path(dn)/"compact.zip";path.write_bytes(archive.getvalue());calls.clear()
            with (patch.object(portable,"archive_path",return_value=path),patch.object(portable,"ARCHIVE_SIZE",path.stat().st_size),
                  patch.object(portable,"ARCHIVE_SHA",hashlib.sha256(path.read_bytes()).hexdigest()),
                  patch.object(portable,"_load_member",side_effect=AssertionError("not loaded")),self.assertRaisesRegex(peft.PreparationCancelled,"portable archive checksum")):
                portable.load(peft.Spec.create("qlora"),stop=stop)

    def test_actual_prepare_cli_deadline_per_matrix_no_run_or_partial(self):
        net=self.model();flag=[False];calls=[];actual=peft.quantize
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):
                s="2026-12-24T09:14:00+03:00" if flag[0] else "2026-12-24T08:50:00+03:00"
                d=datetime.fromisoformat(s)
                return d.astimezone(tz) if tz else d.replace(tzinfo=None)
        def quant(w):
            calls.append(1);out=actual(w);flag[0]=True;return out
        with tempfile.TemporaryDirectory() as dn,patch.object(peft,"QUANT",Path(dn).resolve()),patch.object(train,"datetime",FixedDate):
            args=["nexus.train","--prepare-qlora","--device","cpu","--deadline","2026-12-24T09:15:00+03:00"]
            with (patch("sys.argv",args),patch.object(portable,"available",return_value=False),
                  patch.object(base,"load",return_value=net),patch.object(peft,"quantize",side_effect=quant),
                  patch.object(train,"directory",side_effect=AssertionError("no run path")),patch("sys.stderr",new_callable=io.StringIO) as err,
                  self.assertRaises(SystemExit) as ex):
                train.main()
            self.assertEqual(ex.exception.code,2);self.assertIn("cold NF4 quantization",err.getvalue())
            self.assertEqual(len(calls),1)
            self.assertFalse((Path(dn)/"pilot20-nf4-g64.pt").exists());self.assertFalse((Path(dn)/"pilot20-nf4-g64.json").exists())


    def test_actual_smoke_deadline_cancels_before_optimizer_no_saved_run(self):
        flag=[False]
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):
                raw="2026-12-24T09:14:00+03:00" if flag[0] else "2026-12-24T08:50:00+03:00"
                time=datetime.fromisoformat(raw)
                return time.astimezone(tz) if tz else time.replace(tzinfo=None)
        original=engine.accumulate_step
        def accumulate(*a,**kw):
            result=original(*a,**kw);flag[0]=True;return result
        def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
        with tempfile.TemporaryDirectory() as dn:
            path=Path(dn)/"forbidden_run"
            args=["nexus.train","--smoke","--device","cpu","--deadline","2026-12-24T09:15:00+03:00"]
            with (patch("sys.argv",args),patch.object(train,"datetime",FixedDate),
                  patch.object(base,"load_for",return_value=self.model()),patch.object(train,"NexusHead",side_effect=fixture_head),
                  patch.object(train,"directory",return_value=path),patch.object(engine,"accumulate_step",side_effect=accumulate),
                  patch.object(torch.optim.AdamW,"step",side_effect=AssertionError("optimizer after stop")),
                  patch.object(train,"save_state",side_effect=AssertionError("smoke save")),
                  patch("sys.stderr",new_callable=io.StringIO) as err,self.assertRaises(SystemExit) as ex):
                train.main()
            self.assertEqual(ex.exception.code,2);self.assertIn("functional smoke",err.getvalue())
            self.assertFalse(path.exists())


if __name__=="__main__":unittest.main()
