"""Entrypoint-level checks with no real assets or GPU."""
import io,json,sys,tempfile,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout,redirect_stderr
import torch
from . import train_rc as rc, checkpoint_rc, fixture,production_assets,rc_chat,rc_eval

class EntryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_denial_before_model_load(self):
        for extra in (["--warm-start","old"],["--retrieval-aux",".1"],["--hidden-cache-mib","16"],["--prepare-qlora"],["--manifest-sha","bad"]):
            args=["train_rc","--run","test","--manifest-sha","0"*64,"--deadline",(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()]+extra
            with self.subTest(extra=extra),patch.object(sys,"argv",args),patch.object(rc.frozen,"load_for") as load, redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as exc:
                rc.main()
            self.assertEqual(exc.exception.code,2);load.assert_not_called()
    def test_stop_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
            stop=production_assets.stop_guard(root,deadline)
            self.assertFalse(stop())
            (root/"RC_ASSET_STOP").touch();self.assertTrue(stop())
            with self.assertRaises(ValueError):production_assets.stop_guard(root,"2020-01-01T00:00:00Z")
    def test_holdout_pin_and_no_overlap(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"holdout.jsonl"
            a={"ids":[30000,7375,1,7376,7374,2,7376,30001],"resp_start":5}
            b={"ids":[30000,7375,3,7376,7374,4,7376,30001],"resp_start":5}
            raw=(json.dumps(b)+"\n").encode();p.write_bytes(raw)
            sha=hashlib.sha256(raw).hexdigest()
            rows,total=rc_eval.holdout(p,sha,[a],1)
            self.assertEqual((rows,total),([(b["ids"][:5],[4])],1))
            with self.assertRaises(ValueError):rc_eval.holdout(p,sha,[b],1)
            with self.assertRaises(ValueError):rc_eval.holdout(p,"0"*64,[a],1)
            p.write_bytes(raw+raw)
            with self.assertRaises(ValueError):rc_eval.holdout(p,hashlib.sha256(raw+raw).hexdigest(),[a],1)

    def test_asset_plan_copy_and_refuse_changed_destination(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d).resolve();original=parent/"original";root=parent/"rc"
            original.mkdir();root.mkdir()
            relative="runs/fixture/one.pt"
            src=original/relative;src.parent.mkdir(parents=True)
            blob=b"test-only harmless bytes, not a model";src.write_bytes(blob)
            spec={"sha256":hashlib.sha256(blob).hexdigest(),"max_bytes":1024,"kind":"weight"}
            deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
            with patch.object(production_assets,"verify_source"),patch.object(production_assets.assets,"verify_tokenizer"),patch.object(production_assets.assets,"specs",return_value={relative:spec}):
                first=production_assets.plan(root,original,"0"*64,deadline)
                self.assertEqual(first["state"],"COPY_PLAN")
                self.assertFalse((root/relative).exists())
                with self.assertRaises(ValueError):production_assets.apply(root,original,"0"*64,deadline,"1"*64)
                self.assertFalse((root/relative).exists())
                done=production_assets.apply(root,original,"0"*64,deadline,first["plan_sha"])
                self.assertEqual(done["state"],"ASSETS_VERIFIED")
                self.assertEqual((root/relative).read_bytes(),blob)
                self.assertNotEqual(src.stat().st_ino,(root/relative).stat().st_ino)
                (root/relative).write_bytes(b"foreign")
                with self.assertRaises(ValueError):production_assets.plan(root,original,"0"*64,deadline)
                self.assertEqual(src.read_bytes(),blob)
                self.assertEqual((root/relative).read_bytes(),b"foreign")

    def test_poison_disallows_save(self):
        net,head,opt,execution,cfg=fixture.create("head","all")
        opt._nexus_rc_unusable=True
        cfg["checkpoint_contract"]=checkpoint_rc.CONTRACT
        with tempfile.TemporaryDirectory() as dest:
            with self.assertRaisesRegex(ValueError,"discard"):
                checkpoint_rc.save_state(Path(dest),head,opt,cfg,1,1,base_model=net)
            self.assertFalse(list(Path(dest).iterdir()))
    def test_rc_driver_real_cpu_mini_lifecycle(self):
        # The test alone introduces isolated generated weights/rows; production
        # entrypoint cannot select fixtures and never exposes this hook.
        for mode in ("head","lora","qlora"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as dest:
                temp=Path(dest).resolve();created=[]
                def load(spec,device,**kwargs):
                    net,head,opt,execution,cfg=fixture.create(spec.mode,"all")
                    created.append(net);return net
                def head_factory(**kwargs):
                    return fixture.NexusHead(fixture.Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kwargs)
                prompt=rc.frozen.prompt("What is the code?")
                good={"ids":prompt+[5,7376,30001],"resp_start":len(prompt)}
                deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
                args=["train_rc","--run","tiny","--manifest-sha","0"*64,"--device","cpu","--threads","1","--context","128",
                    "--batch","1","--microbatch","1","--query-chunk","4","--token-budget","128","--mode",mode,
                    "--lora-rank","4","--lora-alpha","8","--lora-dropout",".1","--backbone-mode","grouped",
                    "--deadline",deadline]
                # Fixture configuration semantically matches real head+adapter;
                # no persisted artifacts outside temp; source/load stub explicit.
                with patch.object(rc,"HOME",temp),patch.object(rc,"verify_source"),patch.object(rc,"prepared",return_value=([good],rc.frozen.TRAIN_SHA)),patch.object(rc.frozen,"load_for",side_effect=load),patch.object(rc,"NexusHead",side_effect=head_factory),redirect_stdout(io.StringIO()):
                    with patch.object(sys,"argv",args+["--max-steps","1"]):rc.main()
                    receipt=temp/"runs"/"tiny"/"latest.json"
                    self.assertEqual(json.loads(receipt.read_text())["step"],1)
                    with patch.object(sys,"argv",args+["--max-steps","2","--resume"]):rc.main()
                    self.assertEqual(json.loads(receipt.read_text())["step"],2)
                    # Load precisely the slot produced by the driver, then actual
                    # native free generation using the same reviewed Tiny geometry.
                    def infer_load(spec,device,**kwargs):
                        net,_,_,_,_=fixture.create(spec.mode,"all")
                        fixture.peft.training(net,False)
                        return net
                    with patch.object(rc_chat,"verify_source"),patch.object(rc_chat.frozen,"load_for",side_effect=infer_load),patch.object(rc_chat,"NexusHead",side_effect=head_factory):
                        net,h,meta=rc_chat.load_model("0"*64,"tiny","cpu",1)
                        self.assertEqual(meta["step"],2)
                        self.assertIsInstance(rc_chat.answer(net,h,"What is the code?","",2),str)
                        self.assertEqual(len(rc_eval.score(net,h,[(prompt,[5])],2)),1)
                self.assertEqual(len(created),2)
if __name__=="__main__":unittest.main()
