"""N26 integration QA: actual N25 fixture receipts + optional Tempo seam."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json,sys,subprocess,tempfile,unittest
import torch
from nexus import train,fixture,peft,chat,base,stripe_ce
from nexus.head import Config,NexusHead
from nexus.tempo_train import HOME,ROOT,RUN_HOME,anchor_backend,verify_source,_load_anchor
from nexus.tempo_trace import TempoTrace,TempoConfig
from nexus.tempo_side_train import optimize_row
from nexus.tempo_train_state import make_optimizer
from nexus.test_tempo_t2 import snapshot,eq_nested,example
from nexus.test_stripe_integration import invoke

class N26Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_exact_pins_and_joint_backend_refusal(self):
        def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        r=sha(ROOT/"RELEASE_SOURCE_MANIFEST.json");p=sha(ROOT/"NEXUS_PATCH_MANIFEST.json")
        revision=json.loads((ROOT/"RELEASE_SOURCE_MANIFEST.json").read_text())["revision"]
        if revision=="N26":self.assertEqual(verify_source(r,p)["revision"],"N26")
        else:
            with self.assertRaisesRegex(ValueError,"separate exact N26-R2"):verify_source(r,p)
            closed=subprocess.run([sys.executable,"-B","-m","nexus.tempo_train","--verify-source","--release-manifest-sha",r,"--patch-manifest-sha",p],
                                  cwd=ROOT,capture_output=True,text=True,timeout=40)
            self.assertNotEqual(closed.returncode,0);self.assertIn("separate exact N26-R2",closed.stderr)
        with self.assertRaises(ValueError):verify_source("1"*64,p)
        with self.assertRaises(ValueError):verify_source(r,"2"*64)
        cmd=[sys.executable,"-B","-m","nexus.tempo_train","--release-manifest-sha",r,"--patch-manifest-sha",p,
             "--train-backend","stripe-target-kl-cpu-v1","--fixture","head","--run","qa_n26_no_combined"]
        result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=40)
        self.assertNotEqual(result.returncode,0)
        self.assertIn("unrecognized arguments",result.stderr)
        self.assertFalse((RUN_HOME/"qa_n26_no_combined").exists())
    def test_actual_dense_and_stripe_qa_anchor_only(self):
        # The production loader refuses QA; intentionally use the inherited
        # fixture reader/apply gate in this separate QA test. No production
        # checkpoint or fake real identity is emitted.
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n26_anchor_") as name:
            home=Path(name).resolve()
            for striped in (False,True):
                ck=invoke(home,"stripe" if striped else "dense",stripe=striped,steps=1,grounded=True)
                profile=ck["training"]
                self.assertTrue(profile["fixture"])
                if striped:
                    with self.assertRaisesRegex(ValueError,"explicit"):anchor_backend(profile)
                    self.assertEqual(anchor_backend(profile,True),profile["training_backend"])
                    bad={**profile,"training_backend":{**profile["training_backend"],"tile":0}}
                    with self.assertRaises(ValueError):anchor_backend(bad,True)
                else:
                    self.assertIsNone(anchor_backend(profile))
                    with self.assertRaises(ValueError):anchor_backend(profile,True)
                torch.manual_seed(614)
                net=fixture.Tiny().requires_grad_(False)
                spec=peft.Spec(**profile.get("peft",{}))
                peft.attach(net,spec);peft.training(net,False)
                head=NexusHead(Config(width=24,heads=2,head_dim=8),copy_policy=profile.get("copy_policy","all"),
                               refine_steps=profile.get("refine_steps",2),reader_policy=train.reader_contract(profile),
                               answerability=bool(profile.get("answerability_supervision")))
                train.apply_checkpoint(ck,head,base_model=net,allow_fixture=True)
                net.eval().requires_grad_(False);head.eval().requires_grad_(False)
                first=snapshot(net,head)
                side=TempoTrace(TempoConfig(24,7,(1,4,19,256),8))
                opt=make_optimizer(side,.001)
                ids=base.prompt("Which color?","The mug is amber.")
                # Explicit zero output does not change ordinary N25 inference.
                no=list(chat.generate(net,head,ids,3,force_chunked=True,window=8,overlap=2))
                zero=list(chat.generate(net,head,ids,3,force_chunked=True,window=8,overlap=2,tempo_side=side.eval()))
                self.assertEqual(no,zero)
                side.train()
                # This path must never invoke Stripe driver or a Stripe kernel.
                with patch.object(stripe_ce,"optimize_step_stripe",side_effect=AssertionError("joint backend invocation")),\
                     patch.object(stripe_ce._Stripe,"_vjp",side_effect=AssertionError("joint Stripe VJP")):
                    for _ in range(2):optimize_row(net,head,side,opt,example(),2)
                self.assertTrue(eq_nested(first,snapshot(net,head)))
                self.assertGreater(float(side.output.weight.detach().abs().sum()),0)
                list(chat.generate(net,head,ids,3,force_chunked=True,window=8,overlap=2,tempo_side=side.eval()))
                # N25 lower-level apply_checkpoint is for already verified
                # payloads; its production QA gate lives in read_checkpoint.
                # N26's own loader independently rejects the QA receipt before
                # any checkpoint tensor/real source loading.
                qa_path=home/"runs"/("stripe" if striped else "dense")
                info,_=train.read_checkpoint(qa_path,allow_fixture=True)
                with self.assertRaisesRegex(ValueError,"QA fixture"):
                    train.read_checkpoint(qa_path)
                with patch.object(train,"directory",return_value=qa_path),                     patch("checkpoint_contract.checked_load",side_effect=AssertionError("QA crossed receipt gate")):
                    with self.assertRaises(ValueError):
                        _load_anchor("verified_test_anchor",info["sha256"],torch.device("cpu"),lambda:False,
                                     allow_stripe=striped)
if __name__=="__main__":unittest.main()
