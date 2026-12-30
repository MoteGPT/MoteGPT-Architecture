"""N30 release acceptance, CPU Tiny only. Run from project root:
python -B -m nexus.test_replay30. Never creates production checkpoints.
"""
import io,json,subprocess,sys,tempfile,unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
import torch
from . import (train_n30 as n,train as n28,engine,fixture,peft,
    replay30_engine as opt,replay30_profile as rp,replay30_encoder as re)
from . import test_banktiles_integration as q
from .test_stripe_integration import assert_same

FLAT=("--replay-profile","flat-groups-v1","--replay-span","4")

def cli(home,run,mode,f=True,steps=1,resume=False,extra=(),**kw):
    with patch.object(q,"train",n if f else n28):
        return q.bank_invoke(home,run,mode=mode,backend=None,sequence=[q.MANY]*max(steps,1),
                steps=steps,resume=resume,extra=((*FLAT,*extra) if f else extra),**kw)

def strip(ck):
    v=dict(ck);v["training"]=dict(v["training"]);v["training"].pop("replay_profile",None)
    return v

class TestN30(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_cli_resume(self):
        for mode in ("head","lora","qlora"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(prefix="DO_NOT_USE_N30") as tmp:
                h=Path(tmp)
                first=cli(h,"split",mode,steps=2)["ck"]
                out=cli(h,"split",mode,steps=4,resume=True)["ck"]
                full=cli(h,"all",mode,steps=4)["ck"]
                old=cli(h,"legacy",mode,f=False,steps=4)["ck"]
                self.assertEqual((first["step"],out["step"]),(2,4))
                assert_same(out,full);assert_same(strip(out),old)
                self.assertEqual(out["training"]["replay_profile"]["effect"],"inert-head" if mode=="head" else "grouped-adapter-replay")
                self.assertTrue((h/"runs"/"split"/"latest.json").is_file())
    def test_stop_preserves_cli_slot(self):
        # Real STOP file after gradients exist at second optimizer step. The
        # CPU reference path checks STOP between queries; flat paths also poll
        # inside checkpoint replay. The retry resumes only the committed slot.
        for mode in ("head","lora","qlora"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(prefix="DO_NOT_USE_N30") as tmp:
                h=Path(tmp);stop=h/"runs"/"pending"/"STOP";steps=[0];fired=[False];models=[]
                orig_opt=n.optimize_flat;orig_query=engine.accumulate_row
                def driver(base,head,*args,**kw):
                    steps[0]+=1;models[:]=[head]
                    return orig_opt(base,head,*args,**kw)
                def observe(*a,**kw):
                    result=orig_query(*a,**kw)
                    if steps[0]==2 and not fired[0]:
                        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in models[0].parameters())
                        stop.write_text("test-only stop");fired[0]=True
                    return result
                with patch.object(n,"optimize_flat",driver),patch.object(engine,"accumulate_row",observe),patch.object(opt,"accumulate_row",observe):
                    interrupted=cli(h,"pending",mode,steps=3)
                self.assertTrue(fired[0]);self.assertEqual(interrupted["ck"]["step"],1)
                self.assertIn("no partial update saved",interrupted["out"])
                stop.unlink()
                resumed=cli(h,"pending",mode,steps=3,resume=True)["ck"]
                assert_same(resumed,cli(h,"full",mode,steps=3)["ck"])
    def test_same_process_replay_interruption(self):
        # No fixture reset_rng/zero_grad between attempted and retried step.
        for mode in ("lora","qlora"):
            with self.subTest(mode=mode):
                a=fixture.create(mode,"source");b=fixture.create(mode,"source")
                for st in (a,b):
                    rng=torch.Generator().manual_seed(832)
                    with torch.no_grad():
                        for leaf in st[0].modules():
                            if isinstance(leaf,peft.LoRALinear):leaf.B.normal_(0,.013,generator=rng)
                g=a[3].geometry();profile=rp.make(4,mode,g,2,256)
                args=lambda st:(st[0],st[1],st[2],[q.MANY,q.MANY],"cpu",st[3])
                torch.manual_seed(733);start=torch.get_rng_state().clone()
                expected=opt.optimize_flat(*args(b),profile=profile);clean_rng=torch.get_rng_state().clone()
                torch.set_rng_state(start) # establish independent trial, *before* failed attempt
                seen=[];fire=[False];old=re.ReplayStats.layer
                def layer(stats,i):
                    old(stats,i)
                    if i==0 and not stats.in_replay:seen.append(stats)
                    if len(seen)>=2 and stats.in_replay and not fire[0]:
                        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in peft.trainable(a[0]))
                        fire[0]=True
                with patch.object(re.ReplayStats,"layer",layer):
                    with self.assertRaises(engine.StepCancelled):
                        opt.optimize_flat(*args(a),profile=profile,stop=lambda:fire[0])
                self.assertTrue(fire[0]);self.assertTrue(torch.equal(torch.get_rng_state(),start))
                self.assertTrue(all(p.grad is None for p in (*a[0].parameters(),*a[1].parameters())))
                self.assertFalse(a[2].state)
                got=opt.optimize_flat(*args(a),profile=profile)
                self.assertEqual(got,expected);self.assertTrue(torch.equal(torch.get_rng_state(),clean_rng))
                for ia in (0,1,2):assert_same(a[ia].state_dict(),b[ia].state_dict())
    def test_cross_resume_and_strict_json(self):
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_N30") as tmp:
            h=Path(tmp);ck=cli(h,"existing","lora")["ck"];dest=h/"runs"/"existing"
            p=ck["training"]["replay_profile"]
            for key,value in (("passes",2.),("span",4.),("threads",True),("mode","foo"),("smoke",0),("context",256.),("batch",True)):
                with self.subTest(key=key),self.assertRaises(ValueError):rp.validate({**p,key:value})
            for key,value in (("query_chunk",8.),("activation_checkpoint",1),("microbatch",True)):
                with self.assertRaises(ValueError):rp.validate({**p,"geometry":{**p["geometry"],key:value}})
            raw=(dest/"latest.json").read_bytes();bad=json.loads(raw);bad["training"]["replay_profile"]["passes"]=2.0
            (dest/"latest.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):n.read_checkpoint(dest,allow_fixture=True)
            (dest/"latest.json").write_bytes(raw)
            with patch.object(q,"train",n):
                q.bank_invoke(h,"existing","lora",backend=None,resume=True,steps=2,
                    extra=("--replay-profile","flat-groups-v1","--replay-span","3"),expect_error="resume profile differs")
    def test_reject_combinations(self):
        self.enterContext(redirect_stderr(io.StringIO()))
        common=["--replay-profile","flat-groups-v1","--backbone-mode","grouped","--run","x"]
        for options in (["--train-backend",q.BANK],["--train-backend",q.p.STRIPE_BACKEND],["--stripe-tile","512"],["--bank-tile","8"],
                ["--bank-ambiguity","reject"],["--warm-start","x"],["--telemetry"],["--prepare-qlora"],
                ["--hidden-cache-mib","1"],["--device","cuda"],["--head-precision","bf16"],
                *(["--"+flag,"0.01"] for flag in ("retrieval-aux","counterfactual-aux","status-aux","depth-kl","teacher-kl"))):
            with self.subTest(options=options),patch.object(n.frozen,"load_for",side_effect=AssertionError("unexpected assets")),self.assertRaises(SystemExit):
                n.main(common+options)
        for span in (1,12):
            with self.assertRaises(SystemExit):n.main(common+["--replay-span",str(span)])
        with self.assertRaises(SystemExit):n.main(["--replay-profile","layer-reference","--replay-span","4"])
    def test_flat_smoke(self):
        for mode in ("head","lora","qlora"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(prefix="DO_NOT_USE_N30") as tmp:
                h=Path(tmp)
                def source(spec,device,**kw):
                    self.assertFalse(kw["persist_quant"]);self.assertEqual(device,"cpu")
                    net=fixture.Tiny().requires_grad_(False)
                    if mode=="qlora":
                        packed=peft.make_cache(net)
                        peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
                    else:peft.attach(net,spec)
                    peft.training(net,True);return net
                from .head import Config,NexusHead
                from contextlib import redirect_stdout
                def hmake(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8),**kw)
                with patch.object(n,"HOME",h),patch.object(n.frozen,"load_for",source),patch.object(n,"NexusHead",hmake),redirect_stdout(io.StringIO()) as stdout:
                    n.main([*FLAT,"--run","smoke","--mode",mode,"--threads","1","--backbone-mode","grouped","--context","256","--smoke"])
                self.assertIn("PASS: Pilot20 source weights frozen",stdout.getvalue());self.assertFalse((h/"runs").exists())
    def test_legacy_and_plan(self):
        # Exercise the real Python module entry and legacy delegate using help
        # (reference bytes and actual optimizer parity checked separately).
        cmd=[sys.executable,"-B","-m"]
        out=subprocess.check_output(cmd+["nexus.train","--help"],text=True)
        for opts in ([],["--replay-profile","layer-reference"]):
            self.assertTrue(subprocess.check_output(cmd+["nexus.train_n30",*opts,"--help"],text=True).endswith(out))
        for name,span,nb in (("layer-reference",1,22),("flat-groups-v1",4,6)):
            x=re.boundary_plan(2,name,span,1,2048,768,4)
            self.assertEqual(x["top_level_checkpoints"],nb);self.assertEqual(x["boundary_storage_bytes_assuming_distinct_outputs"],nb*6*1024**2)
if __name__=="__main__":unittest.main()
