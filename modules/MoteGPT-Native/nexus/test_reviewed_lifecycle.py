"""Public driver reviewed-corpus integration with generated Tiny asset seams only."""
import io,json,sys,tempfile,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout,redirect_stderr
import torch
from . import reviewed_corpus as c, train_rc as rc, fixture, rc_eval, rc_chat, checkpoint_rc as cp

class ReviewedLifecycle(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.corpus=self.root/"corpus";self.corpus.mkdir()
        def row(q,a):
            prefix=rc.frozen.prompt(q)
            return {"ids":prefix+rc.frozen.TOKEN.encode(a).ids+[7376,30001],"resp_start":len(prefix)}
        def lines(rows):return b"".join(c.canonical(r)+b"\n" for r in rows)
        (self.corpus/"target.jsonl").write_bytes(lines([row("Name red fruit.","Apple."),row("Name a river.","Nile.")]))
        (self.corpus/"retain.jsonl").write_bytes(lines([row("Name an animal.","Cat.")]))
        self.holdout=self.root/"holdout.jsonl";raw=lines([row("Name green fruit.","Pear."),row("Name a mountain.","Everest.")])
        self.holdout.write_bytes(raw);self.hsha=c.digest(raw)
        (self.corpus/"excluded.jsonl").write_text(c.make_index(self.holdout,self.hsha),encoding="ascii")
        manifest=c.canonical(c.propose(self.corpus,"toy target","toy retain","toy holdout"))
        (self.corpus/"manifest.json").write_bytes(manifest);self.sha=c.digest(manifest)
        rows,self.receipt=c.admit(self.corpus,self.sha)
        self.expected_targets=sum(len(r["ids"])-r["resp_start"] for r in rows)
        self.deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()

    def exercise(self,mode):
        created=[]
        def infer_load(spec,device,**kwargs):
            net=fixture.create(spec.mode,"all")[0]
            fixture.peft.training(net,False)
            return net
        def train_load(spec,device,**kwargs):
            net=fixture.create(spec.mode,"all")[0]
            created.append(net);return net
        def head_factory(**kwargs):
            return fixture.NexusHead(fixture.Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kwargs)
        args=["train_rc","--run",mode,"--manifest-sha","0"*64,"--device","cpu","--threads","1","--context","128",
              "--batch","1","--microbatch","1","--query-chunk","4","--token-budget","128","--mode",mode,
              "--lora-rank","4","--lora-alpha","8","--lora-dropout",".1","--backbone-mode","grouped",
              "--deadline",self.deadline,"--reviewed-corpus",str(self.corpus),"--reviewed-sha",self.sha]
        with patch.object(rc,"HOME",self.root/"runsroot"),patch.object(rc,"verify_source"),patch.object(rc,"prepared",side_effect=AssertionError("canonical fallback")),patch.object(rc,"batch_rows",side_effect=AssertionError("procedural rows")),patch.object(rc.frozen,"load_for",side_effect=train_load),patch.object(rc,"NexusHead",side_effect=head_factory),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            with patch.object(sys,"argv",args+["--max-steps","1"]):rc.main()
            path=rc.directory(mode);old=cp.adapter_info(path)
            self.assertEqual(old["step"],1)
            with patch.object(sys,"argv",args+["--resume","--max-steps","3"]):rc.main()
            info=cp.adapter_info(path)
            self.assertEqual(info["step"],3)
            self.assertEqual(info["training"]["reviewed_corpus"],self.receipt)
            self.assertGreater(info["targets"],old["targets"])
            self.assertEqual(info["targets"],self.expected_targets)
            self.assertNotEqual(info["sha256"],old["sha256"])
            self.assertEqual(len(created),2)
            with patch.object(rc_chat,"verify_source"),patch.object(rc_chat.frozen,"load_for",side_effect=infer_load),patch.object(rc_chat.frozen,"load",side_effect=lambda device:infer_load(fixture.peft.Spec.create("head",4,8.,.1,"all",14),device)),patch.object(rc_chat,"NexusHead",side_effect=head_factory),patch.object(rc_eval.data,"prepared",side_effect=AssertionError("canonical eval fallback")):
                # The actual selected native checkpoint and actual autoregressive generation.
                with redirect_stdout(io.StringIO()) as chat_out,redirect_stderr(io.StringIO()) as chat_err,patch.object(sys,"argv",["chat","--manifest-sha","0"*64,"--adapter",mode,"--threads","1","--prompt","Name a city.","--limit","2"]):
                    rc_chat.main()
                self.assertIn("step 3",chat_err.getvalue())
                self.assertIsInstance(chat_out.getvalue(),str)
                evargs=["eval","--manifest-sha","0"*64,"--adapter",mode,"--holdout",str(self.holdout),"--holdout-sha",self.hsha,"--threads","1","--limit","2","--max-items","1","--reviewed-corpus",str(self.corpus),"--reviewed-sha",self.sha]
                with redirect_stdout(io.StringIO()) as evalout,patch.object(sys,"argv",evargs):rc_eval.main()
                ev=json.loads(evalout.getvalue())
                self.assertEqual((ev["state"],ev["holdout_rows"],ev["selected_rows"]),("EVALUATED",2,1))
                self.assertEqual(ev["adapter"]["checkpoint_sha"],info["sha256"])
                self.assertEqual(ev["adapter"]["step"],3)
                for key in ("base_correct","candidate_correct","gained","lost"):self.assertIn(ev[key],(0,1))
                # Simulate the concurrent trainer advancing between metadata
                # selection and payload load: return the genuine step1 receipt
                # while the actual disk already contains the genuine step3.
                with patch.object(rc_chat,"adapter_info",return_value=old),patch.object(cp.native,"apply_checkpoint",wraps=cp.native.apply_checkpoint) as apply:
                    with self.assertRaisesRegex(ValueError,"selected receipt changed"):rc_chat.load_model("0"*64,mode,"cpu",1)
                    apply.assert_not_called()
                with patch.object(sys,"argv",evargs[:-2]+["--reviewed-sha","f"*64]),patch.object(rc_chat,"load_model") as load,self.assertRaises(SystemExit):
                    rc_eval.main()
                load.assert_not_called()
        print(f"PASS reviewed Tiny {mode}: 1→3, {info['targets']} targets, actual chat/eval, stale receipt refused before apply",flush=True)

    def test_head(self):self.exercise("head")
    def test_lora(self):self.exercise("lora")
    def test_qlora(self):self.exercise("qlora")

if __name__=="__main__":unittest.main()
