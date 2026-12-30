import io,json,sys,tempfile,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout,redirect_stderr
import torch
from . import reviewed_corpus as c, train_rc as rc, fixture, rc_eval

def row(i,j=9):return {"ids":[30000,7375,i,7376,7374,j,7376,30001],"resp_start":5}
def lines(rows):return b"".join(c.canonical(r)+b"\n" for r in rows)

class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.base=self.root/"corpus";self.base.mkdir()
        (self.base/"target.jsonl").write_bytes(lines([row(1),row(2)]))
        (self.base/"retain.jsonl").write_bytes(lines([row(3)]))
        self.held=self.root/"holdout.jsonl";raw=lines([row(4),row(5)])
        self.held.write_bytes(raw);self.held_sha=c.digest(raw)
        (self.base/"excluded.jsonl").write_text(c.make_index(self.held,self.held_sha),encoding="ascii")
        self.sha=self.manifest()
    def manifest(self):
        raw=c.canonical(c.propose(self.base,"toy target","toy retain","toy heldout"))
        (self.base/"manifest.json").write_bytes(raw)
        return c.digest(raw)
    def test_exact_train_exclusion_and_order(self):
        rows,receipt,excl=c.admit(self.base,self.sha,include_exclusions=True)
        self.assertEqual(len(rows),3);self.assertEqual(receipt["train_tokens_with_BOS"],24)
        self.assertEqual(len(excl),2)
        ordered=c.order_rows(rows,3)
        seen=c.batch_rows(ordered,1,2)+c.batch_rows(ordered,2,2)
        self.assertEqual(seen[:3],ordered);self.assertEqual(seen[3],ordered[0])
        held,total=rc_eval.holdout(self.held,self.held_sha,rows,1,excl)
        self.assertEqual((len(held),total),(1,2))
        with self.assertRaisesRegex(ValueError,"exclusion index"):rc_eval.holdout(self.held,self.held_sha,rows,1,set())
    def test_refusals(self):
        for bad in ("", "f"*64):
            with self.assertRaises(ValueError):c.admit(self.base,bad)
        path=self.base/"retain.jsonl"
        path.write_bytes(lines([row(1,11)]))
        with self.assertRaisesRegex(ValueError,"SHA mismatch"):c.admit(self.base,self.sha)
        with self.assertRaisesRegex(ValueError,"overlap"):self.manifest()
        path.write_bytes(lines([row(5,11)]))
        with self.assertRaisesRegex(ValueError,"overlap"):self.manifest()
        path.write_bytes(lines([row(3),row(3,10)]))
        with self.assertRaisesRegex(ValueError,"Duplicate"):self.manifest()
        path.write_bytes(lines([dict(row(3),split="test")]))
        with self.assertRaisesRegex(ValueError,"fields"):self.manifest()
        path.write_bytes(lines([row(7374)]))
        with self.assertRaises(ValueError):self.manifest()
        path.write_bytes(lines([row(3)]));self.sha=self.manifest()
        raw=(self.base/"manifest.json").read_bytes()
        manifest=json.loads(raw);manifest["files"]["retain.jsonl"]["rows"]=True
        mutated=c.canonical(manifest);(self.base/"manifest.json").write_bytes(mutated)
        with self.assertRaisesRegex(ValueError,"metadata"):c.admit(self.base,c.digest(mutated))
    def test_no_replace_output(self):
        target=self.root/"manifest.json"
        c._emit("one\n",target,"manifest.json")
        self.assertEqual(target.read_bytes(),b"one\n")
        with self.assertRaises(FileExistsError):c._emit("two\n",target,"manifest.json")
        self.assertEqual(target.read_bytes(),b"one\n")
        self.assertEqual(target.stat().st_nlink,1)
        self.assertFalse(list(self.root.glob(".mote-reviewed-*")))
    def test_native_tokenizer(self):
        tok=(Path(__file__).resolve().parents[1]/"v2"/"tokenizer.json")
        source=self.root/"source.jsonl"
        example={"user":"Привет!","assistant":"Здравствуйте.","context":"Проверенный контекст"}
        raw=lines([example]);source.write_bytes(raw)
        got=c.tokenize_text(source,c.digest(raw),tok)
        from v2.tokenizer_v2 import load_tokenizer
        t=load_tokenizer()
        ids=[30000,30002]+t.encode(example["context"]).ids+[7376,7375]+t.encode(example["user"]).ids+[7376,7374]
        self.assertEqual(json.loads(got),{"ids":ids+t.encode(example["assistant"]).ids+[7376,30001],"resp_start":len(ids)})
        with self.assertRaises(ValueError):c.tokenize_text(source,"f"*64,tok)
        for examples in ([{"user":"<|bot|>","assistant":"answer"}],[{"user":"a","assistant":"b","split":"test"}],[example,example]):
            raw=lines(examples);source.write_bytes(raw)
            with self.assertRaises(ValueError):c.tokenize_text(source,c.digest(raw),tok)
        out=self.root/"target.jsonl";c._emit(got,out,"target.jsonl")
        with self.assertRaises(FileExistsError):c._emit("another",out,"target.jsonl")
        self.assertEqual(out.read_text(),got)
    def test_links(self):
        path=self.base/"retain.jsonl"
        target=self.root/"other.jsonl";path.rename(target);path.symlink_to(target)
        with self.assertRaises(ValueError):c.admit(self.base,self.sha)
    def test_actual_driver_with_isolated_tiny_weights(self):
        torch.set_num_threads(1)
        deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
        args=["train_rc","--run","toy","--manifest-sha","0"*64,"--deadline",deadline,
              "--threads","1","--context","128","--batch","2","--microbatch","1","--query-chunk","4",
              "--token-budget","128","--reviewed-corpus",str(self.base),"--reviewed-sha",self.sha]
        def load(spec,device,**kwargs):return fixture.create(spec.mode,"all")[0]
        def head_factory(**kwargs):return fixture.NexusHead(fixture.Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kwargs)
        with patch.object(rc,"HOME",self.root/"runsroot"),patch.object(rc,"verify_source"),patch.object(rc,"prepared",side_effect=AssertionError("canonical fallback")),patch.object(rc,"batch_rows",side_effect=AssertionError("procedural rows")),patch.object(rc.frozen,"load_for",side_effect=load) as loaded,patch.object(rc,"NexusHead",side_effect=head_factory),redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            with patch.object(sys,"argv",args+["--max-steps","1"]):rc.main()
            receipt=self.root/"runsroot"/"runs"/"toy"/"latest.json"
            info=json.loads(receipt.read_text())
            self.assertEqual(info["step"],1)
            self.assertEqual(info["training"]["reviewed_corpus"]["manifest_sha256"],self.sha)
            with patch.object(sys,"argv",args+["--max-steps","2","--resume"]):rc.main()
            self.assertEqual(json.loads(receipt.read_text())["step"],2)
            (self.base/"retain.jsonl").write_bytes(lines([row(6)]));new_sha=self.manifest()
            args[-1]=new_sha
            with patch.object(sys,"argv",args+["--max-steps","3","--resume"]),self.assertRaises(SystemExit):rc.main()
            self.assertEqual(loaded.call_count,2)
            self.assertEqual(json.loads(receipt.read_text())["step"],2)
if __name__=="__main__":unittest.main()
