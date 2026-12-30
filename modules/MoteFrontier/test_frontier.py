import json,tempfile,threading,unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import frontier as f

def meta(origin="local-model"):
    return {"origin":origin,"model":"fixture","checkpoint_sha":"0"*64 if origin=="local-model" else None,"split":"pool","samples":5,"seed":701,"temperature":0.8,"max_tokens":24}
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=f.dataset()
    def test_splits(self):
        all_rows=sum(self.data.values(),[])
        self.assertEqual(len(all_rows),768)
        self.assertEqual(len({t["id"] for t in all_rows}),768)
        for t in all_rows:
            self.assertEqual(f.task(t["family"],t["args"]),t)
            self.assertNotIn("answer",f.requests([t])[0])
    def test_strict_answer(self):
        for s in ["1.0","+1","01","1 and 2","-0","１","true","1\n2"]:
            self.assertIsNone(f.parse_answer(s))
        self.assertEqual(f.parse_answer(" -11 "),"-11")
    def test_duplicate_json(self):
        with self.assertRaises(ValueError):f.load_line('{"id":"a","id":"b"}')
        with self.assertRaises(ValueError):f.load_line('{"x":NaN}')
    def test_reject_foreign_duplicate_incomplete(self):
        t=self.data["pool"][0]
        good=[dict(id=t["id"],sample=i,origin="local-model",run=meta(),response=t["answer"]) for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            for n,rows in enumerate([good[:-1],good+[good[0]],good+[dict(good[0],id="foreign")], [dict(good[0],sample=True)]+good[1:]]):
                p=Path(d)/str(n);f.write_rows(p,rows)
                with self.assertRaises(ValueError):f.check_rollouts(p,[t],5)
    def test_mock_requires_explicit(self):
        t=self.data["pool"][0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m";f.write_rows(p,[dict(id=t["id"],sample=i,origin="mock",run=meta("mock"),response=t["answer"]) for i in range(5)])
            with self.assertRaises(ValueError):f.check_rollouts(p,[t],5)
            self.assertEqual(f.check_rollouts(p,[t],5,True)["scores"][t["id"]],1)
    def test_mock_selection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f.mock(p/"m","pool",5)
            a=f.select(p/"m",p/"a",5,16,701,"frontier",True);b=f.select(p/"m",p/"b",5,16,701,"stratified",True)
            self.assertEqual(a["selected"],b["selected"]);self.assertLess(a["mean_distance_from_0.2"],b["mean_distance_from_0.2"])
            self.assertFalse((p/"a"/"train.jsonl").exists())
            allowed={t["id"] for t in self.data["pool"]}
            self.assertTrue(set(a["selected_ids"])<=allowed)
    def test_receipt_digest_and_mixed_run(self):
        import hashlib
        t=self.data["pool"][0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r"
            good=[dict(id=t["id"],sample=i,origin="local-model",run=meta(),response=t["answer"]) for i in range(5)]
            f.write_rows(p,good);r=f.check_rollouts(p,[t],5)
            self.assertEqual(r["sha256"],hashlib.sha256(p.read_bytes()).hexdigest())
            good[4]["run"]=dict(meta(),seed=999);q=Path(d)/"mixed";f.write_rows(q,good)
            with self.assertRaises(ValueError):f.check_rollouts(q,[t],5)
    def test_unicode_record(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"u";row={"response":"hello\u2028world\u2029!"};f.write_rows(p,[row])
            self.assertEqual(f.read_snapshot(p)[0],[row])
    def test_compare_equal_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m";f.mock(p,"validation",5)
            a=f.compare(p,p,"validation",5,True)
            self.assertEqual(a["overall"]["tied_tasks"],96)
            self.assertEqual(a["base_rollouts_sha256"],a["candidate_rollouts_sha256"])
    def test_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f.mock(p/"m","pool",5)
            a=f.select(p/"m",p/"a",5,4,701,"frontier",True)
            b=f.select(p/"m",p/"b",5,4,701,"frontier",True,p/"a"/"receipt.json")
            self.assertFalse(set(a["selected_ids"])&set(b["selected_ids"]))
            c=f.select(p/"m",p/"c",5,4,701,"frontier",True,p/"b"/"receipt.json")
            self.assertFalse((set(a["selected_ids"])|set(b["selected_ids"]))&set(c["selected_ids"]))
    def test_no_frontier_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f.write_rows(p/"m",[dict(id=t["id"],sample=i,origin="local-model",run=meta(),response=t["answer"]) for t in self.data["pool"] for i in range(5)])
            with self.assertRaises(ValueError):f.select(p/"m",p/"out",5,4,701,"frontier")
            self.assertFalse((p/"out").exists())
    def test_local_roundtrip(self):
        t=self.data["pool"][0]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path!="/v1/chat/completions" or req["messages"][0]["content"]!=t["question"]:
                    self.send_error(400);return
                z=json.dumps({"choices":[{"message":{"content":t["answer"]}}]}).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(z)));self.end_headers();self.wfile.write(z)
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as d,patch.object(f,"dataset",return_value={"pool":[t]}):
                p=Path(d)/"actual";r=f.rollout(p,"pool",5,server.server_port,"mock-oracle",701,3,10,"0"*64)
                self.assertEqual(r["requests"],5)
                self.assertEqual(f.check_rollouts(p,[t],5)["scores"][t["id"]],1)
                with self.assertRaises(FileExistsError):f.rollout(p,"pool",5,server.server_port,"mock-oracle",701,3,10,"0"*64)
        finally:server.shutdown();server.server_close();thread.join()
    def test_split_identity_preserved(self):
        self.assertEqual(f.digest(self.data),"c4a332d599ef1b1dd5c07f0df9049920909dacaaacf28a29bc0450abaf93d3e5")
    def test_stream_rollout_bound_and_exact_hash(self):
        import hashlib
        t=self.data["pool"][0]
        rows=[dict(id=t["id"],sample=i,origin="local-model",run=meta(),response=t["answer"]) for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r"
            raw=("\r\n".join(f.canonical(row) for row in rows)+"\r\n").encode()
            p.write_bytes(raw)
            with patch.object(f,"read_snapshot",side_effect=AssertionError("must stream")):
                self.assertEqual(f.check_rollouts(p,[t],5)["sha256"],hashlib.sha256(raw).hexdigest())
            with patch.object(f,"ROLLOUT_MAX_ROW_BYTES",10):
                with self.assertRaises(ValueError):f.check_rollouts(p,[t],5)
            with patch.object(f,"SNAPSHOT_MAX_BYTES",5):
                with self.assertRaises(ValueError):f.check_rollouts(p,[t],5)
            with self.assertRaises(ValueError):f.check_rollouts(p,[],5)
    def test_finite_number_and_strict_quota(self):
        with self.assertRaises(ValueError):f.load_line('{"x":1e309}')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            f.mock(p/"m","pool",5)
            with self.assertRaises(ValueError):f.select(p/"m",p/"a",5,True,701,"frontier",True)
            with self.assertRaises(ValueError):f.mock(p/"bad","pool",False)
            self.assertFalse((p/"bad").exists())
if __name__=="__main__":unittest.main()
