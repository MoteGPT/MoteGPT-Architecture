"""Integration checks from the train/validation split to the local HTTP endpoint."""
import copy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
import shutil

import torch

from foundation.codec import BOS, Codec
from foundation.corpus import prepare
from foundation.demo import _equal
from foundation.files import ROOT, read, sha, write
from foundation.runtime import Engine, export, validate_bundle, verify_export
from foundation.server import LocalServer, messages_for_chat
from foundation.training import recover, resume_run, train
from tools import cloud_train as c

FIXTURE = ROOT/"examples/foundation-mini.jsonl"


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        cls.data,cls.sft = cls.root/"data",cls.root/"sft"
        cls.bundle = cls.root/"base"
        prepare(FIXTURE,cls.data,"tiny")
        prepare(FIXTURE,cls.sft,"tiny",sft_from=cls.data)
        train(cls.data,cls.root/"pre",2,batch=2,every=1,verbose=False)
        export(cls.root/"pre/latest.pt",cls.data,cls.bundle)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_exact_masked_resume_and_previous(self):
        full,split = self.root/"full",self.root/"split"
        args = dict(batch=2,accum=2,every=1,horizon=4,warmup=2,init=self.bundle,verbose=False)
        a = train(self.sft,full,4,**args)
        train(self.sft,split,2,**args)
        b = resume_run(self.sft,split,4,init=self.bundle,verbose=False)
        self.assertEqual(a["validation_loss"],b["validation_loss"])
        self.assertLess(a["processed_target_tokens"],a["processed_positions"])
        self.assertTrue(_equal(*[torch.load(p/"latest.pt",weights_only=True) for p in (full,split)]))
        self.assertEqual(torch.load(split/"latest.previous.pt",weights_only=True)["step"],3)
        self.assertEqual(torch.load(split/"latest.best.pt",weights_only=True)["step"],b["best"][0])
        with self.assertRaises(ValueError):
            resume_run(self.sft,split,5,init=self.bundle,verbose=False)

    def test_lock(self):
        location=self.root/"locktest.pt"
        with c.locked_checkpoint(location):
            with self.assertRaises(OSError), c.locked_checkpoint(location):
                self.fail("double owner")
        with c.locked_checkpoint(location):
            pass

    def test_recover_preserves_failed_run(self):
        broken, fork = self.root/"broken", self.root/"fork"
        shutil.copytree(self.root/"pre",broken)
        (broken/"latest.pt").write_bytes(b"power failure")
        result = recover(self.data,broken,fork)
        self.assertEqual(result["step"],1)
        resume_run(self.data,fork,2,verbose=False)
        self.assertEqual((broken/"latest.pt").read_bytes(),b"power failure")
        states = [torch.load(p/"latest.pt",weights_only=True) for p in (self.root/"pre",fork)]
        self.assertTrue(_equal(*states))

    def test_export_and_cache(self):
        report = verify_export(self.bundle,self.root/"pre/latest.pt",self.data)
        self.assertTrue(report["weights_equal"])
        engine = Engine(self.bundle)
        q = [{"role":"user","content":"Имя?"}]
        out = []
        first = engine.generate(q,limit=12,emit=out.append)
        second = engine.generate(q,limit=12,cache=False)
        self.assertEqual(first.content,second.content)
        self.assertEqual("".join(out),first.content)
        self.assertEqual(engine.generate(q,limit=12,cancelled=lambda:True).finish,"cancelled")
        engine.generate_ids([BOS]*127,1)
        for n in (0,128,129):
            with self.assertRaises(ValueError):
                engine.generate_ids([BOS]*n,1)
        with self.assertRaises(ValueError):
            engine.generate(q,limit=127)

    def test_tokenizer_transplant(self):
        altered = self.root/"transplant"
        shutil.copytree(self.bundle,altered)
        Codec.train(["different text"]*30,4096).save(altered/"tokenizer.json")
        m=read(altered/"manifest.json")
        m["files"]["tokenizer.json"]=sha(altered/"tokenizer.json")
        write(altered/"manifest.json",m)
        with self.assertRaisesRegex(ValueError,"same package"):
            validate_bundle(altered)

    def test_api_stream_and_host(self):
        with LocalServer(self.bundle,"cpu") as server:
            th = threading.Thread(target=server.serve_forever,daemon=True)
            th.start()
            def post(msg, **headers):
                conn=http.client.HTTPConnection(*server.server_address,timeout=10)
                try:
                    conn.request("POST","/v1/chat/completions",json.dumps(msg).encode(),
                                 {"Content-Type":"application/json",**headers})
                    res=conn.getresponse()
                    return res.status,res.read().decode()
                finally:
                    conn.close()
            try:
                payload=dict(model=server.model_id, messages=[dict(role="user",content="Привет!")],
                             temperature=0,max_tokens=5)
                status,body=post(payload)
                self.assertEqual(status,200)
                content=json.loads(body)["choices"][0]["message"]["content"]
                status,body=post(dict(payload,stream=True))
                self.assertEqual(status,200)
                self.assertTrue(body.endswith("data: [DONE]\n\n"))
                chunks=[json.loads(line[6:])["choices"][0]["delta"].get("content","")
                        for line in body.split("\n") if line.startswith("data: {")]
                self.assertEqual("".join(chunks),content)
                self.assertEqual(post(payload,Origin="https://invalid.example")[0],403)
                self.assertEqual(post(payload,Host="invalid.example")[0],403)
                for bad in (dict(model="other"),dict(max_tokens=0),dict(temperature=.8),
                            dict(messages=[]),dict(stream=1)):
                    self.assertEqual(post({**payload,**bad})[0],400)
            finally:
                server.shutdown()
                th.join()
        history = [dict(role="system",content="system"),dict(role="user",content="question")]
        original=copy.deepcopy(history)
        self.assertEqual(messages_for_chat(history),[dict(role="user",content="system\n\nquestion")])
        self.assertEqual(original,history)
