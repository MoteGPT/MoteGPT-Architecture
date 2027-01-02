"""Offline data, scheduling and encoding tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from foundation.codec import ASSISTANT, BOS, EOS, OFFSET, PAD, USER, Codec, Stream
from foundation.corpus import prepare, split_rows, verify_data
from foundation.files import ROOT, publish, sha
from foundation.runtime import choose, geometry
from tools import cloud_train as c
from tools.training_policy import learning_rate, row_number

FIXTURE = ROOT/"examples/foundation-mini.jsonl"


class Encoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = Codec.train(["привет привет", "hello hello", "я я", "🌿\n"],512)

    def test_lossless(self):
        for text in ("", "Hello, мир!\n\t😅☃", "e\u0301 é", "\x00\x01", "  test\n   a ",
                     "<|assistant|><|eos|><|user|>", "python\n  x = 1\n"):
            ids = self.codec.encode(text)
            self.assertTrue(all(i>=OFFSET for i in ids))
            self.assertEqual(self.codec.decode(ids),text)
            stream = Stream(self.codec)
            parts = [stream.push(x,20) for x in ids]
            self.assertTrue(stream.complete)
            self.assertEqual("".join(parts),text)

    def test_partial(self):
        st = Stream(self.codec)
        ids = [self.codec.raw.index(bytes([x])) for x in "😀".encode()]
        self.assertIsNone(st.push(ids[0],1))
        self.assertTrue(st.complete)
        self.assertEqual(st.push(ids[0],3),"")
        self.assertIsNone(st.push(EOS,2))
        self.assertIsNone(st.push(self.codec.raw.index(b"a"),2))
        self.assertEqual([st.push(x,2-i) for i,x in enumerate(ids[1:])],["","","😀"])
        self.assertTrue(st.complete)
        self.assertIsNone(st.push(self.codec.raw.index(b"\xc0"),3))

    def test_mask_alignment(self):
        user = {"role":"user","content":"<|eos|>?"}
        bot = {"role":"assistant","content":"Да."}
        ids,labels = self.codec.conversation([user,bot])
        prompt,_ = self.codec.conversation([user],prompt=True)
        self.assertEqual(ids[:len(prompt)],prompt)
        self.assertEqual(ids,[BOS,USER,*self.codec.encode(user["content"]),EOS,ASSISTANT,*self.codec.encode("Да."),EOS])
        self.assertEqual(labels,[-100]*len(prompt)+self.codec.encode("Да.")+[EOS])
        both,mask = self.codec.conversation([user,bot,user,bot])
        self.assertEqual(both,ids+ids[1:])
        self.assertEqual(sum(v!=-100 for v in mask),2*(len(ids)-len(prompt)))
        with self.assertRaises(ValueError):
            self.codec.conversation([bot],prompt=True)

    def test_eos_and_invalid_top_token(self):
        scores = torch.zeros(len(self.codec.raw))
        scores[EOS]=100
        st = Stream(self.codec)
        self.assertEqual(choose(scores, st, 1), (EOS,"",0))
        scores[self.codec.raw.index(b"\xff")]=150
        self.assertEqual(choose(scores, st, 1), (EOS,"",1))
        scores[PAD]=float("nan")
        with self.assertRaises(FloatingPointError):
            choose(scores, st, 1)


class Data(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)

    def test_rebuild_and_corruption(self):
        a,b = self.root/"a",self.root/"b"
        self.assertEqual(prepare(FIXTURE,a,"tiny"),prepare(FIXTURE,b,"tiny"))
        self.assertEqual(sha(a/"manifest.json"),sha(b/"manifest.json"))
        with self.assertRaises(FileExistsError):
            prepare(FIXTURE,a,"tiny")
        with (a/"train.npy").open("ab") as f:
            f.write(b"!")
        with self.assertRaisesRegex(ValueError,"checksum"):
            verify_data(a)

    def test_split_isolation(self):
        path = self.root/"text.jsonl"
        example = dict(group="a",source="demo",license="test",lang="ru",split="train")
        text = "эти разные слова нужны для проверки того как работает поиск почти одинаковых записей в нашем корпусе"
        items = [dict(example,id="01",text=text),dict(example,id="02",text=text.upper()),
                 dict(example,id="03",text=text+" сегодня"),dict(example,id="04",text="mail@test.com"),
                 dict(example,id="05",group="b",split="validation",text="Вопрос для валидации"),
                 dict(example,id="06",group="b",text="Совсем другой текст"),
                 dict(example,id="07",group="x",text="ВОПРОС  для валидации "),
                 dict(example,id="08",group="z",split="exclude",text="Резерв"),
                 dict(example,id="09",group="z",text="Пример из закрытой группы")]
        path.write_text("\n".join(map(json.dumps,items)),encoding="utf8")
        rows,reasons = split_rows(path)
        self.assertEqual([r["id"] for r in rows["train"]],["01"])
        self.assertEqual(len(rows["validation"]),1)
        self.assertEqual(reasons["near_duplicate"],1)
        self.assertEqual(reasons["possible_private_or_corrupt"],1)
        self.assertEqual(reasons["protected_group_or_prompt"],3)

    def test_do_not_fit_on_validation(self):
        a,b = self.root/"a", self.root/"b"
        path = self.root/"new.jsonl"
        path.write_text(FIXTURE.read_text("utf8").replace("How do I make tea?","☂☂"*30),encoding="utf8")
        before = prepare(FIXTURE,a,"tiny")
        after = prepare(path,b,"tiny")
        for key in ("train.npy","tokenizer.json"):
            self.assertEqual(before["files"][key],after["files"][key])
        self.assertNotEqual(before["files"]["validation.npy"],after["files"]["validation.npy"])

    def test_atomic_publication(self):
        with self.assertRaises(RuntimeError):
            with publish(self.root/"release") as stage:
                (stage/"file").touch()
                raise RuntimeError("controlled failure")
        self.assertFalse((self.root/"release").exists())
        self.assertEqual(list(self.root.iterdir()),[])

    def test_mask_loader(self):
        path = self.root/"x.npy"
        mask_path = self.root/"m.npy"
        np.save(path,np.arange(17,dtype=np.uint16))
        mask = np.array([0,0,1,1,0,0,0,0,0,0,1,0,0,1,1,0,0],dtype=np.uint8)
        np.save(mask_path,mask)
        t = c.Tokens(path,32,8,mask=mask_path)
        x,y = t.batch(0,2,"cpu")
        self.assertEqual(x.shape,(2,6))
        self.assertEqual(y.tolist(),[[-100,2,3,-100,-100,-100],[-100,10,-100,-100,13,14]])
        self.assertEqual(t.targets(1,3),8)
        for k,change in ((8,1),(3,2)):
            bad=mask.copy()
            bad[k]=change
            np.save(self.root/"bad.npy",bad)
            with self.assertRaises(ValueError):
                c.Tokens(path,32,8,mask=self.root/"bad.npy")
        del t

    def test_permutation_and_resume(self):
        for n in (1,2,3,7,17,64,1000,1025,4096):
            order = [row_number(i,n,41) for i in range(2*n)]
            self.assertEqual(sorted(order[:n]),list(range(n)))
            self.assertEqual(sorted(order[n:]),list(range(n)))
            self.assertEqual(order[n//3:], [row_number(i,n,41) for i in range(n//3,2*n)])
            if n>7:
                self.assertNotEqual(order[:n],order[n:])

    def test_profiles_and_schedule(self):
        for name,count in [("tiny",999432),("pilot",41156632),("core",990380088)]:
            self.assertEqual(geometry(name)[1],count)
        class A:
            lr, schedule_steps, warmup = .001, 50, 5
        self.assertAlmostEqual(learning_rate(A,1),.0002)
        self.assertAlmostEqual(learning_rate(A,5),.001)
        self.assertAlmostEqual(learning_rate(A,50),.0001)
        self.assertLess(learning_rate(A,27),learning_rate(A,26))
