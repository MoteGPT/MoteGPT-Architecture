"""Asset-free CPU regression tests for maintained RC safety and memory."""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import cpu_head_cache as cache_module, rc_eval, reviewed_corpus
from .rc_lifecycle import commit_guard, require_usable, validate_chat_input


def row(token, answer=17):
    return {"ids": [30000, 7375, token, 7376, 7374, answer, 7376, 30001],
            "resp_start": 5}


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name).resolve()/"holdout.jsonl"

    def write(self, records):
        payload=b"".join((json.dumps(x)+"\n").encode() for x in records)
        self.path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def test_exact_overlap_and_all_rows_checked(self):
        a,b,c=row(1),row(256),row(257)
        sha=self.write([b,c])
        hashes={reviewed_corpus.prompt_hash(r["ids"],r["resp_start"]) for r in (b,c)}
        selected,total=rc_eval.holdout(self.path,sha,[a],1,hashes)
        self.assertEqual((selected,total),([(b["ids"][:5],[17])],2))
        with self.assertRaisesRegex(ValueError,"overlap"):
            rc_eval.holdout(self.path,sha,[a,c],1)
        with self.assertRaisesRegex(ValueError,"exclusion index"):
            rc_eval.holdout(self.path,sha,[a],1,set())
        with self.assertRaisesRegex(ValueError,"exclusion index"):
            rc_eval.holdout(self.path,sha,[a],1,list(hashes))
        with self.assertRaises(ValueError):
            rc_eval.holdout(self.path,"0"*64,[a],1)
        sha=self.write([b,row(256,19)])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            rc_eval.holdout(self.path,sha,[a],1)

    def test_compact_keys_reversible_and_smaller(self):
        seq=list(range(2049))
        key=rc_eval._prompt_key(seq,2049)
        self.assertEqual(list(struct.unpack("<2049H",key)), seq)
        self.assertNotEqual(key,rc_eval._prompt_key(seq,2048))
        self.assertLess(sys.getsizeof(key),sys.getsizeof(tuple(seq))/3)


class CacheTests(unittest.TestCase):
    class Exec:
        head_precision="fp32"
        backbone_mode="reference"
        peft_train=False
        microbatch=1
        def geometry(self):
            return {"microbatch":self.microbatch}

    def test_ownership_release_close_and_exception(self):
        # The lifecycle test alone supplies controlled metadata; no production
        # model or source checks are weakened. Its actual tensors are ordinary CPU.
        base=torch.nn.Module()
        base.base=torch.nn.Module()
        base.base.cfg=SimpleNamespace(d_model=3)
        execution=self.Exec()
        sample=(row(42)["ids"],5)
        with patch.object(cache_module,"_runtime",new=lambda:{}),patch.object(
                cache_module,"_source",new=lambda base:((),(),"fixture")):
            cache=cache_module.CPUHeadCache(base,execution,[sample],1024)
            execution.hidden_cache=cache
            with self.assertRaisesRegex(RuntimeError,"abort"):
                with cache.step(base,execution,"cpu"):
                    hidden=torch.ones(len(sample[0])-1,3)
                    cache.put(sample,hidden)
                    cached_ref=weakref.ref(cache._entries[id(sample)])
                    with self.assertRaisesRegex(ValueError,"during"):
                        cache.close()
                    raise RuntimeError("abort")
            self.assertFalse(cache._active)
            self.assertGreater(cache.bytes,0)
            model_ref=weakref.ref(base)
            execution_ref=weakref.ref(execution)
            del base,execution
            self.assertIsNone(model_ref())
            self.assertIsNone(execution_ref())
            cache.close()
            cache.close()
            self.assertIsNone(cached_ref())
            self.assertEqual(cache.stats()["payload_bytes"],0)
            self.assertEqual(cache.stats()["entries"],0)
            self.assertFalse(cache._rows)
            with self.assertRaisesRegex(ValueError,"closed"):
                with cache.step(None,None,"cpu"):pass


class LifecycleTests(unittest.TestCase):
    def test_partial_apply_fails_closed(self):
        objects=[SimpleNamespace() for _ in range(3)]
        with self.assertRaisesRegex(RuntimeError,"partial write"):
            with commit_guard(*objects):
                objects[0].changed=True
                raise RuntimeError("partial write")
        for obj in objects:
            self.assertTrue(obj._nexus_rc_unusable)
            with self.assertRaisesRegex(ValueError,"Discard"):
                require_usable(obj)
        fresh=SimpleNamespace()
        with commit_guard(fresh):
            fresh.changed=True
        require_usable(fresh)
        self.assertFalse(hasattr(fresh,"_nexus_rc_unusable"))

    def test_raw_text_caps_and_history(self):
        validate_chat_input("q"*16000,"c"*24000,[("a","b")]*16)
        for arguments in (("x"*16001,"",()),("q","x"*24001,()),("q","",[(1,"a")]),
                          ("q","",[("a","x"*24001)]),("q","",[("a","b")]*17),
                          ("q","",iter(())),(True,"",())):
            with self.subTest(kind=type(arguments[-1]).__name__),self.assertRaises(ValueError):
                validate_chat_input(*arguments)


if __name__=="__main__":
    unittest.main()
