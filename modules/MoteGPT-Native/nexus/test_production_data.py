"""Regression cases for production corpus admission, no real data touched."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import production_data as d

def row(ids=None,start=5):
    return {"ids":ids or [30000,7375,1,7376,7374,2,7376,30001],"resp_start":start}
def raw(obj):
    return (json.dumps(obj)+"\n").encode()
class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name).resolve()
    def tearDown(self):
        self.temp.cleanup()
    def fixture(self,blob,*,count=1,sha=None):
        self.p=self.base/"train.jsonl"
        self.p.write_bytes(blob)
        sha=sha or hashlib.sha256(blob).hexdigest()
        self.m=self.base/"manifest.json"
        self.m.write_text(json.dumps({"tokenizer":{"sha256":d.TOKENIZER_SHA},
           "outputs":{"train.jsonl":{"examples":count,"sha256":sha}}}))
        return sha
    def test_exact_packed_roles(self):
        query=row();ctx=row([30000,30002,4,7376,7375,1,7376,7374,2,7376,30001],8)
        sha=self.fixture(raw(query)+raw(ctx),count=2)
        self.assertEqual(d._read_pinned(self.base,sha),([query,ctx],sha))
    def test_empty_query_context(self):
        for r in (row([30000,7375,7376,7374,2,7376,30001],4),
                  row([30000,30002,7376,7375,1,7376,7374,2,7376,30001],7),
                  row([30000,30002,4,7376,7375,7376,7374,2,7376,30001],7)):
            with self.subTest(r=r):
                sha=self.fixture(raw(r))
                with self.assertRaises(ValueError):d._read_pinned(self.base,sha)
    def test_duplicate_keys_and_invalid_values(self):
        for blob in (b'{"ids":[30000,7375,1,7376,7374,2,7376,30001],"resp_start":5,"resp_start":5}\n',
                     raw(row(start=True)),raw(row([30000,7375,True,7376,7374,2,7376,30001])),
                     b'{"ids":[30000,7375,1,7376,7374,2,7376,30001],"resp_start":5,"x":NaN}\n'):
            sha=self.fixture(blob)
            with self.assertRaises(ValueError):d._read_pinned(self.base,sha)
    def test_tampered_content_even_valid_syntax(self):
        pin=self.fixture(raw(row()))
        self.p.write_bytes(raw(row([30000,7375,1,7376,7374,3,7376,30001])))
        with self.assertRaises(ValueError):d._read_pinned(self.base,pin)
    def test_alias_count_and_split(self):
        for count in (True,1.0,0):
            sha=self.fixture(raw(row()),count=count)
            with self.assertRaises(ValueError):d._read_pinned(self.base,sha)
        with self.assertRaises(ValueError):d.prepared(self.base,"val")
    def test_symlink_and_hardlink_refused(self):
        pin=self.fixture(raw(row()))
        src=self.base/"other.jsonl";self.p.rename(src);self.p.symlink_to(src)
        with self.assertRaises(ValueError):d._read_pinned(self.base,pin)
        self.p.unlink();self.p.hardlink_to(src)
        with self.assertRaises(ValueError):d._read_pinned(self.base,pin)
    def test_verify_same_bytes_parsed(self):
        # Replace with another valid row after ordinary() validates the path.
        pin=self.fixture(raw(row()))
        old=d.ordinary;calls=0
        def replace(path,*,directory):
            nonlocal calls
            p=old(path,directory=directory)
            if p==self.p:
                calls+=1
                if calls==1:self.p.write_bytes(raw(row([30000,7375,9,7376,7374,2,7376,30001])))
            return p
        with patch.object(d,"ordinary",side_effect=replace):
            with self.assertRaises(ValueError):d._read_pinned(self.base,pin)
if __name__=="__main__":unittest.main()
