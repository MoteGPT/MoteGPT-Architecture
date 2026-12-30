import unittest,json,tempfile,hashlib
from pathlib import Path
from unittest.mock import patch,MagicMock
import score
from score import assess
import local_run
from local_run import endpoint
class Tests(unittest.TestCase):
    def test_strict(self):
        for raw in ('{"answer":true}','{"answer":"1"}','{"answer":1,"answer":1}','{"answer":NaN}'):
            self.assertFalse(assess(raw,1)[0])
        self.assertEqual(assess('{"answer":1}',1),(True,True,True))
        self.assertEqual(assess('Ответ: 1',1),(False,False,True))
    def test_endpoint(self):
        for u in ('https://example.org','http://192.168.0.1:8000','http://127.0.0.1:8000@evil.com','http://localhost:8000'):
            with self.assertRaises(ValueError):endpoint(u)
    def test_numeric_and_nested_types(self):
        self.assertEqual(assess('{"answer":{"a":true}}',{"a":1}),(True,False,False))
        self.assertEqual(assess('{"answer":{"a":[1,2]}}',{"a":[1,2]}),(True,True,True))
        for raw in ('{"answer":1e309}','{"answer":-1e309}'):
            self.assertEqual(assess(raw,1.0),(False,False,False))
        with self.assertRaises(ValueError):score.parse_json('{"x":1e999}')
    def test_endpoint_canonical(self):
        self.assertEqual(endpoint('http://127.0.0.1:8000/v1'),'http://127.0.0.1:8000/v1/chat/completions')
        self.assertEqual(endpoint('http://[::1]:8000/'),'http://[::1]:8000/v1/chat/completions')
        for u in (' http://127.0.0.1:8000','http://127.0.0.1:8000/\t','http://127.0.0.1:8000?x=1'):
            with self.assertRaises(ValueError):endpoint(u)
    def test_suite_and_prediction_validation(self):
        r=dict(id='a',domain='logic',family='f',system='',prompt='q',answer=1,eligible=True,source={})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.json'
            for rows in ([dict(r,eligible=False)],[dict(r,domain='all')],[dict(r,domain=[])],[r,r],{'x':1}):
                p.write_text(json.dumps(rows),encoding='utf8')
                with self.assertRaises(ValueError):score.load_suite(p)
            p.write_text('[{"id":1,"id":2}]',encoding='utf8')
            with self.assertRaises(ValueError):score.load_suite(p)
            p.write_text(json.dumps([r]),encoding='utf8')
            suite=score.load_suite(p);q=Path(d)/'p.jsonl'
            for row in (dict(id='a',content='{"answer":1}',error=False),dict(id='a',content='1',latency_seconds=10**1000),dict(id='a',content='1',model=[])):
                q.write_text(json.dumps(row)+'\n',encoding='utf8')
                with self.assertRaises(ValueError):score.predictions(q,suite)
            original=b'{"id":"a","content":"1"}\r\n';q.write_bytes(original)
            pred,sha=score._predictions_snapshot(q,suite)
            self.assertEqual(sha,hashlib.sha256(original).hexdigest())
            self.assertEqual(pred['a']['content'],'1')
    def test_bounded_row(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data';p.write_bytes(b'x'*100)
            with self.assertRaises(ValueError):list(score._jsonl(p,hashlib.sha256(),cap=200,row_cap=10))
            with self.assertRaises(ValueError):list(score._jsonl(p,hashlib.sha256(),cap=10,row_cap=200))
    def test_local_run_hash_and_strict_response(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);requests=path/'req';out=path/'out'
            original=b'{"id":"1","system":"","prompt":"a"}\r\n{"id":"2","system":"","prompt":"b"}\n'
            requests.write_bytes(original)
            opener=MagicMock()
            def opened(*a,**k):
                # If the server changes the file during the run, the receipt
                # must still attest to exactly the bytes that were parsed.
                requests.write_bytes(b'changed')
                response=MagicMock()
                response.__enter__.return_value.read.return_value=b'{"choices":[{"message":{"content":"yes","content":"no"}}]}'
                return response
            opener.open.side_effect=opened
            with patch.object(local_run.urllib.request,'build_opener',return_value=opener):
                meta=local_run.run('http://127.0.0.1:9','fixture',requests,out,1,16,2)
            self.assertEqual(meta['requests_sha'],hashlib.sha256(original).hexdigest())
            self.assertEqual(opener.open.call_count,1)
            self.assertIn('duplicate key',json.loads(out.read_text(encoding='utf8'))['error'])
            requests.write_bytes(original+b'{"id":"2","system":"","prompt":"duplicate"}\n')
            with self.assertRaises(ValueError):local_run.run('http://127.0.0.1:9','fixture',requests,path/'other',1,16,2)
            self.assertFalse((path/'other').exists())
    def test_comparison_metadata_refuses_bools(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=(Path(d)/x for x in ('a','b'))
            m=dict(requests_sha='a'*64,temperature=0,max_tokens=1,limit=1,timeout=1,system_and_prompt='messages system/user')
            Path(str(a)+'.meta.json').write_text(json.dumps(m),encoding='utf8')
            Path(str(b)+'.meta.json').write_text(json.dumps(dict(m,limit=True)),encoding='utf8')
            with self.assertRaises(ValueError):score.pairing_metadata(a,b)
if __name__=='__main__':unittest.main()
