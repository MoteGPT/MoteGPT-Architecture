import unittest
from score import assess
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
if __name__=='__main__':unittest.main()
