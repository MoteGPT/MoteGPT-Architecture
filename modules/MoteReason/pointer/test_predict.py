import json,tempfile,unittest,hashlib
from pathlib import Path
import torch
from predict import predict,validate_table,load_pinned
ROOT=Path(__file__).parent/"pointer_results"
class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_real_8hop_cycle_permuted_table(self):
        src=[15,1,9,7,5,3,14,2,4,0,6,12,10,8,11,13];dst=[(x+1)%16 for x in src]
        for seed in (841,849):
            d=predict(ROOT/f"query_loop-{seed}",src,dst,13,8)
            self.assertEqual(d["predicted_chain"],[14,15,0,1,2,3,4,5])
            self.assertEqual(d["answer"],5);self.assertEqual(d["actual_body_calls"],8)
    def test_real_8hop_nonbijective(self):
        src=list(range(16));dst=[1,2,3,4,5,6,7,8,8,8,8,8,8,8,8,8]
        for seed in (841,849):
            d=predict(ROOT/f"query_loop-{seed}",src,dst,0,8)
            self.assertEqual(d["predicted_chain"],[1,2,3,4,5,6,7,8]);self.assertEqual(d["answer"],8)
    def test_reject_malformed(self):
        valid=list(range(16));bad=valid.copy();bad[0]=1;bad_dest=valid.copy();bad_dest[0]=16
        for args in ((bad,valid,0,3),(valid,bad_dest,0,3),(valid,valid,True,3),(valid,valid,0,9),(valid,valid,0,1.0),(valid[:15],valid,0,3)):
            with self.assertRaises(ValueError):validate_table(*args)
    def test_pin_mismatch(self):
        path=ROOT/"query_loop-841"
        with self.assertRaises(ValueError):load_pinned(path,"0"*64)
        r=json.loads((path/"RESULT.json").read_text())
        m,digest=load_pinned(path,r["weight_sha"]);self.assertEqual(digest,r["weight_sha"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"RESULT.json").write_bytes((path/"RESULT.json").read_bytes());(p/"weights.npz").write_bytes((path/"weights.npz").read_bytes()+b"x")
            with self.assertRaises(ValueError):load_pinned(p)
if __name__=="__main__":unittest.main()
