"""CPU-only regression tests for the portable native training entry point."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

try:
    from . import cloud_train as c
except ImportError:
    import cloud_train as c


class CloudTrain(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        rng=np.random.default_rng(42)
        self.train=self.root/"train.npy"
        self.val=self.root/"val.npy"
        np.save(self.train,rng.integers(0,32,113,dtype=np.int32))
        np.save(self.val,rng.integers(0,32,57,dtype=np.int32))

    def args(self,name="run",steps=2,extra=()):
        a=c.parser().parse_args(["--train",str(self.train),"--validation",str(self.val),
            "--checkpoint",str(self.root/(name+".pt")),"--device","cpu","--precision","fp32",
            "--steps",str(steps),"--width","16","--layers","1","--heads","2","--kv-heads","1",
            "--ff","32","--vocab","32","--context","8","--micro-batch","2","--accum","2",
            "--save-every","1","--val-batches","2",*extra])
        return a

    def execute(self,a):
        sink=io.StringIO()
        with redirect_stdout(sink):
            c.run(a)
        return [json.loads(x) for x in sink.getvalue().splitlines()]

    def read(self,name):
        return torch.load(self.root/(name+".pt"),weights_only=True,map_location="cpu")

    def test_exact_resume_counts_and_tensors(self):
        full=self.execute(self.args("full",3)); self.execute(self.args("split",1))
        resume=self.execute(self.args("split",3,("--resume",)))
        self.assertEqual(full[-1]["processed_target_tokens"],96)
        self.assertEqual(resume[-1]["validation_target_tokens"],32)
        self.assertEqual(resume[0]["start_step"],1)
        self.assertEqual(resume[-1]["validation_loss"],full[-1]["validation_loss"])
        x,y=self.read("full"),self.read("split")
        self.assertEqual(x["identity"],y["identity"])
        self.assertEqual(x["step"],3)
        for k,t in x["model"].items():
            self.assertTrue(torch.equal(t,y["model"][k]),k)
        for k,row in x["optimizer"]["state"].items():
            for n,t in row.items():
                self.assertTrue(torch.equal(t,y["optimizer"]["state"][k][n]),n)

    def test_refuse_mutation_and_wrong_identity(self):
        self.execute(self.args(steps=1))
        before=(self.root/"run.pt").read_bytes()
        with self.assertRaises(ValueError):
            self.execute(self.args(steps=2,extra=("--resume","--lr","0.01")))
        self.assertEqual(before,(self.root/"run.pt").read_bytes())
        np.save(self.train,np.arange(113,dtype=np.int32)%32)
        with self.assertRaises(ValueError):
            self.execute(self.args(extra=("--resume",)))
        self.assertEqual(before,(self.root/"run.pt").read_bytes())

    def test_dataset_guards(self):
        np.save(self.val,np.load(self.train))
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.execute(self.args())
        np.save(self.val,np.array([0]*20+[32],dtype=np.int16))
        with self.assertRaisesRegex(ValueError,"outside"):
            self.execute(self.args())
        np.save(self.val,np.zeros((10,10),dtype=np.int16))
        with self.assertRaisesRegex(ValueError,"1D"):
            self.execute(self.args())

    def test_stop_and_existing_checkpoint(self):
        self.execute(self.args(steps=1))
        before=(self.root/"run.pt").read_bytes()
        (self.root/"run.pt.STOP").touch()
        result=self.execute(self.args(extra=("--resume",)))
        self.assertEqual(result[-1]["status"],"stopped")
        self.assertEqual(result[-1]["completed_steps"],1)
        self.assertEqual(before,(self.root/"run.pt").read_bytes())
        self.assertFalse((self.root/"run.pt.lock").exists())
        with self.assertRaisesRegex(ValueError,"overwrite"):
            self.execute(self.args())

    def test_refuse_multirank_and_precision(self):
        with patch.dict("os.environ",{"WORLD_SIZE":"2"}):
            with self.assertRaisesRegex(ValueError,"explicit --ddp"):
                self.execute(self.args())
        with self.assertRaisesRegex(ValueError,"FP32"):
            self.execute(self.args(extra=("--precision","bf16")))

    def test_activation_checkpoint_parity(self):
        full=self.execute(self.args("plain",2))
        recompute=self.execute(self.args("recompute",2,("--activation-checkpoint",)))
        self.assertEqual(full[-1]["validation_loss"],recompute[-1]["validation_loss"])
        x,y=self.read("plain"),self.read("recompute")
        for k,t in x["model"].items():
            self.assertTrue(torch.equal(t,y["model"][k]),k)
        for k,row in x["optimizer"]["state"].items():
            for n,t in row.items():
                self.assertTrue(torch.equal(t,y["optimizer"]["state"][k][n]),n)

    def test_ddp_topology_refusal(self):
        a=self.args(extra=("--ddp",))
        with patch.dict("os.environ",{"WORLD_SIZE":"4","LOCAL_WORLD_SIZE":"2","RANK":"0","LOCAL_RANK":"0"}):
            with self.assertRaisesRegex(ValueError,"single-node"):
                c.topology(a)

    def test_activation_wrapper_has_no_cycle(self):
        import gc,weakref
        m=c.Nano1M(c.geometry(self.args())[0])
        refs=[weakref.ref(b) for b in m.blocks]
        c.enable_activation_checkpoint(m)
        with self.assertRaisesRegex(ValueError,"already overridden"):
            c.enable_activation_checkpoint(m)
        was=gc.isenabled()
        gc.disable()
        try:
            del m
            self.assertTrue(all(r() is None for r in refs))
        finally:
            if was:gc.enable()

    def test_duplicate_tokens_across_integer_encodings(self):
        np.save(self.val,np.load(self.train).astype(np.int64))
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.execute(self.args())

    def test_atomic_save_failure_preserves(self):
        path=self.root/"fixture.pt"
        c.atomic_save(path,{"hello":1})
        original=path.read_bytes()
        with patch.object(c.os,"replace",side_effect=OSError("simulated failure")):
            with self.assertRaises(OSError):
                c.atomic_save(path,{"hello":2})
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(list(self.root.glob("*.tmp")),[])

if __name__=="__main__":
    unittest.main()
