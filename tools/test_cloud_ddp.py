"""Opt-in real two-rank CPU/Gloo CLI regression; no GPU or external service.

Run: python -B tools/test_cloud_ddp.py
Direct torchrun-equivalent rank environment avoids Windows' torchrun agent
libuv dependency. This tests Gloo/CPU, not Linux NCCL or CUDA/ROCm.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/"tools"/"cloud_train.py"


class DistributedCPU(unittest.TestCase):
    def launch(self,args,world=2):
        env=dict(os.environ,USE_LIBUV="0",CUDA_VISIBLE_DEVICES="-1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",MKL_CBWR="COMPATIBLE",
                 PYTHONDONTWRITEBYTECODE="1")
        for key in ("WORLD_SIZE","RANK","LOCAL_WORLD_SIZE","LOCAL_RANK","MASTER_ADDR","MASTER_PORT"):
            env.pop(key,None)
        if world==2:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0))
                port=str(sock.getsockname()[1])
            env.update(WORLD_SIZE="2",LOCAL_WORLD_SIZE="2",MASTER_ADDR="127.0.0.1",MASTER_PORT=port)
        procs=[]
        results=[]
        try:
            for rank in range(world):
                rank_env=dict(env,RANK=str(rank),LOCAL_RANK=str(rank)) if world==2 else env
                procs.append(subprocess.Popen([sys.executable,"-B",str(RUNNER),*args],
                    env=rank_env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors="replace",
                    cwd=ROOT))
            for proc in procs:
                out,err=proc.communicate(timeout=80)
                self.assertEqual(proc.returncode,0,err[-6000:])
                results.append(out)
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if world==2:self.assertEqual(results[1].strip(),"")
        return [json.loads(line) for line in results[0].splitlines() if line.startswith("{")]

    def test_ddp_exact_resume_and_single_rank_comparison(self):
        self.compare_resume(1)

    def test_repeated_stack_ddp_resume(self):
        self.compare_resume(2)

    def compare_resume(self, passes):
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            self.skipTest("PyTorch Gloo unavailable")
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            rng=np.random.default_rng(42)
            for name,n in (("train",113),("val",57)):
                np.save(p/(name+".npy"),rng.integers(0,32,n,dtype=np.int32))
            base=["--train",str(p/"train.npy"),"--validation",str(p/"val.npy"),
                "--device","cpu","--precision","fp32","--width","16","--layers","1","--passes",str(passes),
                "--heads","2","--kv-heads","1","--ff","32","--vocab","32","--context","8",
                "--accum","2","--save-every","1","--val-batches","2","--activation-checkpoint"]
            def args(name,steps,batch=1,distributed=True):
                return [*base,"--checkpoint",str(p/(name+".pt")),"--steps",str(steps),
                    "--micro-batch",str(batch),*(["--ddp"] if distributed else [])]
            full=self.launch(args("full",3))
            self.launch(args("split",1))
            resumed=self.launch([*args("split",3),"--resume"])
            single=self.launch(args("single",3,batch=2,distributed=False),world=1)
            for out in (full,resumed,single):
                self.assertEqual(out[-1]["processed_target_tokens"],96)
            self.assertEqual(resumed[0]["start_step"],1)
            self.assertEqual(full[-1]["validation_loss"],resumed[-1]["validation_loss"])
            s=[torch.load(p/(n+".pt"),weights_only=True,map_location="cpu") for n in ("full","split","single")]
            self.assertEqual(s[0]["identity"],s[1]["identity"])
            for k,t in s[0]["model"].items():
                self.assertTrue(torch.equal(t,s[1]["model"][k]),k)
                torch.testing.assert_close(t,s[2]["model"][k],rtol=2e-5,atol=2e-6)
            for k,row in s[0]["optimizer"]["state"].items():
                for n,t in row.items():
                    self.assertTrue(torch.equal(t,s[1]["optimizer"]["state"][k][n]),n)
                    torch.testing.assert_close(t,s[2]["optimizer"]["state"][k][n],rtol=2e-5,atol=2e-6)
            self.assertFalse(any(p.glob("*.lock")))

    def test_ddp_unequal_assistant_targets_match_single_global_batch(self):
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            self.skipTest("PyTorch Gloo unavailable")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            rng = np.random.default_rng(77)
            for name in ("train", "val"):
                np.save(p/(name+".npy"), rng.integers(0, 32, 33, dtype=np.int32))
            mask = np.zeros(33, dtype=np.uint8)
            for i, size in enumerate([1, 4, 2, 6]):
                mask[8*i+2:8*i+2+size] = 1
            np.save(p/"mask.npy", mask)
            common = ["--train",str(p/"train.npy"),"--validation",str(p/"val.npy"),
                      "--train-mask",str(p/"mask.npy"),"--validation-mask",str(p/"mask.npy"),
                      "--device","cpu","--precision","fp32","--width","16","--layers","1",
                      "--heads","2","--kv-heads","1","--ff","32","--vocab","32","--context","8",
                      "--steps","1","--shuffle","--eval-every","1","--val-batches","4"]
            ddp = self.launch([*common,"--ddp","--checkpoint",str(p/"two.pt"),"--accum","2"])
            one = self.launch([*common,"--checkpoint",str(p/"one.pt"),"--micro-batch","4"],world=1)
            for out in (ddp, one):
                self.assertEqual(out[-1]["processed_target_tokens"], 13)
                self.assertEqual(out[-1]["validation_target_tokens"], 13)
            self.assertAlmostEqual(ddp[1]["loss"], one[1]["loss"], places=5)
            a, b = [torch.load(p/name, weights_only=True, map_location="cpu") for name in ("two.pt","one.pt")]
            for k, row in a["optimizer"]["state"].items():
                torch.testing.assert_close(row["exp_avg"], b["optimizer"]["state"][k]["exp_avg"],
                                           rtol=2e-5, atol=2e-6)


if __name__=="__main__":
    unittest.main()
