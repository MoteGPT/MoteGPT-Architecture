"""CPU-only planner regression tests (no accelerator context is created)."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

try:
    from . import cloud_profiles as cp
except ImportError:
    import cloud_profiles as cp


def model(**updates):
    args = dict(params=100_000_000, layers=8, hidden=512, heads=8,
                context=128, vocab=32000)
    args.update(updates)
    return cp.Model(**args)


def device(name="fixture", total=80*cp.GB, free=None, dtypes=cp.DTYPES,
           backend="cuda", capability="9.0"):
    return cp.Device(name, backend, total, total if free is None else free,
                     dtypes, "synthetic", "not_attested", capability)


class FakeCuda:
    def __init__(self, names, majors, free, dtype=True):
        self.names, self.majors, self.free, self.dtype = names, majors, free, dtype
        self.current = None
    def is_available(self):
        return True
    def device_count(self):
        return len(self.names)
    @contextlib.contextmanager
    def device(self, idx):
        self.current = idx
        try:
            yield
        finally:
            self.current = None
    def get_device_properties(self, idx):
        return types.SimpleNamespace(name=self.names[idx], major=self.majors[idx],
                                     minor=0, total_memory=self.free[idx]*2,
                                     gcnArchName="gfx950")
    def is_bf16_supported(self, including_emulation):
        assert including_emulation is False
        return self.dtype
    def mem_get_info(self, idx):
        assert self.current == idx
        return self.free[idx], self.free[idx]*2


class Tests(unittest.TestCase):
    def test_catalog_all(self):
        for provider, skus in cp.CATALOG.items():
            for sku in skus:
                with self.subTest(provider=provider, sku=sku.name):
                    d, = cp.catalog_devices(provider, sku.name)
                    self.assertEqual(d.total_bytes, sku.memory_gb*cp.GB)
                    self.assertEqual(d.backend, sku.backend)
                    self.assertEqual("bf16" in d.dtypes, sku.native_bf16)
                    self.assertEqual(d.evidence, "catalog")
        self.assertEqual(cp.catalog_devices("cloudrift", "GB200")[0].total_bytes, 186*cp.GB)
        self.assertEqual(cp.catalog_devices("modal", "A100")[0].total_bytes, 40*cp.GB)

    def test_limits(self):
        for provider, sku, count in (("modal", "A10", 5), ("modal", "B300", 9),
                                     ("cloudrift", "MI350X", 9), ("cloudrift", "GB300", 73),
                                     ("local", "RTX5060", 2), ("modal", "L4", 0),
                                     ("modal", "L4", True)):
            with self.subTest(provider=provider, sku=sku, count=count):
                with self.assertRaises(ValueError):
                    cp.catalog_devices(provider, sku, count)

    def test_legacy_and_ampere_dtype(self):
        for provider, sku in (("cloudrift", "V100-16GB"), ("modal", "T4")):
            d = cp.catalog_devices(provider, sku)
            self.assertEqual(cp.plan(d, model(), 4)["precision"], "fp16")
            with self.assertRaisesRegex(ValueError, "no fallback"):
                cp.plan(d, model(), 4, "bf16")
        for provider, sku in (("modal", "H100"), ("cloudrift", "RTX-5090"),
                              ("cloudrift", "MI350X")):
            self.assertEqual(cp.plan(cp.catalog_devices(provider, sku), model(), 4)["precision"], "bf16")

    def test_fixed_batch_exact(self):
        p = cp.plan((device(),)*4, model(), 28, max_micro=6)
        self.assertTrue(p["selected"])
        for c in p["candidates"]:
            self.assertEqual(c["micro_batch"]*c["gradient_accumulation"]*4, 28)
        self.assertEqual(p["selected"]["micro_batch"], 1)
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            cp.plan((device(),)*3, model(), 28)

    def test_no_pooled_vram(self):
        devices = (device(total=8*cp.GB),)*8
        m = model(params=1_000_000_000)
        p = cp.plan(devices, m, 8)
        self.assertIsNone(p["selected"])
        self.assertEqual(p["status"], "NO_ESTIMATED_FIT")
        self.assertEqual(p["budget_per_device_bytes"], 6_400_000_000)
        self.assertEqual(p["candidates"][0]["ddp_bucket_bytes"], 4_000_000_000)

    def test_mixed_devices(self):
        a = device("H100")
        b = device("T4", 16*cp.GB, free=10*cp.GB, dtypes=("fp16", "fp32"))
        with self.assertRaisesRegex(ValueError, "heterogeneous"):
            cp.plan((a,b), model(), 4)
        p = cp.plan((a,b), model(), 4, allow_heterogeneous=True)
        self.assertEqual(p["precision"], "fp16")
        self.assertEqual(p["budget_per_device_bytes"], 8*cp.GB)
        with self.assertRaisesRegex(ValueError, "mixed backends"):
            cp.plan((a, device("AMD", backend="rocm")), model(), 4, allow_heterogeneous=True)

    def test_free_partition_limits(self):
        a = cp.Device("A100 MIG", "cuda", 10*cp.GB, 2*cp.GB, cp.DTYPES,
                      "synthetic", "MIG_reported", "8.0")
        p = cp.plan((a,), model(), 1)
        self.assertEqual(p["budget_per_device_bytes"], 2*cp.GB-cp.GIB)
        self.assertIsNone(p["selected"])
        self.assertIn("MIG", " ".join(p["warnings"]))

    def test_dense_shape_budget(self):
        m = model()
        e = cp.estimate(m, "bf16", 1)
        self.assertEqual(e["persistent_and_optimizer_bytes"], 2_600_000_000)
        self.assertEqual(e["ddp_bucket_bytes"], 0)
        self.assertEqual(e["logits_bytes"], 128*32000*12)
        self.assertEqual(e["activation_bytes"], 128*512*2*24*8+8*128**2*8*8)
        self.assertEqual(e["estimated_peak_bytes"], sum(v for k,v in e.items() if k != "estimated_peak_bytes"))
        self.assertGreater(cp.estimate(m, "bf16", 2)["estimated_peak_bytes"], e["estimated_peak_bytes"])
        self.assertGreater(cp.estimate(model(layers=16), "bf16", 1)["activation_bytes"], e["activation_bytes"])

    def test_checkpoint_and_attention_estimates(self):
        base = cp.estimate(model(), "bf16", 1)["activation_bytes"]
        ckpt = cp.estimate(model(checkpoint=True), "bf16", 1)["activation_bytes"]
        sdpa = cp.estimate(model(checkpoint=True, attention="sdpa"), "bf16", 1)["activation_bytes"]
        self.assertLess(sdpa, ckpt)
        self.assertLess(ckpt, base)
        p = cp.plan((device(),), model(attention="sdpa"), 1)
        self.assertIn("prove fused", " ".join(p["warnings"]))

    def test_adapter_counts(self):
        m = model(mode="lora", trainable=1_000_000)
        self.assertEqual(cp.estimate(m, "bf16", 1)["persistent_and_optimizer_bytes"],
                         626_000_000)
        q = model(mode="qlora", trainable=1_000_000, quantized=90_000_000)
        e = cp.estimate(q, "bf16", 1)
        self.assertEqual(e["persistent_and_optimizer_bytes"], 153_500_000)
        self.assertEqual(e["dequant_workspace_bytes"], 360_000_000)
        tiled = model(mode="qlora", trainable=1_000_000, quantized=90_000_000,
                      dequant_workspace=1024)
        self.assertEqual(cp.estimate(tiled, "bf16", 1)["dequant_workspace_bytes"], 4096)
        self.assertIn("explicit assumption", " ".join(cp.plan((device(),), tiled, 1)["warnings"]))

    def test_invalid_args(self):
        for m in (model(params=True), model(heads=3), model(context=0), model(trainable=1),
                  model(mode="lora"), model(mode="qlora", trainable=1),
                  model(mode="qlora", trainable=1, quantized=100_000_001),
                  model(mode="qlora", trainable=1, quantized=10, dequant_workspace=11),
                  model(mode="lora", trainable=1, quantized=1), model(checkpoint="yes")):
            with self.subTest(m=m):
                with self.assertRaises(ValueError):
                    cp.estimate(m, "fp32", 1)
        for kw in (dict(global_batch=0), dict(global_batch=True),
                   dict(global_batch=1, reserve_percent=0),
                   dict(global_batch=1, max_micro=0)):
            with self.assertRaises(ValueError):
                cp.plan((device(),), model(), **kw)

    def test_cpu_probe_uses_no_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            d, = cp.probe()
            self.assertEqual(d.backend, "cpu")
            self.assertEqual(d.dtypes, ("fp32",))
            self.assertGreater(d.total_bytes, 0)
            self.assertLessEqual(d.available_bytes, d.total_bytes)
        with self.assertRaises(ValueError):
            cp.plan((d,), model(), 1, dtype="fp16")

    def test_mock_cuda_probe(self):
        fake = types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.8", hip=None),
              cuda=FakeCuda(["T4", "A100 MIG 1g.10gb"], [7,8], [5*cp.GB,3*cp.GB]))
        with patch.object(cp, "_dtype_smoke", return_value=True) as smoke:
            a,b = cp.probe("cuda", fake)
        self.assertEqual(a.dtypes, ("fp32", "fp16"))
        self.assertEqual(b.dtypes, cp.DTYPES)
        self.assertEqual(b.partition, "MIG_reported")
        self.assertEqual(b.capability, "8.0")
        self.assertEqual(b.available_bytes, 3*cp.GB)
        self.assertEqual(smoke.call_count, 5)

    def test_mock_rocm_probe(self):
        fake = types.SimpleNamespace(version=types.SimpleNamespace(cuda=None, hip="7.0"),
              cuda=FakeCuda(["MI350X"], [9], [100*cp.GB], dtype=False))
        with patch.object(cp, "_dtype_smoke", return_value=True):
            d, = cp.probe("rocm", fake)
        self.assertEqual(d.backend, "rocm")
        self.assertEqual(d.capability, "gfx950")
        self.assertNotIn("bf16", d.dtypes)
        with self.assertRaisesRegex(ValueError, "PyTorch build"):
            cp.probe("cuda", fake)

    def test_mock_unavailable_and_failed_fp32(self):
        fake = types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.8"),
              cuda=FakeCuda(["A100"], [8], [5*cp.GB]))
        with patch.object(fake.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "refusing CPU"):
                cp.probe("cuda", fake)
        with patch.object(cp, "_dtype_smoke", return_value=False):
            with self.assertRaisesRegex(ValueError, "FP32 smoke failed"):
                cp.probe("cuda", fake)

    def test_cli_no_torch_import(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
        script = str(Path(cp.__file__).resolve())
        args = ["plan", "--provider", "modal", "--gpu", "H100",
                "--parameters", "1000000000", "--layers", "24", "--hidden", "1536",
                "--heads", "12", "--vocab", "32000", "--context", "512",
                "--global-batch", "8", "--checkpoint"]
        completed = subprocess.run([sys.executable, "-B", script, *args], env=env,
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr+completed.stdout)
        output = json.loads(completed.stdout)
        self.assertEqual(output["status"], "ESTIMATED_FIT")
        self.assertEqual(output["global_batch"], 8)
        self.assertEqual(output["devices"][0]["evidence"], "catalog")
        # Fresh interpreter containing a deliberate import tripwire.
        code = ("import sys,runpy; sys.modules['torch']=None; "
                "sys.argv=" + repr([script, "catalog", "--provider", "modal"]) + "; "
                "runpy.run_path(" + repr(script) + ",run_name='__main__')")
        completed = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["status"], "CATALOG_ONLY")

    def test_auto_considers_alternate_precision_fit(self):
        ds = cp.catalog_devices("cloudrift", "RTX-5090")
        m = cp.Model(990380088, 28, 2048, 16, 128, 32000, checkpoint=True)
        explicit = cp.plan(ds, m, 32, dtype="bf16")
        self.assertEqual(explicit["precision"], "bf16")
        self.assertIsNone(explicit["selected"])
        fp32 = cp.plan(ds, m, 32, dtype="fp32")
        self.assertEqual(fp32["selected"]["micro_batch"], 16)
        auto = cp.plan(ds, m, 32)
        self.assertEqual(auto["precision"], "fp32")
        self.assertEqual(auto["selected"], fp32["selected"])
        self.assertEqual(auto["requested_precision"], "auto")
        self.assertIn("preferred bf16 had no estimated fit", " ".join(auto["warnings"]))
        self.assertEqual(len(auto["precision_alternatives"]), 3)
        self.assertEqual(len(explicit["precision_alternatives"]), 1)

    def test_native_runner_candidate_bounds(self):
        d = device(total=10**14)
        m = model(context=1024)
        generic = cp.plan((d,), m, 1024)
        self.assertEqual(generic["selected"]["micro_batch"], 1024)
        native = cp.plan((d,), m, 1024, native_runner=True)
        self.assertEqual(native["selected"]["micro_batch"], 256)
        self.assertTrue(native["native_runner_bounds"])
        for c in native["candidates"]:
            self.assertLessEqual(c["micro_batch"]*m.context, 262144)
            self.assertLessEqual(c["gradient_accumulation"], 4096)
            self.assertLessEqual(c["micro_batch"], 1024)
        # 8192 rows with microbatch cap 1 demands too much accumulation.
        refused = cp.plan((d,), m, 8192, max_micro=1, native_runner=True)
        self.assertIsNone(refused["selected"])
        self.assertEqual(refused["candidates"], [])
        self.assertIn("No microbatch/accumulation pair", " ".join(refused["warnings"]))

    def test_native_runner_geometry_guards(self):
        for m in (model(mode="lora", trainable=1), model(params=3_500_000_001),
                  model(hidden=16384), model(hidden=513, heads=3),
                  model(layers=129), model(heads=256), model(vocab=262145),
                  model(context=16385), model(context=1), model(vocab=15)):
            with self.subTest(m=m):
                with self.assertRaises(ValueError):
                    cp.plan((device(),), m, 1, native_runner=True)
        with self.assertRaisesRegex(ValueError, "geometry/rank"):
            cp.plan((device(),)*9, model(), 9, native_runner=True)
        self.assertTrue(cp.plan((device(),)*8, model(), 8, native_runner=True)["selected"])

    def test_native_runner_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cp.cli(["plan", "--provider", "modal", "--gpu", "H100",
                         "--parameters", "100000000", "--layers", "8",
                         "--hidden", "512", "--heads", "8", "--vocab", "32000",
                         "--context", "128", "--global-batch", "8", "--native-runner"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out.getvalue())["native_runner_bounds"])

    def test_cli_refusal(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cp.cli(["plan", "--provider", "modal", "--gpu", "T4", "--dtype", "bf16",
                         "--parameters", "100", "--layers", "1", "--hidden", "8",
                         "--heads", "1", "--vocab", "8", "--context", "8", "--global-batch", "1"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(out.getvalue())["status"], "REFUSED")


if __name__ == "__main__":
    unittest.main()
