"""Dependency-free tests for the orchestration contract (no downloads/GPU)."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mote_launcher as m

class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.ui = m.Console(True, False, io.StringIO())

    def test_exact_registry(self):
        names = set(json.loads((m.ROOT/"MODULES.json").read_text(encoding="utf-8"))["modules"])
        self.assertEqual(names, set(m.MODULES))
        self.assertEqual(len(names), 8)
        for name, module in m.MODULES.items():
            for check in module.checks:
                wd = m.ROOT/"modules"/name/check.where
                self.assertTrue(wd.is_dir())
                for src,_ in check.builds:
                    self.assertTrue((wd/src).is_file())

    def test_readonly_and_offline(self):
        with patch.object(m,"versions",return_value={}), patch.object(m,"run",side_effect=AssertionError):
            py,_ = m.environment(m.parse(["--use-current"]),self.ui)
            self.assertEqual(py,Path(sys.executable))
        with tempfile.TemporaryDirectory() as td, patch.object(m,"VPY",Path(td)/"absent.exe"), patch.object(m,"run",side_effect=AssertionError):
            for args in (["doctor"], ["setup","--offline"]):
                with self.assertRaises(m.Blocked):
                    m.environment(m.parse(args),self.ui)

    def test_missing_dependency_blocks(self):
        module = m.MODULES["MoteMemory"]
        with patch.object(m,"run",side_effect=AssertionError):
            state,note = m.examine("MoteMemory",module,None,{},None,None,self.ui)
        self.assertEqual((state,note),("BLOCKED","Missing: numpy"))

    def test_no_compiler_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as td, patch.object(m,"run") as call:
            state,note=m.examine("MoteTrain",m.MODULES["MoteTrain"],Path(sys.executable),{"torch":"test"},Path(td),None,self.ui)
        self.assertEqual(state,"PARTIAL")
        self.assertIn("GCC missing",note)
        self.assertEqual(call.call_count,1)  # The portable check still ran.

    def test_module_failure_and_strict_skips_return_nonzero(self):
        common = ["check","--plain","--use-current","--module","MoteTrain"]
        with tempfile.TemporaryDirectory() as td, patch.object(m,"ROOT",Path(td)), patch.object(m,"STATE",Path(td)), patch.object(m,"integrity"), patch.object(m,"environment",return_value=(sys.executable,{})), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(m,"examine",return_value=("PARTIAL","GCC missing")):
                self.assertEqual(m.main(common),0)
                self.assertEqual(m.main(common+["--strict"]),1)
            with patch.object(m,"examine",side_effect=m.Failed("numeric mismatch")):
                self.assertEqual(m.main(common),1)

    def test_real_child_exit_and_timeout(self):
        cmd = [sys.executable, *m.PY, "-c"]
        with self.assertRaisesRegex(m.Failed,"exit 7"):
            m.run(cmd+["print('diagnostic'); raise SystemExit(7)"],self.ui,"fail-check")
        self.assertIn("diagnostic", self.ui.sink.getvalue())
        with self.assertRaisesRegex(m.Failed,"timed out"):
            m.run(cmd+["import time;time.sleep(30)"],self.ui,"timeout-check",timeout=.4)

    def test_managed_venv_bootstrap_stops_before_download(self):
        # Create a real disposable venv. Intercept pip INSTALL only. Nothing leaves the PC.
        with tempfile.TemporaryDirectory() as td:
            env=Path(td)/"with space"/"venv"
            py=env/("Scripts/python.exe" if os.name=="nt" else "bin/python")
            real=m.run
            calls=[]
            def guarded(cmd, ui, label, *a, **k):
                if "pip" in cmd and "install" in cmd:
                    calls.append(cmd)
                    raise m.Blocked("test stopped before package download")
                return real(cmd,ui,label,*a,**k)
            with patch.object(m,"ENV",env),patch.object(m,"VPY",py),patch.object(m,"run",guarded):
                with self.assertRaisesRegex(m.Blocked,"before package download"):
                    m.environment(m.parse(["setup"]),self.ui)
                self.assertTrue((env/"pyvenv.cfg").is_file())
                self.assertEqual(calls[0][0],py)
                self.assertIn("https://pypi.org/simple",calls[0])
                calls.clear()
                with self.assertRaisesRegex(m.Blocked,"requires setup"):
                    m.environment(m.parse(["setup","--offline"]),self.ui)
                self.assertFalse(calls)

if __name__=="__main__":
    unittest.main(verbosity=2)
