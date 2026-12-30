"""Dependency-free tests for the orchestration contract (no downloads/GPU)."""
import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import tracemalloc
import unittest
from unittest.mock import patch, Mock
import os
import stat
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mote_launcher as m
import verify_modules as verify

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
            root = Path(td)/"source"
            base = root/"modules"/"MoteTrain"
            base.mkdir(parents=True)
            data = b"synthetic source"
            (base/"decode.c").write_bytes(data)
            manifest = {"MoteTrain":{"files":{"decode.c":hashlib.sha256(data).hexdigest()}}}
            dest = Path(td)/"disposable"
            dest.mkdir()
            with patch.object(m,"ROOT",root):
                state,note=m.examine("MoteTrain",m.MODULES["MoteTrain"],Path(sys.executable),{"torch":"test"},dest,None,self.ui,manifest)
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

    def test_flood_and_newlineless_output_stay_bounded(self):
        cmd = [sys.executable, *m.PY, "-c",
               "import sys; sys.stdout.buffer.write(b'x'*(8*1024*1024)); "
               "print('\\n'); print('y'*96+'\\n',end='')"]
        tracemalloc.start()
        try:
            m.run(cmd,self.ui,"long-line",timeout=20)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertIn("[line clipped]",self.ui.sink.getvalue())
        self.assertLess(peak,4*1024*1024, f"peak launcher Python memory was {peak} bytes")
        self.assertLess(len(self.ui.sink.getvalue()),4096)
        cmd = [sys.executable, *m.PY, "-c",
               "for i in range(3000): print('y'*96)\n"
               "print('TAIL_DIAGNOSTIC'); raise SystemExit(3)"]
        with patch.object(m,"LOG_LINES",16), patch.object(m,"LOG_CHARS",4096):
            with self.assertRaisesRegex(m.Failed,"exit 3.*TAIL_DIAGNOSTIC"):
                m.run(cmd,self.ui,"many-lines")
        self.assertIn("[child output capped",self.ui.sink.getvalue())
        self.assertLess(len(self.ui.sink.getvalue()),8192)

    def test_capture_limit_and_utf8_spaces(self):
        cmd = [sys.executable, *m.PY, "-c", "print('first  second')"]
        self.assertEqual(m.run(cmd,self.ui,"capture",capture_limit=4096).rstrip(b"\r\n"),
                         b"first  second")
        cmd = [sys.executable, *m.PY, "-c", "print('q'*1000000)"]
        with self.assertRaisesRegex(m.Failed,"captured output exceeds"):
            m.run(cmd,self.ui,"capture-limit",capture_limit=1024)
        self.assertFalse(any(t.name=="mote-output-reader" for t in threading.enumerate()))

    def test_gate_uses_base_interpreter(self):
        actual = m.gate_executable()
        self.assertEqual(actual,Path(sys._base_executable).resolve())
        self.assertTrue(actual.is_relative_to(Path(sys.base_prefix).resolve()))
        if sys.prefix != sys.base_prefix:
            self.assertNotEqual(actual,Path(sys.executable).resolve())

    def test_timeout_kills_descendant_after_parent_exits(self):
        with tempfile.TemporaryDirectory() as td:
            started = Path(td)/"started.txt"
            marker = Path(td)/"leaked-child.txt"
            descendant = ("import time; from pathlib import Path; time.sleep(3); "
                          f"Path({str(marker)!r}).write_text('orphan')")
            program = ("import sys,subprocess; from pathlib import Path; "
                       f"subprocess.Popen([sys.executable,'-I','-B','-c',{descendant!r}]); "
                       f"Path({str(started)!r}).write_text('spawned')")
            with self.assertRaisesRegex(m.Failed,"timed out"):
                m.run([sys.executable,*m.PY,"-c",program], self.ui,"orphan-check",timeout=1.5)
            self.assertTrue(started.exists(),"the descendant was not actually spawned")
            time.sleep(3)
            self.assertFalse(marker.exists(),"orphan survived launcher timeout")
            self.assertFalse(any(t.name=="mote-output-reader" for t in threading.enumerate()))

    def test_manifest_strict_paths_schema_and_duplicates(self):
        digest = hashlib.sha256(b"x").hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            mf=root/"MODULES.json"
            mf.write_text('{"schema":1,"schema":1,"modules":{}}',encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"duplicate"):
                verify.load_manifest(root)
            for path in ("../escape.py","foo//test.py","C:/stray.py","folder/../stray.py",
                         "foo\\stray.py","folder/a.py:stream","CON","__pycache__/x.py"):
                mf.write_text(json.dumps({"schema":1,"modules":{"A":{"path":"modules/A",
                      "files":{path:digest}}}}),encoding="utf-8")
                with self.subTest(path=path),self.assertRaises(ValueError):
                    verify.load_manifest(root)
            mf.write_text(json.dumps({"schema":True,"modules":{"A":{"path":"modules/A",
                  "files":{"x.py":digest}}}}),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"schema"):
                verify.load_manifest(root)

    def test_snapshot_rejects_mutation_and_excludes_untracked(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            base=root/"module"
            base.mkdir()
            (base/"x.py").write_bytes(b"old")
            expected={"x.py":hashlib.sha256(b"old").hexdigest()}
            (base/"untracked.py").write_bytes(b"must not execute")
            original_hash = verify.hash_file
            def reject_extra_hash(path, *args):
                self.assertNotEqual(path.name,"untracked.py")
                return original_hash(path,*args)
            with patch.object(verify,"hash_file",side_effect=reject_extra_hash):
                with self.assertRaisesRegex(ValueError,"extra="):
                    verify.check_module(base,expected)
            dest=root/"snapshot"
            verify.copy_module(base,dest,expected)
            self.assertEqual({p.name for p in dest.iterdir()},{"x.py"})
            (base/"x.py").write_bytes(b"mutated")
            with self.assertRaisesRegex(ValueError,"changed during snapshot"):
                verify.copy_module(base,root/"bad",expected)
            with patch.object(verify,"MAX_FILE_BYTES",2):
                with self.assertRaisesRegex(ValueError,"exceeds"):
                    verify.hash_file(base/"x.py")

    def test_root_reparse_point_is_rejected(self):
        fake=Mock(st_mode=stat.S_IFDIR,st_file_attributes=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400))
        with patch.object(Path,"lstat",return_value=fake):
            with self.assertRaisesRegex(ValueError,"reparse"):
                verify.directory(Path("linked-module"))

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
