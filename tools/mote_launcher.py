"""MoteGPT source lab: isolated Windows bootstrap and bounded CPU checks."""
import argparse
import codecs
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from mote_registry import MODULES
from verify_modules import load_manifest, check_all, copy_module, directory, regular_file

ROOT = TOOLS.parent
STATE = ROOT / ".mote"
ENV = STATE / "venv"
VPY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PY = ["-I", "-B", "-u", "-X", "utf8"]
PINS = {
    "numpy": "2.3.5", "setuptools": "80.9.0", "typing-extensions": "4.15.0",
    "filelock": "3.20.3", "sympy": "1.14.0", "mpmath": "1.3.0", "networkx": "3.5",
    "jinja2": "3.1.6", "MarkupSafe": "3.0.3", "fsspec": "2025.10.0", "torch": "2.11.0+cpu",
}
RUNTIME_ENV = os.environ.copy()
for key in list(RUNTIME_ENV):
    if key.startswith(("PIP_", "PYTHON")) or key in ("MOTE_NEXT_ROOT", "VIRTUAL_ENV"):
        RUNTIME_ENV.pop(key)
RUNTIME_ENV.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PIP_CONFIG_FILE=os.devnull, NO_PROXY="127.0.0.1,localhost",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

class Blocked(Exception):
    pass

class Failed(Exception):
    pass

class Console:
    def __init__(self, plain, verbose, sink):
        self.live = sys.stdout.isatty() and not plain
        self.verbose, self.sink, self.width = verbose, sink, 0

    def clear(self):
        if self.width:
            print("\r" + " " * self.width + "\r", end="", flush=True)
            self.width = 0

    def log(self, text):
        self.sink.write(text + "\n")
        self.sink.flush()

    def say(self, text):
        self.clear()
        print(text, flush=True)
        self.log(text)

    def tick(self, tag, elapsed, last):
        if self.live:
            columns = max(15, shutil.get_terminal_size((80, 24)).columns - 2)
            line = f"  {tag[:max(5,columns//3)]} | {elapsed:5.1f}s | {last}"[:columns]
            print("\r" + line + " " * max(0, self.width - len(line)), end="", flush=True)
            self.width = len(line)

# Bound memory, disk and rendering even for a child emitting arbitrary output.
# Each queue slot contains at most one fixed-size binary read.
READ_BYTES = 8192
QUEUE_SLOTS = 32
LINE_CHARS = 2048
LOG_CHARS = 256 * 1024
LOG_LINES = 2048
LINE_BREAKS = re.compile(r"[\r\n]")


class ProcessTree:
    """Own only this subprocess tree, not other user jobs."""
    def __init__(self):
        self.job = None
        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as w

            class Basic(c.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", c.c_longlong),
                    ("PerJobUserTimeLimit", c.c_longlong),
                    ("LimitFlags", w.DWORD),
                    ("MinimumWorkingSetSize", c.c_size_t),
                    ("MaximumWorkingSetSize", c.c_size_t),
                    ("ActiveProcessLimit", w.DWORD),
                    ("Affinity", c.c_size_t),
                    ("PriorityClass", w.DWORD),
                    ("SchedulingClass", w.DWORD),
                ]

            class IO(c.Structure):
                _fields_ = [(name, c.c_ulonglong) for name in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
                )]

            class Extended(c.Structure):
                _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO),
                            ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t),
                            ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t)]

            self.kernel = c.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
            self.kernel.CreateJobObjectW.restype = w.HANDLE
            self.kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
            self.kernel.SetInformationJobObject.restype = w.BOOL
            self.kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
            self.kernel.AssignProcessToJobObject.restype = w.BOOL
            self.kernel.CloseHandle.argtypes = [w.HANDLE]
            self.kernel.CloseHandle.restype = w.BOOL
            self.job = self.kernel.CreateJobObjectW(None, None)
            if not self.job:
                raise c.WinError(c.get_last_error())
            info = Extended()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self.kernel.SetInformationJobObject(self.job, 9, c.byref(info), c.sizeof(info)):
                error = c.WinError(c.get_last_error())
                self.close()
                raise error

    def popen_options(self):
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        return {"start_new_session": True}

    def attach(self, proc):
        if os.name == "nt":
            import ctypes as c
            if not self.kernel.AssignProcessToJobObject(self.job, int(proc._handle)):
                error = c.WinError(c.get_last_error())
                # The wrapper cannot spawn anything until its gate is released.
                raise error

    def close(self, proc=None, attached=False):
        if self.job:
            # Descendants are terminated even when the direct child already exited.
            self.kernel.CloseHandle(self.job)
            self.job = None
        if proc is not None and attached and os.name != "nt":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        if proc is not None:
            proc.wait(timeout=10)


def gate_executable():
    # Windows venv Scripts/python.exe is a redirector which might spawn the
    # actual interpreter before we can assign it to the Job. Use the actual
    # base CPython for the gated wrapper, keeping the target command unchanged.
    executable = Path(sys._base_executable).resolve(strict=True)
    prefix = Path(sys.base_prefix).resolve(strict=True)
    if not executable.is_relative_to(prefix):
        raise Failed("Cannot establish a contained base Python interpreter.")
    regular_file(executable)
    return executable


def run(cmd, ui, tag, cwd=ROOT, timeout=120, extra_env=None, capture_limit=0):
    """Stream bounded output with a monotonic timeout and process-tree cleanup."""
    started = time.monotonic()
    tree, proc, t, attached = ProcessTree(), None, None, False
    stop = threading.Event()
    captured = bytearray() if capture_limit else None
    q = queue.Queue(maxsize=QUEUE_SLOTS)

    def offer(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def reader():
        try:
            while not stop.is_set():
                chunk = proc.stdout.read1(READ_BYTES)
                if not chunk or not offer(chunk):
                    break
        except (OSError, ValueError):
            if not stop.is_set():
                offer(Failed(f"{tag}: output read failed"))
        finally:
            offer(None)

    tail, last = deque(maxlen=6), "starting"
    pending, truncated, printed, lines, log_capped = "", False, 0, 0, False
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    next_tick = started

    def accumulate(fragment):
        nonlocal pending, truncated
        space = LINE_CHARS - len(pending)
        pending += fragment[:space]
        truncated |= len(fragment) > space

    def emit():
        nonlocal pending, truncated, last, printed, lines, log_capped
        # Avoid terminal escape sequences and control characters from child output.
        line = " ".join("".join(ch if ch.isprintable() else " " for ch in pending).split())
        if truncated:
            line = line[:LINE_CHARS-16] + " [line clipped]"
        pending, truncated = "", False
        if not line:
            return
        last = line
        tail.append(line)
        if printed + len(line) + 5 > LOG_CHARS or lines >= LOG_LINES:
            if not log_capped:
                ui.log("    [child output capped; diagnostics tail retained]")
                log_capped = True
            return
        if ui.verbose:
            ui.say("    " + line)
        else:
            ui.log("    " + line)
        printed += len(line) + 5
        lines += 1

    def consume(text):
        start = 0
        for match in LINE_BREAKS.finditer(text):
            accumulate(text[start:match.start()])
            emit()
            start = match.end()
        accumulate(text[start:])

    try:
        command = [str(x) for x in cmd]
        gated = os.name == "nt"
        if gated:
            # Spawn the real command only after Job assignment. This eliminates
            # the parent-exited/spawned-descendants-before-assign race.
            child = ("import sys,subprocess; "
                     "sys.exit(subprocess.call(sys.argv[1:],stdin=subprocess.DEVNULL) "
                     "if sys.stdin.buffer.read(1)==b'1' else 125)")
            command = [str(gate_executable()), *PY, "-S", "-c", child, *command]
        proc = subprocess.Popen(command, cwd=cwd,
                                env={**RUNTIME_ENV, **(extra_env or {})},
                                stdin=subprocess.PIPE if gated else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                **tree.popen_options())
        tree.attach(proc)
        attached = True
        if gated:
            proc.stdin.write(b"1")
            proc.stdin.close()
        t = threading.Thread(target=reader, daemon=True, name="mote-output-reader")
        t.start()
        while True:
            now = time.monotonic()
            if now - started > timeout:
                raise Failed(f"{tag}: timed out after {timeout}s")
            try:
                chunk = q.get(timeout=min(.15, max(.001, started+timeout-now)))
            except queue.Empty:
                chunk = b""
            if isinstance(chunk, Failed):
                raise chunk
            if chunk is None:
                consume(decoder.decode(b"", final=True))
                emit()
                break
            if chunk:
                if captured is not None:
                    if len(captured) + len(chunk) > capture_limit:
                        raise Failed(f"{tag}: captured output exceeds {capture_limit} bytes")
                    captured.extend(chunk)
                consume(decoder.decode(chunk))
            now = time.monotonic()
            if ui.live and not ui.verbose and now >= next_tick:
                ui.tick(tag, now-started, last)
                next_tick = now + .2
        left = max(0, timeout - (time.monotonic() - started))
        try:
            code = proc.wait(timeout=left)
        except subprocess.TimeoutExpired as e:
            raise Failed(f"{tag}: timed out after {timeout}s") from e
        if code:
            raise Failed(f"{tag}: exit {code}; " + " / ".join(tail))
    finally:
        stop.set()
        try:
            tree.close(proc, attached)
        finally:
            if t is not None:
                t.join(timeout=3)
            # Never close a pipe while the reader is still in a blocking read.
            # Contained descendants should be gone at this point.
            if proc is not None and (t is None or not t.is_alive()):
                proc.stdout.close()
            if proc is not None and proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
            ui.clear()
            if t is not None and t.is_alive():
                raise Failed(f"{tag}: output reader did not terminate")
    ui.say(f"    OK  {tag}  ({time.monotonic()-started:.1f}s)")
    return bytes(captured) if captured is not None else None


class SilentConsole:
    live = verbose = False

    def say(self, text):
        pass

    def log(self, text):
        pass

    def clear(self):
        pass


def checked_output(cmd, tag):
    return run(cmd, SilentConsole(), tag, timeout=30, capture_limit=64*1024)


def versions(exe, keys):
    code = ("import importlib.metadata as m,json,sys;d={};\n"
            "for k in sys.argv[1:]:\n try:d[k]=m.version(k)\n except m.PackageNotFoundError:pass\n"
            "print(json.dumps(d))")
    out = checked_output([str(exe), *PY, "-c", code, *keys], "package metadata")
    return json.loads(out)

def environment(args, ui):
    if args.use_current:
        py = Path(sys.executable)
        ui.say("Environment: existing interpreter (read-only; CPU only).")
    else:
        py = VPY
        if not py.is_file():
            if args.offline or args.command == "doctor":
                raise Blocked("No managed venv. Run MoteGPT.cmd setup or add --use-current for an existing Python.")
            try:
                ENV.lstat()
            except FileNotFoundError:
                pass
            else:
                raise Blocked("Incomplete .mote/venv. Inspect it and rename it before retrying setup.")
            ui.say("Creating an isolated .mote/venv ...")
            run([sys.executable, *PY, "-m", "venv", str(ENV)], ui, "create venv", timeout=180)
        directory(ENV)
        if os.name == "nt":
            directory(py.parent)
            regular_file(py)
        cfg_path = ENV / "pyvenv.cfg"
        regular_file(cfg_path)
        with cfg_path.open("rb") as stream:
            raw_cfg = stream.read(64*1024+1)
        if len(raw_cfg) > 64*1024:
            raise Blocked("Managed venv configuration exceeds size limit.")
        cfg = raw_cfg.decode("utf-8")
        if "include-system-site-packages=false" not in cfg.replace(" ", "").lower().splitlines():
            raise Blocked("Managed venv is not isolated; rename .mote/venv and rerun setup.")
        identity = checked_output([str(py), *PY, "-c",
            "import json,sys;print(json.dumps([sys.prefix, sys.base_prefix]))"], "venv identity")
        prefix, base = map(Path, json.loads(identity))
        if prefix.resolve() != ENV.resolve() or prefix.resolve() == base.resolve():
            raise Blocked("Refusing to install outside the managed virtual environment.")
        installed = versions(py, PINS)
        missing = [k for k in PINS if installed.get(k) != PINS[k]]
        if missing:
            if args.offline or args.command == "doctor":
                raise Blocked("Managed environment requires setup: " + ", ".join(f"{k}=={PINS[k]}" for k in missing))
            pip = [py, *PY, "-m", "pip", "--isolated", "--no-input", "--disable-pip-version-check",
                   "install", "--no-deps", "--only-binary=:all:", "--no-cache-dir", "--index-url"]
            ordinary = [f"{k}=={PINS[k]}" for k in missing if k != "torch"]
            if ordinary:
                ui.say("Installing pinned Python wheels in .mote/venv (PyPI) ...")
                run([*pip, "https://pypi.org/simple", *ordinary], ui, "Python dependencies", timeout=1200)
            if "torch" in missing:
                ui.say("Installing the CPU-only PyTorch wheel from download.pytorch.org ...")
                run([*pip, "https://download.pytorch.org/whl/cpu", "torch=="+PINS["torch"]],
                    ui, "CPU PyTorch", timeout=1800)
            installed = versions(py, PINS)
            if installed != PINS:
                raise Failed("Installed versions differ from the CPU profile.")
        run([py, *PY, "-m", "pip", "--isolated", "--disable-pip-version-check", "check"], ui, "venv dependency consistency")
    if args.use_current:
        installed = versions(py, ("torch", "numpy"))
    else:
        installed = {k: installed[k] for k in ("torch", "numpy") if k in installed}
    ui.say(f"Python: {py} | torch={installed.get('torch','missing')} | numpy={installed.get('numpy','missing')}")
    return py, installed

def integrity(ui, expected=None):
    found = load_manifest(ROOT)
    if expected is not None and found != expected:
        raise Failed("MODULES.json changed during this run.")
    if set(found) != set(MODULES):
        raise Failed("Registry and MODULES.json name different modules.")
    started = time.monotonic()
    count = check_all(ROOT, found)
    ui.say(f"    OK  source integrity: {len(found)} modules / {count} files  "
           f"({time.monotonic()-started:.1f}s)")
    return found


def examine(name, module, py, installed, folder, compiler, ui, manifest=None):
    """Result covers only the named checks. Outside-scope capabilities are always separate."""
    missing = [x for x in module.deps if x not in installed]
    if missing:
        return "BLOCKED", "Missing: " + ", ".join(missing)
    checked = 0
    skipped = []
    dest = folder/name
    if manifest is None:
        manifest = load_manifest(ROOT)
    copy_module(ROOT/"modules"/name, dest, manifest[name]["files"])
    for c in module.checks:
        ui.say("  > " + c.name)
        cwd = dest / c.where
        if c.builds and not compiler:
            msg = "native C check requires GCC on PATH (Windows: 64-bit MinGW-w64); compiler not found"
            ui.say("    SKIP  " + msg)
            skipped.append(c.name)
            continue
        for src, lib in c.builds:
            flags = ["-O3","-shared","-Wall","-Wextra","-Werror","-ffp-contract=off"]
            if os.name != "nt":
                flags.append("-fPIC")
            run([compiler,*flags,"-o",lib,src], ui, "build "+lib, cwd)
        # The vendored tile test requires bit identity, not merely an FP32 tolerance.
        # Pin Intel MKL's reproducible branch for this check only; no global setting changes.
        reproducible = {"MKL_CBWR": "COMPATIBLE"} if name == "MoteTrain" else None
        if reproducible:
            ui.log("    MoteTrain test environment: MKL_CBWR=COMPATIBLE")
        run([py,*PY,TOOLS/"mote_probe.py",*c.args], ui, c.args[0]+": "+c.name, cwd, 180, reproducible)
        checked += 1
    if skipped:
        return "PARTIAL", f"{checked}/{len(module.checks)} checks; SKIP {len(skipped)} native (GCC missing)"
    return "PASS", f"{checked}/{len(module.checks)} check groups"

def parse(argv):
    p = argparse.ArgumentParser(description="MoteGPT source lab | CPU checks on synthetic fixtures")
    p.add_argument("command", nargs="?", default="live", choices=("live","check","setup","doctor","list"))
    p.add_argument("--doctor", action="store_true", help="alias for doctor (no install or tests)")
    p.add_argument("--module", choices=tuple(MODULES), action="append", help="test only this module; repeatable")
    p.add_argument("--use-current", action="store_true", help="read-only use of launcher Python; never installs")
    p.add_argument("--offline", action="store_true", help="refuse all package downloads or setup")
    p.add_argument("--plain", action="store_true", help="line-oriented output; automatic on redirection")
    p.add_argument("--verbose", "-v", action="store_true", help="print every child output line")
    p.add_argument("--strict", action="store_true", help="nonzero if an optional native kernel check was skipped")
    args = p.parse_args(argv)
    if args.doctor:
        args.command = "doctor"
    if args.module and args.command not in ("live","check"):
        p.error("--module applies to live/check only")
    return args

def main(argv):
    args = parse(argv)
    if args.command == "list":
        for name, module in MODULES.items():
            print(name + ": " + "; ".join(c.name for c in module.checks))
        return 0
    if sys.version_info[:2] not in ((3,11),(3,12)) or struct.calcsize("P") != 8:
        print("[BLOCKED] Use 64-bit Python 3.11 or 3.12.", file=sys.stderr)
        return 2
    STATE.mkdir(exist_ok=True)
    directory(STATE)
    logs = STATE / "logs"
    logs.mkdir(exist_ok=True)
    directory(logs)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with (logs/(stamp+".log")).open("x", encoding="utf-8") as sink:
        ui = Console(args.plain, args.verbose, sink)
        ui.say("MoteGPT / Source Lab   |   CPU only   |   "+args.command)
        ui.say("Log: "+str(Path(sink.name).relative_to(ROOT)))
        start = time.monotonic()
        manifest = integrity(ui)
        compiler = shutil.which("gcc")
        ui.say("C compiler: " + (compiler or "not found (optional native checks will skip)"))
        py, installed = environment(args, ui)
        if args.command in ("doctor", "setup"):
            if set(installed) != {"numpy","torch"}:
                raise Blocked("Required packages missing: use MoteGPT.cmd setup to install into the managed venv.")
            run([py,*PY,"-c","import numpy,torch;assert (torch.tensor([2.],device='cpu')*3).item()==6"],
                ui, "CPU package imports + tensor operation")
            ui.say("READY: source and CPU environment checked. Tests were not run.")
            return 0
        names = list(dict.fromkeys(args.module or MODULES))
        rows = []
        with tempfile.TemporaryDirectory(prefix="mote-source-lab-") as tmp:
            for number,name in enumerate(names, 1):
                ui.say(f"\n[{number}/{len(names)}] {name}")
                t = time.monotonic()
                try:
                    state, note = examine(name,MODULES[name],py,installed,Path(tmp),compiler,ui,manifest)
                except (Failed,OSError,ValueError,subprocess.SubprocessError) as e:
                    state,note = "FAIL",str(e)
                rows.append((name,state,time.monotonic()-t,note))
                ui.say("  "+state+"  "+note)
                if MODULES[name].outside:
                    ui.say("  OUT OF SCOPE: "+MODULES[name].outside)
        integrity(ui, manifest)
        ui.say("\nMODULE                  RESULT      TIME   COVERAGE")
        for name,state,seconds,note in rows:
            ui.say(f"{name:<22}  {state:<7} {seconds:6.1f}s  {note[:88]}")
        counts = Counter(r[1] for r in rows)
        ui.say(" | ".join(f"{n} {s}" for s,n in counts.items())+f" | total {time.monotonic()-start:.1f}s")
        ui.say("Source checks only. No training run, quality score or combined-model certification.")
        return int(bool(counts["FAIL"] or counts["BLOCKED"] or (args.strict and counts["PARTIAL"])))

def entry():
    try:
        return main(sys.argv[1:])
    except KeyboardInterrupt:
        print("\nCANCELLED: interrupted by user.", file=sys.stderr)
        return 130
    except Blocked as e:
        print("[BLOCKED] " + str(e), file=sys.stderr)
        return 2
    except (Failed,OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
        print("[FAIL] " + str(e), file=sys.stderr)
        return 1

if __name__ == "__main__":
    rc = entry()
    # Explorer double-click: leave result visible. Redirections/explicit subcommands never pause.
    if len(sys.argv)==1 and os.name=="nt" and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            input("\nPress Enter to close ...")
        except (KeyboardInterrupt,EOFError):
            pass
    raise SystemExit(rc)
