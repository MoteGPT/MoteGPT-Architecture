"""MoteGPT source lab: isolated Windows bootstrap and bounded CPU checks."""
import argparse
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from mote_registry import MODULES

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

def run(cmd, ui, tag, cwd=ROOT, timeout=120, extra_env=None):
    """Stream without waiting for a newline to update elapsed time. All children are bounded."""
    started = time.monotonic()
    proc = subprocess.Popen([str(x) for x in cmd], cwd=cwd, env={**RUNTIME_ENV, **(extra_env or {})}, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    q = queue.Queue()
    def reader():
        try:
            for line in proc.stdout:
                q.put(" ".join(line.rstrip().split())[:2048])
        finally:
            q.put(None)
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    tail, last = deque(maxlen=6), "starting"
    try:
        while True:
            if time.monotonic() - started > timeout:
                raise Failed(f"{tag}: timed out after {timeout}s")
            try:
                line = q.get(timeout=.15)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                last = line
                tail.append(line)
                if ui.verbose:
                    ui.say("    " + line)
                else:
                    ui.log("    " + line)
            if ui.live and not ui.verbose:
                ui.tick(tag, time.monotonic()-started, last)
        left = max(.25, timeout - (time.monotonic() - started))
        try:
            code = proc.wait(timeout=left)
        except subprocess.TimeoutExpired as e:
            raise Failed(f"{tag}: timed out after {timeout}s") from e
        if code:
            raise Failed(f"{tag}: exit {code}; " + " / ".join(tail))
    finally:
        if proc.poll() is None:
            # Compilers/pip can have children; stop only our own subprocess tree.
            if os.name == "nt":
                killer = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
                subprocess.run([str(killer), "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        t.join(timeout=3)
        proc.stdout.close()
        ui.clear()
    ui.say(f"    OK  {tag}  ({time.monotonic()-started:.1f}s)")

def versions(exe, keys):
    code = ("import importlib.metadata as m,json,sys;d={};\n"
            "for k in sys.argv[1:]:\n try:d[k]=m.version(k)\n except m.PackageNotFoundError:pass\n"
            "print(json.dumps(d))")
    out = subprocess.check_output([str(exe), *PY, "-c", code, *keys], env=RUNTIME_ENV, timeout=30)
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
            if ENV.exists():
                raise Blocked("Incomplete .mote/venv. Inspect it and rename it before retrying setup.")
            ui.say("Creating an isolated .mote/venv ...")
            run([sys.executable, *PY, "-m", "venv", str(ENV)], ui, "create venv", timeout=180)
        cfg = (ENV / "pyvenv.cfg").read_text(encoding="utf-8")
        if "include-system-site-packages=false" not in cfg.replace(" ", "").lower().splitlines():
            raise Blocked("Managed venv is not isolated; rename .mote/venv and rerun setup.")
        identity = subprocess.check_output([str(py), *PY, "-c",
            "import json,sys;print(json.dumps([sys.prefix, sys.base_prefix]))"], env=RUNTIME_ENV, timeout=30)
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
            if versions(py, PINS) != PINS:
                raise Failed("Installed versions differ from the CPU profile.")
        run([py, *PY, "-m", "pip", "--isolated", "--disable-pip-version-check", "check"], ui, "venv dependency consistency")
    installed = versions(py, ("torch", "numpy"))
    ui.say(f"Python: {py} | torch={installed.get('torch','missing')} | numpy={installed.get('numpy','missing')}")
    return py, installed

def integrity(ui):
    found = json.loads((ROOT / "MODULES.json").read_text(encoding="utf-8"))["modules"]
    if set(found) != set(MODULES):
        raise Failed("Registry and MODULES.json name different modules.")
    actual = {p.name for p in (ROOT/"modules").iterdir() if p.is_dir()}
    if actual != set(found):
        raise Failed("Unexpected or missing module directories: " + ", ".join(sorted(actual ^ set(found))))
    run([sys.executable, *PY, TOOLS / "verify_modules.py"], ui, f"source integrity: {len(found)} modules / {sum(len(m['files']) for m in found.values())} files")

def examine(name, module, py, installed, folder, compiler, ui):
    """Result covers only the named checks. Outside-scope capabilities are always separate."""
    missing = [x for x in module.deps if x not in installed]
    if missing:
        return "BLOCKED", "Missing: " + ", ".join(missing)
    checked = 0
    skipped = []
    dest = folder/name
    shutil.copytree(ROOT/"modules"/name, dest, ignore=shutil.ignore_patterns("__pycache__"))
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
    logs = STATE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with (logs/(stamp+".log")).open("x", encoding="utf-8") as sink:
        ui = Console(args.plain, args.verbose, sink)
        ui.say("MoteGPT / Source Lab   |   CPU only   |   "+args.command)
        ui.say("Log: "+str(Path(sink.name).relative_to(ROOT)))
        start = time.monotonic()
        integrity(ui)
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
                    state, note = examine(name,MODULES[name],py,installed,Path(tmp),compiler,ui)
                except (Failed,OSError,subprocess.SubprocessError) as e:
                    state,note = "FAIL",str(e)
                rows.append((name,state,time.monotonic()-t,note))
                ui.say("  "+state+"  "+note)
                if MODULES[name].outside:
                    ui.say("  OUT OF SCOPE: "+MODULES[name].outside)
        integrity(ui)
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
