"""Build the portable source kit for a local GPU or grant host. No private inputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
# Use explicit paths to keep private datasets, credentials, runs and logs outside.
INCLUDE = """
LICENSE docs/license-ru.md
Foundation.cmd FoundationChat.cmd
docs/foundation.md docs/foundation-ru.md docs/gpu.md docs/production-plan-ru.md
docs/shared-depth.md docs/results/pilot-depth.json docs/results/recall-400.json docs/results/recall-800.json
tools/review_depth.py tools/emmy_probe.py tools/test_cloud_ddp.py
examples/foundation-mini.jsonl examples/diagnostic.jsonl
tools/cloud_profiles.py tools/cloud_train.py tools/training_policy.py tools/pack_foundation.py
tools/gpu_training.py tools/benchmark_gpu.py tools/depth.py tools/depth_study.py
tests/test_acceleration.py tests/test_depth.py
modules/MoteGPT-Native/model.py modules/MoteGPT-Native/native_inference.py
modules/MoteGPT-Native/v2/incremental.py modules/MoteEval/score.py modules/MoteEval/local_run.py
foundation/__init__.py foundation/__main__.py foundation/acceptance.py foundation/codec.py
foundation/hardware.py tests/test_hardware.py docs/hardware.md
foundation/corpus.py foundation/cuda_decode.py foundation/demo.py foundation/diagnostic.py
foundation/dialogue.py foundation/evaluate.py foundation/files.py foundation/gpu_checks.py
foundation/grounding.py foundation/import_local.py foundation/pair_eval.py foundation/planning.py
foundation/profile.py foundation/profiles.json foundation/requirements.txt foundation/runtime.py
foundation/server.py foundation/training.py foundation/transfer.py foundation/trial.py
""".split()


def package(destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp)/"source.zip"
        checksums = []
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for name in sorted(INCLUDE):
                p=ROOT/name
                if p.resolve()!=p or not p.is_file():
                    raise ValueError(f"Missing file or link: {name}")
                raw=p.read_bytes()
                if name.endswith(".cmd"):
                    raw=raw.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
                checksums.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")
                z.writestr(zipfile.ZipInfo(name),raw,compress_type=zipfile.ZIP_DEFLATED)
            z.writestr(zipfile.ZipInfo("SHA256SUMS"),"".join(checksums),compress_type=zipfile.ZIP_DEFLATED)
        target.rename(destination)
    print(destination, hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    package(cli.parse_args().out)
