"""Run the vendored MoteEval protocol against one locally exported model."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading

from .files import ROOT, read, sha, write
from .server import LocalServer

EVAL = ROOT/"modules/MoteEval"


def call(tool, *args):
    subprocess.run([sys.executable,"-B","-X","utf8",str(EVAL/tool),*map(str,args)],
                   check=True, stdout=subprocess.DEVNULL)


def evaluate(bundle: Path, suite: Path, requests: Path, out: Path, device="cuda:0", limit=128, cuda_graph=False):
    # Answer keys stay in the scorer. Only id/system/prompt go to local_run.
    tasks = read(suite)
    expected = [(r["id"],r["system"],r["prompt"]) for r in tasks if r["eligible"]]
    request_sha, suite_sha = sha(requests), sha(suite)
    if not expected or len(expected)!=len({r[0] for r in expected}):
        raise ValueError("Invalid suite IDs")
    records = [json.loads(line) for line in requests.read_text("utf8").splitlines()]
    if (any(set(r)!={"id","system","prompt"} for r in records)
            or sorted(expected)!=sorted((r["id"],r["system"],r["prompt"]) for r in records)):
        raise ValueError("Requests differ from eligible suite")
    out.mkdir(parents=True,exist_ok=False)
    pred = out/"predictions.jsonl"
    with LocalServer(bundle, device, cuda_graph=cuda_graph) as server:
        model = server.model_id
        for _, system, question in expected:
            prefix = server.engine.codec.conversation([{"role":"user","content":system+"\n\n"+question}],prompt=True)[0]
            if len(prefix)+limit > server.engine.context:
                raise ValueError("An evaluation item exceeds the context budget")
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            call("local_run.py","--url",f"http://127.0.0.1:{server.server_port}/v1",
                 "--model",model,"--requests",requests,"--out",pred,
                 "--limit",len(expected),"--max-tokens",limit)
        finally:
            server.shutdown()
            thread.join()
    if sha(requests)!=request_sha or sha(suite)!=suite_sha:
        raise ValueError("Evaluation inputs changed")
    call("score.py","score","--suite",suite,"--predictions",pred,"--out",out/"report.json")
    report = read(out/"report.json")
    write(out/"run.json",dict(model=model,device=device,precision="fp32",max_tokens=limit,
          graph_sha=sha(ROOT/"foundation/cuda_decode.py") if cuda_graph else None,
          codec_sha=sha(ROOT/"foundation/codec.py"), tokenizer_sha=server.engine.manifest["files"]["tokenizer.json"],
          bundle=sha(bundle/"manifest.json"),suite=suite_sha,requests=request_sha,
          template="system + blank line + prompt in first user turn", scorer=sha(EVAL/"score.py"),
          runtime=sha(ROOT/"foundation/runtime.py"),server=sha(ROOT/"foundation/server.py")))
    if not report["complete"]:
        raise RuntimeError(f"Incomplete predictions in {out}")
    return report["groups"]


def compare(suite, base, tuned, out):
    original, candidate = [read(d/"run.json") for d in (base,tuned)]
    keys = set(original) - {"model","bundle"}
    if (set(original)!=set(candidate) or any(original[k]!=candidate[k] for k in keys) or original["suite"]!=sha(suite)
            or original["scorer"]!=sha(EVAL/"score.py")):
        raise ValueError("Protocol or suite changed")
    for d, meta in [(base,original),(tuned,candidate)]:
        if read(d/"report.json")["predictions_sha"]!=sha(d/"predictions.jsonl"):
            raise ValueError("Predictions changed since scoring")
        if read(d/"predictions.jsonl.meta.json")["model"]!=meta["model"]:
            raise ValueError("Model identity mismatch")
    call("score.py","compare","--suite",suite,"--base",base/"predictions.jsonl",
         "--tuned",tuned/"predictions.jsonl","--out",out)
    result = read(out)
    if not result["complete_pairs"] or not result["pairing_metadata"]["matched_config_verified"]:
        raise ValueError("No complete verified comparison")
    return result
