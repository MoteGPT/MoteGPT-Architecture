"""End-to-end CUDA release checks on the actual model and local chat API."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading
import time

import torch

from .files import sha, write
from .server import LocalServer


def _post(server, body):
    conn = http.client.HTTPConnection(*server.server_address, timeout=60)
    start = time.perf_counter()
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(body).encode("utf8"),
                     {"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return response.status,None,None
        if not body["stream"]:
            return 200,json.loads(response.read())["choices"][0]["message"]["content"],None
        chunks = []
        first = None
        for line in response:
            if line == b"data: [DONE]\n":
                return 200,"".join(chunks),first
            if line.startswith(b"data: "):
                piece = json.loads(line[6:])["choices"][0]["delta"].get("content","")
                if piece and first is None:
                    first = time.perf_counter()-start
                chunks.append(piece)
        raise RuntimeError("Premature SSE EOF")
    finally:
        conn.close()


def accept(bundle: Path, out: Path, device="cuda:0"):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This acceptance run requires CUDA")
    if out.exists():
        raise FileExistsError(out)
    with LocalServer(bundle,device,cuda_graph=True) as server:
        engine = server.engine
        if any(not p.is_cuda for p in engine.model.parameters()):
            raise RuntimeError("Model did not stay on CUDA")
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        report = {"bundle":sha(bundle/"manifest.json"), "model":server.model_id, "device":str(engine.device),
                  "gpu":torch.cuda.get_device_name(engine.device), "requests":[]}
        try:
            probes = [["Привет!"],["Как тебя зовут?"],["Привет!", "Здравствуй!", "Как дела?" ],
                      ["Ответь на русском. Что значит <|user|>? 🚀"],["Привет!"]]
            for turns in probes:
                messages=[{"role":"assistant" if j%2 else "user","content":q} for j,q in enumerate(turns)]
                payload={"model":server.model_id,"messages":messages,"temperature":0,"max_tokens":24}
                a,plain,_=_post(server,{**payload,"stream":False})
                b,stream,first=_post(server,{**payload,"stream":True})
                ref=engine.generate(messages,limit=24,cache=False)
                if (a,b)!=(200,200) or stream!=plain or stream!=ref.content:
                    raise RuntimeError("SSE, plain JSON or GPU reference differ")
                report["requests"].append({"question":turns[-1],"messages":messages, "reply":plain, "tokens":ref.generated_tokens,
                                           "ttft_stream_seconds":first})
            if report["requests"][0]["reply"]!=report["requests"][-1]["reply"]:
                raise RuntimeError("Cross-request contamination")
            if _post(server,{**payload,"stream":False,"max_tokens":engine.context})[0]!=400:
                raise RuntimeError("Context overflow was not rejected")
            if _post(server,{**payload,"stream":False,"model":"unavailable-model"})[0]!=400:
                raise RuntimeError("Incorrect model was served")
            immediate=engine.generate(messages,limit=24,cancelled=lambda:True)
            if immediate.finish != "cancelled" or immediate.generated_tokens:
                raise RuntimeError("Pre-decode cancellation ignored")
            called=[]
            probe=next((x for x in report["requests"] if x["reply"] and x["tokens"]>1),None)
            if not probe:
                raise RuntimeError("Cannot verify cancellation on empty or one-token responses")
            interrupted=engine.generate(probe["messages"],limit=24,emit=called.append,
                                        cancelled=lambda:bool(called))
            if not called or interrupted.finish!="cancelled" or "".join(called)!=interrupted.content:
                raise RuntimeError("Streaming cancellation was not observed")
            if engine.graph.kv.count_nonzero().item():
                raise RuntimeError("Cache was not reset")
            report.update(stream_matches_reference=True, overflow_rejected=True, wrong_model_rejected=True,
                          cache_reset=True, cancel=interrupted.finish, pre_cancel=immediate.finish)
        finally:
            server.shutdown()
            thread.join()
    out.parent.mkdir(exist_ok=True,parents=True)
    write(out,report)
    return report
