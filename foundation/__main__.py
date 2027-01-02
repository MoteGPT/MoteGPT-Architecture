"""Run from the repository root with python -m foundation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .files import PROFILES, write
from .hardware import ISSUE, auto_device, inspect_devices


def parser():
    p = argparse.ArgumentParser(prog="python -m foundation")
    sub = p.add_subparsers(dest="action",required=True)

    def command(name, paths, help_text):
        cmd = sub.add_parser(name, help=help_text)
        for option in paths.split():
            cmd.add_argument("--"+option,type=Path,required=True)
        return cmd

    command("doctor","","Check local FP32 training on each device; no upload")
    command("feedback","","Show the public issue form and private contact")
    cmd = command("demo","out","Offline training and export demonstration")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--steps", type=int, default=240)
    cmd = command("plan","","Estimate a fixed-batch configuration, without renting hardware")
    cmd.add_argument("--profile",choices=PROFILES,required=True)
    cmd.add_argument("--global-batch",type=int,required=True)
    cmd.add_argument("--provider",choices=("local","modal","templar","cloudrift"))
    cmd.add_argument("--gpu")
    cmd.add_argument("--gpus",type=int)
    cmd.add_argument("--probe",choices=("cuda","rocm"))
    cmd.add_argument("--checkpointing",action="store_true")
    cmd.add_argument("--reserve",default=20,type=int)
    cmd = command("budget","run","Estimate target exposures on the same hardware from a measured run")
    cmd.add_argument("--hours",type=float,required=True)
    cmd.add_argument("--reserve",type=int,default=20)
    cmd.add_argument("--node-hourly",type=float)
    command("import-local","root out","Convert the pinned private legacy text revisions")
    command("import-dialogue","root source data out","Prepare a private multi-turn candidate with instruction replay")
    cmd = command("grounding-data","source dialogue data out","Create paired reading tasks and private replay")
    cmd.add_argument("--pairs",type=int,default=22000)
    cmd = command("transfer-data","source dialogue data out","Prepare varied span-copy and instruction replay")
    cmd.add_argument("--count",type=int,default=58000)
    cmd = command("pairs","bundle pairs out","CUDA pair sensitivity and free-answer test")
    cmd.add_argument("--device",default="cuda:0")
    cmd.add_argument("--limit",type=int,default=16)
    cmd = command("prepare","input out","Fit a byte BPE on train only, then build NPY files")
    cmd.add_argument("--profile",choices=PROFILES,required=True)
    cmd.add_argument("--sft-from",type=Path,help="Use existing pretraining data tokenizer, build assistant masks")
    cmd.add_argument("--parent-input",type=Path,help="Original pretraining text for legacy data without holdout digests")
    cmd = command("profile","data out","Local fixed-budget Pilot GPU speed comparison")
    cmd.add_argument("--updates",type=int,default=12)
    cmd = command("train","data out","Start a new training run in a fresh directory")
    cmd.add_argument("--device",default="auto",help="auto (FP32), cpu, cuda:N (CUDA/ROCm), xpu:N (Intel)")
    cmd.add_argument("--precision",choices=("fp32","fp16","bf16"),default="fp32")
    cmd.add_argument("--steps",type=int,required=True)
    cmd.add_argument("--lr",type=float,default=.001)
    for k,v in (("batch",1),("accum",1),("every",100),("horizon",0),("warmup",0),
                ("seed",41),("threads",1),("val-batches",10000)):
        cmd.add_argument("--"+k,type=int,default=v)
    cmd.add_argument("--fast", action="store_true", help="CUDA BF16 with Triton, fused GQA and compact SFT")
    for k in ("checkpointing","fused","ddp"):
        cmd.add_argument("--"+k,action="store_true")
    cmd.add_argument("--init",type=Path,help="Compatible exported model to start a new phase")
    cmd.add_argument("--vram-fraction",type=float,help="Cap this process's PyTorch CUDA allocator")
    cmd = command("resume","data out","Use the saved recipe and a total target step")
    cmd.add_argument("--steps",type=int,required=True)
    cmd.add_argument("--init",type=Path)
    cmd.add_argument("--vram-fraction",type=float)
    cmd = command("recover","data run out","Copy the previous full checkpoint into a new run")
    cmd.add_argument("--init",type=Path)
    cmd = command("export","checkpoint data out","Write a new inference-only safetensors bundle")
    cmd.add_argument("--device",default="auto")
    cmd = command("verify","bundle checkpoint data","Compare exported tensors and cached logits with source")
    cmd.add_argument("--device",default="auto")
    cmd = command("chat","bundle","Local greedy chat, /reset for a fresh history, /exit to leave")
    cmd.add_argument("--prompt",help="Answer once, writing JSON to stdout")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--limit",type=int,default=48)
    cache = cmd.add_mutually_exclusive_group()
    cache.add_argument("--no-cache",action="store_true")
    cache.add_argument("--cuda-graph",action="store_true")
    command("choose","","Select a local experimental bundle and open a chat")
    cmd = command("serve","bundle","Loopback chat completions and SSE for local API clients")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--port",type=int,default=8091)
    cmd.add_argument("--cuda-graph",action="store_true")
    cmd = command("evaluate","bundle suite requests out","Run a local MoteEval suite via a temporary loopback server")
    cmd.add_argument("--cuda-graph",action="store_true")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--limit",type=int,default=128,help="Max response tokens per item")
    command("compare","suite base tuned out","Pair complete MoteEval results by task ID")
    cmd = command("diagnose","bundle data masked out","Language/assistant losses and short dialogue probes")
    cmd.add_argument("--cuda-graph",action="store_true")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--limit",type=int,default=64)
    cmd = command("benchmark","bundle data out","Measure cached and uncached fixed-token replay")
    cmd.add_argument("--device",default="auto")
    cmd.add_argument("--repeats",type=int,default=7)
    cmd.add_argument("--length",type=int,default=16)
    cmd = command("check-graph","bundle out","CUDA-only cache isolation, parity and paired latency")
    cmd.add_argument("--device",default="cuda:0")
    cmd.add_argument("--repeats",type=int,default=5)
    cmd.add_argument("--steps",type=int,default=32)
    cmd = command("accept","bundle out","GPU streaming, cancellation, isolation and reference checks")
    cmd.add_argument("--device",type=str,default="cuda:0")
    return p


def choose():
    from .files import ROOT
    names = {
        "pilot-transfer":"Pilot 41M · перенос на новые формулировки",
        "pilot-pairs":"Pilot 41M · чтение и контекст",
        "pilot-dialogue":"Pilot 41M · разговорный вариант",
        "pilot-sft":"Pilot 41M · инструкции",
        "pilot-1":"Pilot 41M · до SFT",
        "cuda/demo":"Tiny 1M · учебные примеры",
    }
    found = [(ROOT/"runs/foundation"/key/"bundle",label) for key,label in names.items()
             if (ROOT/"runs/foundation"/key/"bundle/manifest.json").is_file()]
    demo_bundle = ROOT/"runs/demo/bundle"
    if (demo_bundle/"manifest.json").is_file():
        found.append((demo_bundle, "Tiny · runs/demo"))
    if not found:
        raise FileNotFoundError("Нет локальных пакетов. Выполните Foundation.cmd demo --out runs/demo")
    print("MoteGPT Foundation · локальные эксперименты")
    print("Модели могут ошибаться и повторяться. История остаётся в памяти до выхода.")
    for i,(_,label) in enumerate(found,1):
        print(f"  {i}. {label}")
    try:
        selection = input("Номер модели или Enter для выхода > ").strip()
    except (EOFError,KeyboardInterrupt):
        return
    if not selection:
        return
    if not selection.isdecimal() or not 1<=int(selection)<=len(found):
        raise ValueError("Такой модели в списке нет")
    path,_ = found[int(selection)-1]
    return chat(argparse.Namespace(bundle=path,device=auto_device(),cuda_graph=False,
                                   no_cache=False,limit=64,prompt=None))


def chat(a):
    from .runtime import Engine
    engine = Engine(a.bundle, a.device, cuda_graph=a.cuda_graph)
    if a.prompt is not None:
        return asdict(engine.generate([{"role":"user","content":a.prompt}],a.limit,cache=not a.no_cache))
    m = engine.manifest
    print(f"MoteGPT Native · {m['profile']} · шаг {m['step']} · контекст {engine.context}")
    print("Экспериментальная модель. /reset — новый диалог, /report — сообщить о проблеме, /exit — выход.")
    history = []
    while True:
        try:
            text = input("\nВы > ").strip()
        except (KeyboardInterrupt,EOFError):
            return
        if not text:
            continue
        if text == "/exit":
            return
        if text == "/report":
            print(feedback())
            continue
        if text == "/reset":
            history.clear()
            print("История очищена.")
            continue
        request = [*history, {"role":"user","content":text}]
        try:
            print("MoteGPT > ",end="",flush=True)
            result = engine.generate(request,a.limit,cache=not a.no_cache,
                                     emit=lambda part: print(part,end="",flush=True))
            print()
            if result.content.strip():
                history = [*request,{"role":"assistant","content":result.content}]
            print(f"[{result.finish}, {result.generated_tokens} ток., {result.seconds:.2f} с]")
        except KeyboardInterrupt:
            print("\nОтвет отменён.")
        except ValueError as exc:
            print(exc)


def feedback():
    return (f"Public issue / Публичное обращение: {ISSUE}\n"
            "Private / Лично: MoteGPT.ai@gmail.com\n"
            "Run / Выполните: python -m foundation doctor\n"
            "Review before posting. Remove secrets and personal data. "
            "Проверьте текст, удалите секреты и личные данные.")


def main(a):
    if a.action == "doctor":
        return inspect_devices()
    if a.action == "feedback":
        print(feedback())
        return None
    if getattr(a, "device", None) == "auto":
        if a.action in ("pairs", "accept", "check-graph") or getattr(a, "ddp", False):
            raise ValueError("Select an explicit device for DDP and GPU-only checks")
        if (getattr(a, "precision", "fp32") != "fp32" or getattr(a, "fused", False)
                or getattr(a, "fast", False) or getattr(a, "cuda_graph", False)
                or getattr(a, "vram_fraction", None) is not None):
            a.device = "cuda:0"
        else:
            a.device = auto_device()
    if getattr(a, "cuda_graph", False) or a.action == "check-graph":
        import torch
        if not a.device.startswith("cuda") or torch.version.hip:
            raise ValueError("--cuda-graph requires NVIDIA CUDA")
    args = vars(a).copy()
    action = args.pop("action")
    if action == "demo":
        from .demo import demo
        return demo(**args)
    if action in ("plan","budget"):
        from .planning import plan, budget
        return (plan if action=="plan" else budget)(**args)
    if action == "import-local":
        from .import_local import import_local
        return import_local(a.root,a.out)
    if action == "import-dialogue":
        from .dialogue import import_dialogue
        return import_dialogue(**args)
    if action == "grounding-data":
        from .grounding import build
        return build(**args)
    if action == "transfer-data":
        from .transfer import build
        return build(**args)
    if action == "pairs":
        from .pair_eval import run
        return run(**args)
    if action == "prepare":
        from .corpus import prepare
        return prepare(a.input,a.out,a.profile,sft_from=a.sft_from,parent_input=a.parent_input)
    if action == "profile":
        from .profile import measure
        if a.out.exists():
            raise FileExistsError(a.out)
        result = measure(a.data,a.updates)
        a.out.parent.mkdir(exist_ok=True,parents=True)
        write(a.out,result)
        return result
    if action in ("train","resume"):
        from .training import train,resume_run
        return (train if action=="train" else resume_run)(**args)
    if action == "recover":
        from .training import recover
        return recover(**args)
    if action == "export":
        from .runtime import export
        return export(a.checkpoint,a.data,a.out,a.device)
    if action == "verify":
        from .runtime import verify_export
        return verify_export(**args)
    if action == "chat":
        return chat(a)
    if action == "choose":
        return choose()
    if action == "check-graph":
        from .gpu_checks import check_graph
        return check_graph(**args)
    if action == "accept":
        from .acceptance import accept
        return accept(**args)
    if action == "serve":
        from .server import serve
        return serve(**args)
    if action in ("evaluate","compare"):
        from .evaluate import evaluate, compare
        return (evaluate if action=="evaluate" else compare)(**args)
    if action in ("benchmark","diagnose"):
        from .diagnostic import benchmark, diagnose
        return (benchmark if action=="benchmark" else diagnose)(**args)
    raise ValueError(action)


if __name__ == "__main__":
    try:
        result = main(parser().parse_args())
        if result is not None:
            print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,ValueError,RuntimeError,KeyError,FloatingPointError,ImportError,AssertionError) as error:
        sys.exit(f"Foundation: {error}\nDiagnostics: python -m foundation doctor\nReport: {ISSUE}")
