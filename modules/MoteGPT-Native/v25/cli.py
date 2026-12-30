"""Independent MoteGPT V2.5 CLI. Does not launch a service or train."""
import argparse
from pathlib import Path
import stat

from v2.retrieval import search
from v25.architecture import Engine25,Profile,TOKEN,load_reviewed,prompt

def excerpts(path,question):
    info=path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size>6*1024**2:
        raise ValueError("Нужен обычный UTF-8 файл размером не более 6 МиБ")
    with path.open(encoding="utf-8-sig") as stream:
        return search(iter(lambda:stream.read(8192),""),question,TOKEN)

def printable(value):
    return "".join(ch for ch in value if ch in "\n\t" or (ch.isprintable() and ch!="\x1b"))

def main():
    p=argparse.ArgumentParser(prog="MoteGPT V2.5",description="Local inference with bounded request-local KV")
    p.add_argument("--prompt");p.add_argument("--context",default="")
    p.add_argument("--file",type=Path);p.add_argument("--show-excerpts",action="store_true")
    p.add_argument("--passes",type=int,choices=range(1,5),default=2)
    p.add_argument("--max-new",type=int,metavar="1..128",default=48)
    profile=p.add_mutually_exclusive_group()
    profile.add_argument("--portable",action="store_true",help="Reference attention and experts (the default)")
    profile.add_argument("--experimental-kernels",action="store_true",help="Try native GQA and packed experts; not the release default")
    profile.add_argument("--cuda-graph",action="store_true",help="Reuse a CUDA graph for single-token decoding")
    args=p.parse_args()
    if not 1<=args.max_new<=128:p.error("--max-new must be within 1..128")
    if args.file is not None and args.context:p.error("--file and --context are mutually exclusive")
    engine=None;doc=args.file;ctx=args.context

    def reply(q):
        nonlocal engine
        try:
            text=ctx
            if doc is not None:
                total,hits=excerpts(doc,q)
                if not hits:
                    print("Нет совпадений в документе.")
                    return 0
                if args.show_excerpts:
                    for n,hit in hits:print(f"[{n}/{total}] {printable(hit)}")
                text="\n".join(hit for _,hit in hits)
            ids=prompt(q,text)
            if len(ids)+args.max_new>2048:
                raise ValueError("Сократите контекст или уменьшите --max-new")
            if engine is None:
                if args.cuda_graph:
                    from v3.graph import DecodeGraph
                    model=load_reviewed()
                    if not model.base.embed.weight.is_cuda:raise ValueError("Для CUDA Graph нужна видеокарта NVIDIA.")
                    engine=DecodeGraph(model,passes=args.passes)
                else:
                    engine=Engine25(load_reviewed(),Profile() if args.experimental_kernels else Profile.portable())
            out=TOKEN.decode(engine.generate_ids(ids,passes=args.passes,limit=args.max_new)).strip()
            print("[MoteGPT V2.5]",printable(out) or "(пустой ответ)")
            return 0
        except UnicodeError:
            print("Не удалось прочитать локальный UTF-8 документ.")
        except OSError:
            print("Не удалось прочитать локальный документ или веса.")
        except ValueError as exc:
            print(f"Ошибка: {exc}")
        except RuntimeError:
            print("Не удалось запустить модель. Проверьте окружение и доступную память.")
        return 2

    if args.prompt is not None:return reply(args.prompt)
    print("MoteGPT V2.5 | /ctx текст | /file путь | /ctx сброс | Enter выход")
    while True:
        try:q=input("> ").strip()
        except EOFError:break
        if not q:break
        if q=="/ctx" or q.startswith("/ctx "):ctx=q[4:].strip();doc=None
        elif q.startswith("/file "):doc=Path(q[6:].strip().strip('"'));ctx=""
        else:reply(q)
    return 0

if __name__=="__main__":raise SystemExit(main())
