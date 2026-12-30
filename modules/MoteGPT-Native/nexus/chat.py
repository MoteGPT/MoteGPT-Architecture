"""Nexus local chat. An adapter is opt-in; untrained weights never replace Pilot20."""
import argparse
import sys
from contextlib import nullcontext
import torch
from tokenizers.decoders import DecodeStream
from .head import NexusHead, DecodeMemory, LEGACY_READER
from .chunks import intervals, segment_start, cache_capacity, FIRST, WINDOW, OVERLAP, MAX_MEMORY
from . import base as frozen
from . import peft as adapters
from . import nf4,answerability,tied_w8
from .inference import CompactRequest,RequestGuard
from .train import directory,load_state,adapter_info
from .engine import configure_cuda
from v2.incremental import RequestKV
from v25.architecture import Request25,Profile


def scrub(text):
    # Strip terminal C0/C1/DEL escapes, preserve natural Unicode spacing
    # (including NBSP) and legitimate joiners/emoji sequences.
    return "".join(c for c in text if c in "\n\t" or (ord(c)>=32 and not 127<=ord(c)<=159))


def pack(question, context, turns, limit, capacity=2048,copy_policy="all"):
    kept=[]
    ids=frozen.prompt(question,context)
    if len(ids)+limit>capacity:
        raise ValueError("Question/context exceeds current memory budget.")
    for q,a in reversed(turns):
        trial=[f"User: {q}\nMoteGPT: {a}"]+kept
        if copy_policy=="source":
            # Keep conversation outside the explicit source role.
            q2="Conversation:\n"+"\n\n".join(trial)+"\n\nCurrent question:\n"+question
            if len(q2)>16000:
                break
            next_ids=frozen.prompt(q2,context)
        else:
            c="\n\n".join(filter(None,[context,"Conversation:\n"+"\n\n".join(trial)]))
            if len(c)>24000:
                break
            next_ids=frozen.prompt(question,c)
        if len(next_ids)+limit>capacity:
            break
        ids,kept=next_ids,trial
    return ids


def validate_source_frame(ids):
    """Public source-copy entry point accepts only canonical explicit roles."""
    if len(ids)<5 or ids[0]!=30000 or tuple(ids[-2:])!=(7376,7374):
        raise ValueError("Invalid source-copy prompt framing")
    if ids[1]==30002:
        try: end=ids.index(7376,2)
        except ValueError as exc:raise ValueError("Missing source terminator") from exc
        if end<=2 or end+1>=len(ids)-2 or ids[end+1]!=7375 or any(t in (7374,7375,7376,30000,30001,30002) for t in ids[2:end]):
            raise ValueError("Source must be one explicit pre-user block")
        start=end+2
    elif ids[1]==7375:
        start=2
    else:
        raise ValueError("Invalid source/user role order")
    if start>=len(ids)-2 or any(t in (7374,7375,7376,30000,30001,30002) for t in ids[start:-2]):
        raise ValueError("Invalid question/assistant framing")


def validate_local_result(result,*,index=None,question=None,room=None,max_chunks=None):
    """Fail closed on corrupted receipt/context before model input or terminal.

    Structural validation is sufficient for safe display. With the actual
    selected index, verify every exact span against the startup documents and
    chunk identities, not merely a self-reported context hash.
    """
    import math
    import re
    from . import lexical_retrieval as lexical
    def sha64(x):return type(x) is str and re.fullmatch(r"[0-9a-f]{64}",x) is not None
    if type(result) is not lexical.Result or type(result.context) is not str or type(result.receipt) is not dict:
        raise ValueError("Invalid local retrieval result")
    source=result.context;r=result.receipt
    fields={"profile","unicode_data_version","expected_tokenizer_file_sha256","snapshot_id","snapshot_kind","status","query_sha256",
            "documents","chunks","ranked_matches","candidate_attempts","candidate_cap","max_chunks","token_budget","source_token_count",
            "max_chars","source_char_count","source_context_sha256","evidence"}
    if (set(r)!=fields or r["profile"]!=lexical.PROFILE or r["unicode_data_version"]!=lexical.UCD_VERSION or
        r["expected_tokenizer_file_sha256"]!=lexical.EXPECTED_TOKENIZER_FILE_SHA or not sha64(r["snapshot_id"]) or not sha64(r["query_sha256"]) or
        r["snapshot_kind"] not in ("explicit_file_snapshot","explicit_document_snapshot") or
        r["status"] not in ("selected","no_lexical_match","candidate_cap_reached","no_intact_span_fits_budget") or
        not lexical.integer(r["documents"],1,16) or not lexical.integer(r["chunks"],0,4096) or not lexical.integer(r["ranked_matches"],0,r["chunks"]) or
        not lexical.integer(r["candidate_cap"],1,256) or not lexical.integer(r["candidate_attempts"],0,min(r["candidate_cap"],r["ranked_matches"])) or
        not lexical.integer(r["max_chunks"],1,6) or not lexical.integer(r["token_budget"],0,8192) or
        not lexical.integer(r["source_token_count"],0,r["token_budget"]) or not lexical.integer(r["max_chars"],1,24000) or
        not lexical.integer(r["source_char_count"],0,r["max_chars"]) or r["source_char_count"]!=len(source) or not sha64(r["source_context_sha256"]) or
        type(r["evidence"]) is not list or len(r["evidence"])>r["max_chunks"] or len(r["evidence"])>r["candidate_attempts"] or
        bool(source)!=bool(r["evidence"]) or r["status"]!=("selected" if source else "no_lexical_match" if not r["ranked_matches"] else
                    "candidate_cap_reached" if r["token_budget"] and r["ranked_matches"]>r["candidate_cap"] else "no_intact_span_fits_budget")):
        raise ValueError("Malformed local retrieval summary")
    exact=frozen.TOKEN.encode(source).ids if source else []
    if (len(exact)!=r["source_token_count"] or any(i in lexical.SPECIAL for i in exact) or
        lexical.sha(source.encode("utf-8"))!=r["source_context_sha256"]):
        raise ValueError("Local receipt differs from exact canonical source tokens")
    docs=None;chunks=None
    if index is not None:
        if (type(index) is not lexical.LexicalIndex or index.tokenizer is not frozen.TOKEN or r["snapshot_id"]!=index.snapshot_id or
            r["query_sha256"]!=lexical.sha(question.encode("utf-8")) or r["token_budget"]!=room or r["max_chunks"]!=max_chunks or r["max_chars"]!=24000 or
            r["candidate_cap"]!=index.limits.max_candidates or r["documents"]!=len(index._docs) or r["chunks"]!=len(index._chunks) or
            r["snapshot_kind"]!=("explicit_file_snapshot" if index._source_files else "explicit_document_snapshot")):
            raise ValueError("Local receipt differs from selected snapshot/query/budget")
        # Same verified package, fixed startup docs. No path read/re-scan.
        docs={doc.doc_id:doc for doc in index._docs};chunks={chunk.chunk_id:chunk for chunk in index._chunks}
    rendered=[];seen=set();intervals={}
    row_fields={"citation_id","chunk_id","document_id","document_key","source_sha256","char_start","char_end","byte_start","byte_end","span_sha256",
                "raw_excerpt","rendered_excerpt","rendered_sha256","score","matched_terms"}
    for e in r["evidence"]:
        if type(e) is not dict or set(e)!=row_fields or any(not sha64(e[k]) for k in ("chunk_id","document_id","source_sha256","span_sha256","rendered_sha256")):
            raise ValueError("Malformed local evidence identity")
        a,b=e["char_start"],e["char_end"];u,v=e["byte_start"],e["byte_end"]
        raw=e["raw_excerpt"];label=e["citation_id"];cid=e["chunk_id"];did=e["document_id"]
        if (not lexical.valid_key(e["document_key"]) or type(label) is not str or label!="S"+cid[:20] or label in seen or
            not lexical.integer(a,0,512*1024-1) or not lexical.integer(b,a+1,512*1024) or
            not lexical.integer(u,0,512*1024-1) or not lexical.integer(v,u+1,512*1024) or type(raw) is not str or len(raw)!=b-a or
            len(raw)>1600 or type(e["rendered_excerpt"]) is not str or len(e["rendered_excerpt"])>24000 or
            type(e["score"]) is not float or not math.isfinite(e["score"]) or e["score"]<=0 or
            type(e["matched_terms"]) is not list or not 1<=len(e["matched_terms"])<=256 or
            any(type(x) is not str or not 1<=len(x)<=131 for x in e["matched_terms"]) or len(set(e["matched_terms"]))!=len(e["matched_terms"])):
            raise ValueError("Malformed local evidence span metadata")
        blob=raw.encode("utf-8");expected=f"[{label}] "+lexical.literal(raw)
        if (did!=lexical.key_digest(lexical.PROFILE,"doc",e["document_key"],e["source_sha256"]) or
            cid!=lexical.key_digest(lexical.PROFILE,"span",did,a,b,u,v,e["span_sha256"]) or
            len(blob)!=v-u or lexical.sha(blob)!=e["span_sha256"] or e["rendered_excerpt"]!=expected or
            lexical.sha(expected.encode("utf-8"))!=e["rendered_sha256"] or any(x<b and a<y for x,y in intervals.get(did,()))):
            raise ValueError("Local evidence span/rendered identity mismatch")
        if docs is not None:
            doc=docs.get(did);chunk=chunks.get(cid)
            if (doc is None or chunk is None or chunk.doc is not doc or (a,b,u,v)!=(chunk.char_start,chunk.char_end,chunk.byte_start,chunk.byte_end) or
                not lexical.verify_span(e,doc.key,doc.text) or
                tuple(e["matched_terms"])!=tuple(sorted(set(lexical.terms(question))&set(chunk.frequencies)))):
                raise ValueError("Local evidence does not belong to exact selected snapshot chunk")
        seen.add(label);intervals.setdefault(did,[]).append((a,b));rendered.append(expected)
    if source!=(lexical.HEADER+"\n".join(rendered) if rendered else ""):
        raise ValueError("Local receipt spans do not reconstruct the exact source block")
    return exact


def pack_local(question,turns,limit,capacity,index,*,token_budget=2048,max_chunks=6):
    """Retrieve from the explicitly selected fixed local snapshot for this turn.

    Source labels/provenance are not a claim that the response is supported.
    No file reads occur here; history is never queried or added to source.
    """
    from . import lexical_retrieval as lexical
    if (type(index) is not lexical.LexicalIndex or index.tokenizer is not frozen.TOKEN or
        type(capacity) is not int or not 1<=capacity<=MAX_MEMORY or type(limit) is not int or not 1<=limit<=256 or
        type(token_budget) is not int or not 1<=token_budget<=8192 or type(max_chunks) is not int or not 1<=max_chunks<=6):
        raise ValueError("Invalid local retrieval/canonical tokenizer/memory profile")
    if type(question) is not str or not 1<=len(question.strip())<=16000 or len(question)>16000:
        raise ValueError("Invalid bounded local retrieval question")
    bare=frozen.prompt(question,"")
    if len(bare)+limit>capacity:
        raise ValueError("Question exceeds current memory budget even without local evidence.")
    # The canonical source role adds two framing tokens; reserve the complete
    # response budget first. Retain the source ahead of optional old turns.
    room=max(0,min(token_budget,capacity-len(bare)-limit-2))
    result=index.retrieve(question,room,max_chunks=max_chunks,max_chars=24000)
    exact=validate_local_result(result,index=index,question=question,room=room,max_chunks=max_chunks)
    source=result.context
    ids=pack(question,source,turns,limit,capacity,"source")
    validate_source_frame(ids)
    if source:
        if ids[1]!=30002 or ids[2:2+len(exact)]!=exact or ids[2+len(exact)]!=7376:
            raise ValueError("Local evidence differs from canonical explicit source block")
    elif ids[1]!=7375:
        raise ValueError("Empty retrieval must not fabricate a source block")
    if len(ids)+limit>capacity:raise ValueError("Local evidence exceeds canonical memory budget")
    return ids,result


def report_local(result,*,detail=False,file=None,freshness="not-checked"):
    """Report retrieved source locations separately from model output."""
    from . import lexical_retrieval as lexical
    validate_local_result(result)
    lines=lexical.display_sources(result)
    receipt=result.receipt
    states={"not-checked":"not rechecked since startup", "matched":"last explicit check matched; not continuously monitored",
            "failed":"last explicit freshness check FAILED; using original startup snapshot, restart to refresh"}
    if type(freshness) is not str or freshness not in states:raise ValueError("Invalid local snapshot freshness state")
    print(f"Local retrieval: {receipt['status']} | {receipt['source_token_count']} source tokens | fixed snapshot {receipt['snapshot_id'][:12]} ({states[freshness]}). Retrieved excerpts, NOT verified response citations.",file=file,flush=True)
    for i,line in enumerate(lines):
        if detail:
            e=receipt["evidence"][i]
            line+=f" | UTF-8 bytes {e['byte_start']}:{e['byte_end']} | source SHA256 {e['source_sha256']} | span SHA256 {e['span_sha256']}"
        print("  "+line,file=file,flush=True)


def runtime_amp(device):
    return torch.autocast("cuda",dtype=torch.bfloat16) if device.type=="cuda" else nullcontext()


def generate(base,head,ids,limit,*,force_chunked=False,window=WINDOW,overlap=OVERLAP,
             ring_cache=True,memory_dtype=torch.float32,decode_profile="reference",
             nf4_profile="reference",nf4_tile_rows=128,nf4_cache_mib=0,status_callback=None,tempo_side=None):
    # No AMP/inference/runtime context spans a yield: callers may interleave
    # generators on a thread. Every model operation explicitly re-enters.
    guard=RequestGuard(base,head)
    if status_callback is not None and (not callable(status_callback) or head is None or head.answerability is None or head.copy_policy!="source"):
        raise ValueError("Source diagnostic requires a status-trained adapter and callback")
    if decode_profile not in ("reference","compact") or (decode_profile=="compact" and (head is None or not ring_cache)):
        raise ValueError("Compact decode requires an adapter and local ring")
    if nf4_profile not in ("reference","tiled") or type(nf4_cache_mib) is not int or not 0<=nf4_cache_mib<=256 or (nf4_profile=="reference" and nf4_cache_mib!=0):
        raise ValueError("Invalid NF4 inference profile/cache")
    # Validate public input before allocating any device tensor.
    if type(ids) not in (list,tuple) or not 1<=len(ids)<=MAX_MEMORY or type(limit) is not int or not 1<=limit<=256:
        raise ValueError("Invalid input ids/limit")
    vocab=base.base.embed.num_embeddings
    if any(type(t) is not int or not 0<=t<vocab for t in ids):
        raise ValueError("Invalid input token ID")
    device=base.base.embed.weight.device
    if head is not None:
        if head.cfg.vocab!=vocab or any(p.device!=device or p.dtype!=torch.float32 for p in head.parameters()):
            raise ValueError("Nexus head/model vocabulary, device or FP32 profile mismatch")
        if head.copy_policy=="source":
            validate_source_frame(ids)
    factory=DecodeMemory
    if tempo_side is not None:
        from functools import partial
        from .tempo_trace import TempoMemory,side_stamp
        stamp=side_stamp(tempo_side,head,device,first=True)
        factory=partial(TempoMemory,side=tempo_side)
    def verify():
        guard.verify()
        if tempo_side is not None and side_stamp(tempo_side,head,device)!=stamp:
            raise ValueError("TempoTrace changed during request")
    capacity=len(ids)+limit
    first=window if force_chunked else FIRST
    if head is None and (capacity>FIRST or force_chunked):
        raise ValueError("Extended memory requires a Nexus adapter.")
    if capacity>MAX_MEMORY or (head is not None and capacity>head.cfg.context):
        raise ValueError("Memory capacity exceeded.")
    compact=decode_profile=="compact"
    runtime=None
    if nf4_profile=="tiled":
        runtime=nf4.RequestRuntime(base,tile_rows=nf4_tile_rows,cache_bytes=nf4_cache_mib*nf4.MIB,
                                   expected_dtype=torch.bfloat16 if device.type=="cuda" else torch.float32)
    bank=None
    def cache_at(capacity):
        if head is not None and ring_cache:
            cls=CompactRequest if compact else Request25
            return cls(base,2,capacity,Profile.portable(),None)
        return RequestKV(base,2,capacity)
    observed=list(ids)
    stream=DecodeStream(skip_special_tokens=True)
    current_start=0
    try:
        with torch.inference_mode(),runtime_amp(device),nf4.use_runtime(runtime):
            token=torch.tensor([ids],dtype=torch.long,device=device)
            if head is not None:
                # Fixed positional geometry: identical prefixes never depend
                # on generation limit or future teacher-forced suffix.
                for lo,start,hi in intervals(len(ids),window,overlap,first):
                    verify()
                    cache=cache_at(cache_capacity(start,window,overlap,first))
                    h=cache.step(token[:,lo:hi])[0,start-lo:]
                    with torch.autocast(device.type,enabled=False):
                        if bank is None:
                            bank=factory(head,h,token[0,start:hi],capacity,memory_dtype,compact=compact)
                        else:
                            bank.append_chunk(h,token[0,start:hi])
                    current_start=start
                h=h[-1:].clone()
            else:
                verify()
                cache=cache_at(capacity)
                h=cache.step(token)[0]
            report=None
            if status_callback is not None and ids[1]==30002:
                with torch.autocast(device.type,enabled=False):
                    probabilities=bank.source_status().float().softmax(-1)[0].cpu().tolist()
                report=dict(zip(answerability.CLASSES,probabilities)) if all(torch.isfinite(torch.tensor(probabilities))) else {"error":"non-finite diagnostic"}
        # Do not keep inference/AMP context active in arbitrary caller code.
        # Diagnostic output never participates in decode, even if confident.
        if status_callback is not None:status_callback(report)
        for i in range(limit):
            verify()
            with torch.inference_mode(),runtime_amp(device),nf4.use_runtime(runtime):
                if i:
                    n=token.item()
                    observed.append(n)
                    pos=len(observed)-1
                    start=segment_start(pos,window,first) if head is not None else 0
                    if start!=current_start:
                        cache=cache_at(cache_capacity(start,window,overlap,first))
                        prefix=torch.tensor([observed[start-overlap:]],device=device,dtype=torch.long)
                        h=cache.step(prefix)[0,-1:]
                        current_start=start
                    else:
                        h=cache.step(token)[0]
                if head is None:
                    # Exact legacy Pilot20 fallback.
                    token=base.head(h[-1:]).argmax(-1).view(1,1)
                else:
                    with torch.autocast(device.type,enabled=False):
                        if bank is None:
                            bank=factory(head,h.float(),token[0],capacity,memory_dtype,compact=compact)
                        elif i:
                            bank.append(h.float(),token.item())
                        token=bank.next_token(lambda z:frozen.project(base,z),forbidden=(7374,7375,30000,30002)).view(1,1)
                n=token.item()
            if n in (7376,30001):
                break
            piece=stream.step(frozen.TOKEN,n)
            if piece:
                yield scrub(piece)
    finally:
        if runtime is not None:
            runtime.clear()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter",help="Name of trained head/LoRA/QLoRA run; profile auto loaded. Omit for pinned Pilot20 fallback.")
    p.add_argument("--merge-peft",action="store_true",help="Optional ephemeral dense merge of attached LoRA/NF4 for repeated decoding; uses more memory, no weight file writes")
    p.add_argument("--refine-steps",type=int,choices=(0,1,2),help="Optional lower inference budget; fixed-depth checkpoints may not be trained at lower depth")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--limit",type=int,default=96)
    p.add_argument("--prompt",help="Single-turn noninteractive chat")
    p.add_argument("--context",default="")
    p.add_argument("--local-root",help="Explicit ordinary local root for selected UTF-8 source files; no directory scan")
    p.add_argument("--local-file",action="append",default=[],metavar="RELATIVE/PATH",help="Explicit source file under --local-root, repeat as needed; use '/' components")
    p.add_argument("--retrieve-tokens",type=int,help="Local retrieval source token cap 1..8192, default 2048; exact context/answer reserve also applied")
    p.add_argument("--retrieve-chunks",type=int,help="Local retrieval max intact excerpts 1..6, default 6")
    p.add_argument("--diagnose-source",action="store_true",help="Print uncalibrated source-status probabilities; never controls generation")
    p.add_argument("--memory-dtype",choices=("auto","fp32","bf16"),default="auto")
    p.add_argument("--decode-profile",choices=("reference","compact"),default="reference",help="Opt-in grouped single-token ring and compact associative prefill, no repeated KV heads")
    p.add_argument("--portable-nf4",action="store_true",help="Require verified standalone packed NF4 archive, avoid materializing dense originals")
    p.add_argument("--portable-archive",help="Explicit derived NF4 deployment archive from a checked original export; not auto-discovered")
    p.add_argument("--portable-sha",help="Independently observed exact archive SHA256 from checked export")
    p.add_argument("--portable-residual-id",help="Independently observed residual SHA identity from checked export; must match selected adapter")
    p.add_argument("--nf4-profile",choices=("reference","tiled"),default="reference",help="Opt-in tiled exact-value NF4 inference; QLoRA adapter only")
    p.add_argument("--nf4-tile-rows",type=int,choices=(64,128,256,512),default=128)
    p.add_argument("--nf4-cache-mib",type=int,default=0,help="Request-local pinned dense NF4 cache cap 0..256 MiB; tiled only")
    p.add_argument("--w8-vocab",action="store_true",help="Opt-in deployment-only tied int8 vocabulary; verified original source required; no speed/quality claim")
    p.add_argument("--w8-tile-rows",type=int,choices=tied_w8.TILES,default=256)
    p.add_argument("--w8-cache",action="store_true",help="Optional separate canonical W8 cache, reverified against original source on every load")
    p.add_argument("--reference-cache",action="store_true",help="Disable the two-window local KV ring for the adapter")
    p.add_argument("--vram-budget-mib",type=int,default=6144,help="Local CUDA allocator limit")
    p.add_argument("--smoke",action="store_true",help="Load exact base and run one token (no benchmark)")
    a=p.parse_args()
    derived_requested=a.portable_archive is not None or a.portable_sha is not None or a.portable_residual_id is not None
    if derived_requested:
        from . import portable
        if (not a.adapter or not a.portable_archive or not portable._sha64(a.portable_sha) or not portable._sha64(a.portable_residual_id) or
            a.portable_nf4 or a.merge_peft or a.w8_vocab or a.smoke):
            p.error("Explicit derived deployment requires selected QLoRA adapter, archive path, independent SHA/residual ID, intact unmerged inference; not old portable/W8/smoke")
    local_requested=a.local_root is not None or bool(a.local_file) or a.retrieve_tokens is not None or a.retrieve_chunks is not None
    if local_requested and (not a.local_root or not a.local_file or not a.adapter or a.context or a.smoke or
        (a.retrieve_tokens is not None and not 1<=a.retrieve_tokens<=8192) or
        (a.retrieve_chunks is not None and not 1<=a.retrieve_chunks<=6)):
        p.error("Local retrieval requires an explicit --local-root and --local-file list, a source-copy adapter, no --context/--smoke, and bounded retrieval options")
    retrieval_tokens=2048 if a.retrieve_tokens is None else a.retrieve_tokens
    retrieval_chunks=6 if a.retrieve_chunks is None else a.retrieve_chunks
    if not 1<=a.threads<=8 or not 1<=a.limit<=256 or (a.device=="cuda" and not torch.cuda.is_available()):
        p.error("Invalid chat configuration")
    if a.smoke and (a.adapter or a.device!="cpu"):
        p.error("Smoke uses the CPU and no trained adapter")
    if (a.w8_vocab and (not a.adapter or a.merge_peft or a.smoke)) or (not a.w8_vocab and (a.w8_cache or a.w8_tile_rows!=256)):
        p.error("W8 tied vocabulary requires an explicit unmerged adapter; tile/cache options are W8-only")
    if a.diagnose_source and not a.adapter:p.error("Source diagnostic requires a status-trained adapter")
    if a.refine_steps is not None and not a.adapter:
        p.error("--refine-steps requires an adapter")
    if a.decode_profile=="compact" and (not a.adapter or a.reference_cache):
        p.error("Compact decode requires a Nexus adapter and its local ring")
    if a.portable_nf4 and (not a.adapter or a.merge_peft):
        p.error("--portable-nf4 requires an unmerged QLoRA adapter")
    if not 0<=a.nf4_cache_mib<=256 or (a.nf4_profile=="reference" and a.nf4_cache_mib) or (a.nf4_profile=="tiled" and (not a.adapter or a.merge_peft)):
        p.error("NF4 tiled runtime requires an unmerged QLoRA adapter; cache is tiled-only")
    torch.set_num_threads(a.threads)
    dtype=(torch.bfloat16 if a.device=="cuda" and torch.cuda.is_bf16_supported() else torch.float32) if a.memory_dtype=="auto" else (torch.bfloat16 if a.memory_dtype=="bf16" else torch.float32)
    if a.device=="cuda":
        configure_cuda(a.vram_budget_mib)
    head=None
    local_index=None
    if a.adapter:
        path=directory(a.adapter)
        info=adapter_info(path)
        spec=adapters.Spec(**info["training"].get("peft",{}))
        quant_id=info["training"].get("quantized")
        if (a.nf4_profile=="tiled" or a.portable_nf4 or derived_requested) and spec.mode!="qlora":
            p.error("Tiled/portable NF4 inference needs a QLoRA checkpoint")
        if a.merge_peft and spec.mode=="head":
            p.error("--merge-peft requires a PEFT checkpoint")
        if derived_requested and (quant_id!=adapters.CANONICAL_NF4_ID or info["training"].get("residual")!=a.portable_residual_id):
            p.error("Selected adapter quantized/residual lineage differs from independently trusted derived export")
        if local_requested:
            if info["training"].get("copy_policy","all")!="source":
                p.error("Local retrieval requires a checked explicit-source copy adapter; legacy/all-copy adapters are not used")
            from .lexical_retrieval import LexicalIndex
            try:
                local_index=LexicalIndex.from_files(a.local_root,a.local_file,tokenizer=frozen.TOKEN)
            except (OSError,ValueError) as exc:
                p.error(f"Cannot build explicit local source snapshot: {scrub(str(exc))}")
            print(f"Local lexical retrieval (opt-in): {len(local_index.document_hashes)} explicitly selected files | fixed snapshot {local_index.snapshot_id[:12]} | no scan, network, persistent index or automatic refresh.",file=sys.stderr,flush=True)
        if derived_requested:
            model=portable.load_explicit(spec,a.portable_archive,a.portable_sha,a.portable_residual_id)
            portable.prepare_device(model,a.device)
            print("Explicit independently checked derived NF4 source; intact inference-only runtime, dense originals not loaded.",flush=True)
        else:
            model=frozen.load_for(spec,"cpu" if a.w8_vocab else a.device,persist_quant=False,training=False,portable_only=a.portable_nf4,**({"w8_source":True} if a.w8_vocab else {}))
        if adapters.metadata(model)[1]!=quant_id:
            raise ValueError("NF4 content mismatch")
        status_enabled=bool(info["training"].get("answerability_supervision"))
        if a.diagnose_source and not status_enabled:p.error("Selected adapter has no status diagnostic")
        head=NexusHead(copy_policy=info["training"].get("copy_policy","all"),refine_steps=info["training"].get("refine_steps",2),answerability=status_enabled,reader_policy=info["training"].get("reader_policy",LEGACY_READER)).to(a.device).eval()
        if not a.w8_vocab:frozen.prepare_projection(model)
        step,_=load_state(path,head,base_model=model,**({"w8_ready":True} if a.w8_vocab else {}))
        if a.refine_steps is not None:
            if derived_requested:portable.select_depth(model,head,a.refine_steps)
            else:head.set_refine_steps(a.refine_steps)
            if a.refine_steps<head.refine_limit and info["training"].get("refine_schedule","fixed")=="fixed":
                print("Warning: lower runtime depth was not trained in this fixed-depth run.",flush=True)
        if a.w8_vocab:
            model=tied_w8.prepare(model,head,a.device,tile_rows=a.w8_tile_rows,persist=a.w8_cache)
            print(f"Tied W8 experimental deployment: {model.base.embed.storage_bytes/2**20:.2f} MiB across one int8+FP32-scale storage; original source verified; no speed/quality claim.",flush=True)
        if a.merge_peft and spec.mode!="head":
            adapters.merge_for_inference(model)
        print(f"MoteGPT Nexus | {spec.mode} experimental adapter {a.adapter} step {step} | refine {head.refine_steps}/{head.refine_limit}"+(" | ephemeral merged runtime" if a.merge_peft and spec.mode!="head" else ""),flush=True)
        if a.portable_nf4:print("Verified portable NF4 source; dense Pilot20 source not loaded.",flush=True)
        if a.decode_profile=="compact":print("Compact decode (opt-in; kernel rounding may differ).",flush=True)
        if a.nf4_profile=="tiled":
            packed=[m for m in model.modules() if isinstance(m,nf4.NF4Linear)]
            bound=max(nf4.tiled_workspace_bound(m,a.nf4_tile_rows) for m in packed)
            print(f"NF4 tiled rows={a.nf4_tile_rows} | per-tile dequant tensor bound {bound/nf4.MIB:.2f} MiB | request dense cache <= {a.nf4_cache_mib} MiB (not total RAM/VRAM).",flush=True)
    else:
        if a.merge_peft:
            p.error("--merge-peft needs an adapter")
        model=frozen.load(a.device)
        print("MoteGPT Nexus | Pilot20 fallback (no trained Nexus adapter selected)",flush=True)
    if a.smoke:
        # Exercise the actual incremental entry point, including fresh adapter memory code.
        seq=pack("Hi","",[],1)
        list(generate(model,None,seq,1))
        fresh=NexusHead().eval()
        list(generate(model,fresh,seq,1))
        seq=pack("Please say hello","This is a local context.",[],2)
        list(generate(model,fresh,seq,2,force_chunked=True,window=8,overlap=4))
        print("PASS: actual CPU generation path, frozen fallback and fresh experimental head.",flush=True)
        return
    turns=[]
    context=a.context
    last_local_result=None
    source_freshness="not-checked"
    def answer(q):
        nonlocal last_local_result
        if local_index is not None:
            last_local_result=None
            ids,last_local_result=pack_local(q,turns,a.limit,min(MAX_MEMORY,head.cfg.context),local_index,
                                             token_budget=retrieval_tokens,max_chunks=retrieval_chunks)
            report_local(last_local_result,file=sys.stderr,freshness=source_freshness)
        else:
            ids=pack(q,context,turns,a.limit,MAX_MEMORY if head is not None else 2048,head.copy_policy if head is not None else "all")
        parts=[]
        print("MoteGPT> ",end="",flush=True)
        def diagnostic(report):
            value="not applicable (no explicit source)" if report is None else ("unavailable ("+report["error"]+")" if "error" in report else ", ".join(f"{name}={mass:.3f}" for name,mass in report.items()))
            print("Source diagnostic (uncalibrated): "+value,file=sys.stderr,flush=True)
        for part in generate(model,head,ids,a.limit,ring_cache=not a.reference_cache,memory_dtype=dtype,
                             decode_profile=a.decode_profile,nf4_profile=a.nf4_profile,nf4_tile_rows=a.nf4_tile_rows,nf4_cache_mib=a.nf4_cache_mib,status_callback=diagnostic if a.diagnose_source else None):
            print(part,end="",flush=True)
            parts.append(part)
        print()
        response="".join(parts)
        if response.strip():
            turns.append((q,response))
            del turns[:-16]
    if a.prompt is not None:
        answer(a.prompt)
        return
    print("/new  /ctx TEXT  /status  /quit"+("  /sources  /verify-sources" if local_index is not None else ""))
    while True:
        try:
            q=input("You> ").strip()
        except (EOFError,KeyboardInterrupt):
            break
        if not q:
            continue
        if q=="/quit":
            break
        if q=="/new":
            turns.clear()
            context=""
            last_local_result=None
            print("Conversation reset."+(" Explicit startup source snapshot retained." if local_index is not None else ""))
        elif q=="/status":
            print(f"{len(turns)} remembered turns | {a.device} | limit {a.limit} | local, no transcript writes"+
                  (f" | {len(local_index.document_hashes)} selected source files (fixed snapshot, last check {source_freshness})" if local_index is not None else ""))
        elif local_index is not None and q=="/sources":
            if last_local_result is None:print("No retrieval turn yet in this conversation."+(" Last explicit freshness check failed; original snapshot retained." if source_freshness=="failed" else ""))
            else:report_local(last_local_result,detail=True,freshness=source_freshness)
        elif local_index is not None and q=="/verify-sources":
            try:
                local_index.verify_files(a.local_root,a.local_file)
                source_freshness="matched"
                print("Explicit selected files matched startup SHA256 at this check; not continuously monitored.")
            except (ValueError,OSError) as exc:
                source_freshness="failed"
                print("Selected snapshot freshness check failed; restart with explicit files to refresh. Existing snapshot unchanged:",scrub(str(exc)))
        elif q=="/ctx" or q.startswith("/ctx "):
            if local_index is not None:
                print("Manual context is disabled for this explicit retrieval session. Restart without --local-root/--local-file to use /ctx.")
            else:
                context=q[4:].strip()
                print("Context set." if context else "Context cleared.")
        else:
            try: answer(q)
            except ValueError as exc: print("Error:",exc)


if __name__=="__main__":
    main()
