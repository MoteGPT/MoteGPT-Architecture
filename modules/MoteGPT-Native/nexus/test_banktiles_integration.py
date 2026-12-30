"""QA ONLY: actual N28 CLI with synthetic sources and fixture-marked snapshots.

No real corpus, weights, CUDA or benchmark. Uses actual core driver, sampler,
optimizer, storage and telemetry; all generated runs live in temporary scratch.
"""
from pathlib import Path
from contextlib import ExitStack,redirect_stdout,redirect_stderr
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import argparse,io,json,os,subprocess,sys,tempfile,math
import torch
from nexus import train,fixture,engine,preflight as p,curriculum,telemetry,status
from nexus.head import Config,NexusHead
from nexus.test_stripe_integration import rowset,assert_same,invoke as legacy_invoke,FAKE_SHA

BANK="banktiles-cpu-fp32-v1"
ONE=([30000,30002,4,7376,7375,9,7376,7374,20,7376,30001],8)
MANY=([30000,30002,4,5,6,7376,7375,9,7376,7374,20,7376,30001],10)
NO_SOURCE=([30000,7375,4,5,6,7376,7374,20,7376,30001],7)

def bank_invoke(home,run,mode="head",*,backend=BANK,tile=5,ambiguity="dense-fallback",steps=1,resume=False,smoke=False,
                grounded=False,forced=None,rows_kind=None,sequence=None,stop_second=False,backward_refuse=False,observe=False,
                extra=(),expect_error=None,expect_loaded=False):
    from nexus import bank_tiles as bt
    assert "DO_NOT_USE" in str(home) and home.is_dir()
    original={key:getattr(train,key) for key in ("save_state","read_checkpoint","load_state","adapter_info")}
    manifest=curriculum.manifest;open_session=telemetry.open_session
    seen=[];logical=[0];vjp=[False,0,0];frozen_params=[]
    def load(spec,device,**opts):
        assert device=="cpu" and opts["training"] and not opts["stop"]()
        net=fixture.Tiny().requires_grad_(False)
        if spec.mode=="qlora":
            packed=fixture.peft.make_cache(net)
            fixture.peft.attach(net,spec,packed_state=packed,expected_content_id=fixture.peft.content_id(packed))
        else:fixture.peft.attach(net,spec)
        fixture.peft.training(net,True)
        seen.append(net);frozen_params.append(fixture.frozen_copy(net))
        return net
    def make_head(**kw):
        h=NexusHead(Config(width=24,heads=2,head_dim=8),**kw)
        if forced:
            with torch.no_grad():
                h.output.weight.normal_(0,.02);h.copy_gate.weight.normal_(0,.02)
                h.query.weight.zero_();h.update[-1].weight.zero_();h.update[-1].bias.zero_();h.hop.zero_()
                if forced=="tie":h.match.fill_(-100.)
                elif forced=="conditioning":
                    h.query.weight[:,0]=10000.;h.key.weight.zero_();h.key.weight[:,0]=10000.
                else:raise AssertionError(forced)
        return h
    def data(*_,**__):
        if rows_kind is None:return rowset()
        row={"one":ONE,"many":MANY,"no-source":NO_SOURCE}[rows_kind]
        return [{"ids":list(row[0]),"resp_start":row[1]} for _ in range(12)],FAKE_SHA
    def save(path,head,opt,config,step,targets,**kw):
        assert path.is_relative_to(home)
        return original["save_state"](path,head,opt,dict(config,fixture=True),step,targets,**kw)
    def adapter_info(path):return original["read_checkpoint"](path,allow_fixture=True)[0]
    def fixture_read(path,allow_fixture=False):return original["read_checkpoint"](path,allow_fixture=True)
    def load_state(path,head,**kw):
        if kw.get("configuration") is not None:kw["configuration"]=dict(kw["configuration"],fixture=True)
        return original["load_state"](path,head,allow_fixture=True,**kw)
    def marked_manifest(*args,**kw):
        kw["fixture"]=True;return manifest(*args,**kw)
    def marked_session(path,config,*a,**kw):
        return open_session(path,dict(config,fixture=True),*a,**kw)
    args=["nexus.train","--run",run,"--device","cpu","--context","256","--threads","1","--mode",mode,
          "--copy-policy","source","--reader-policy","source-first-v1","--backbone-mode","grouped",
          "--batch","1","--microbatch","1","--query-chunk","8","--token-budget","256","--max-steps",str(steps),
          "--seed","614","--hidden-cache-mib","0","--activation-checkpoint"]
    if backend==BANK:args+=["--train-backend",BANK,"--bank-tile",str(tile),"--bank-ambiguity",ambiguity]
    elif backend==p.STRIPE_BACKEND:args+=["--train-backend",p.STRIPE_BACKEND,"--stripe-tile","512"]
    elif backend==p.DENSE_BACKEND:args+=["--train-backend",p.DENSE_BACKEND]
    elif backend is not None:raise AssertionError("Unexpected test backend")
    if mode!="head":args+=["--lora-rank","4","--lora-alpha","8","--lora-dropout",".1"]
    if grounded:args+=["--curriculum","grounded-v4","--refine-schedule","mixed-v1"]
    if resume:args+=["--resume"]
    if smoke:args+=["--smoke","--smoke-stop-run",run]
    if observe:args+=["--telemetry"]
    args+=list(extra)
    stop_path=home/"runs"/run/"STOP"
    error=False
    with ExitStack() as stack:
        for ctx in (patch.object(sys,"argv",args),patch.object(train,"HOME",home),patch.object(train,"TRAIN",home/"DO_NOT_USE_DATA"),
            patch.object(train.frozen,"TRAIN_SHA",FAKE_SHA),patch.object(train.frozen,"load_for",side_effect=load),
            patch.object(train,"NexusHead",side_effect=make_head),patch.object(train,"prepared",side_effect=data),
            patch.object(train,"save_state",side_effect=save),patch.object(train,"adapter_info",side_effect=adapter_info),
            patch.object(train,"read_checkpoint",side_effect=fixture_read),patch.object(train,"load_state",side_effect=load_state),
            patch.object(curriculum,"manifest",side_effect=marked_manifest),patch.object(telemetry,"open_session",side_effect=marked_session)):
            stack.enter_context(ctx)
        if sequence is not None:stack.enter_context(patch.object(train,"batch_rows",side_effect=lambda source,step,*a:[[sequence[step-1][0],sequence[step-1][1]]]))
        if stop_second or backward_refuse:
            orig_step=engine.optimize_step;orig_poll=engine.check_stop;orig_vjp=bt._BankTiles._vjp
            def step(*args,**kw):
                logical[0]+=1
                return orig_step(*args,**kw)
            def in_vjp(*args,**kw):
                vjp[0]=True
                if logical[0]==2 and backward_refuse:raise bt.NonfiniteBankVJP("QA nonfinite backward refusal (kernel tested separately)")
                if logical[0]==2:vjp[2]=math.ceil(args[2].size(1)/args[0].t)+2
                try:return orig_vjp(*args,**kw)
                finally:vjp[0]=False
            def poll(stop):
                if vjp[0] and logical[0]==2:
                    vjp[1]+=1
                    if stop_second and vjp[1]==vjp[2]:stop_path.write_text("QA stop after partial bank VJP")
                return orig_poll(stop)
            stack.enter_context(patch.object(engine,"optimize_step",side_effect=step))
            stack.enter_context(patch.object(engine,"check_stop",side_effect=poll))
            stack.enter_context(patch.object(bt._BankTiles,"_vjp",side_effect=in_vjp))
        if forced and backend in (None,p.DENSE_BACKEND):pass
        with redirect_stdout(io.StringIO()) as out,redirect_stderr(io.StringIO()) as err:
            try:train.main()
            except SystemExit as exc:
                assert expect_error is not None and exc.code==2,(err.getvalue(),expect_error)
                assert expect_error in err.getvalue(),err.getvalue()
                if not expect_loaded:assert not seen,"Unexpected asset load before refusal"
                error=True
            else:assert expect_error is None,"Expected fail-closed CLI"
    if error and not expect_loaded:return {"error":err.getvalue()}
    assert len(seen)==1
    for net,before in zip(seen,frozen_params):
        for k,v in before.items():assert torch.equal(v,net.state_dict()[k]),k
    if smoke:
        assert not error and "PASS: Pilot20 source weights frozen" in out.getvalue()
        assert "BankTiles smoke dispatch" in out.getvalue()
        assert not (home/"runs"/run).exists()
        return {"smoke":"PASS"}
    if stop_second:
        assert logical[0]==2 and vjp[1]==vjp[2] and stop_path.exists()
        assert "no partial update saved" in out.getvalue()
    path=home/"runs"/run
    ck=None
    if (path/"latest.json").is_file():
        ck=original["read_checkpoint"](path,allow_fixture=True)[1]
        assert ck["training"]["fixture"] and ck["training"]["dataset"]==FAKE_SHA
        try:original["read_checkpoint"](path)
        except ValueError as exc:assert "QA fixture" in str(exc)
        else:raise AssertionError("Fixture escaped production read gate")
    events=None
    if observe:
        files=sorted(path.glob("telemetry-*.jsonl"),key=lambda x:x.stat().st_mtime_ns)
        assert files,"Telemetry failed to produce header"
        events=telemetry.read_session(files[-1],run=run)
        assert events["header"]["profile"]["fixture"]
        observed=status.report(home.parent,run,(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),session_id=events["header"]["session_id"])
        assert observed["state"]=="TERMINAL_EVENT_OBSERVED",observed
        if backend==BANK:assert observed["session"]["bank_dispatch"]["committed_step_dispatch"]==events["last"]["bank_usage"]
    return dict(ck=ck,events=events,out=out.getvalue(),error=err.getvalue() if error else None)

def without_backend(ck):
    value=dict(ck);value["training"]=dict(ck["training"])
    value["training"].pop("training_backend",None)
    return value

def plan_checks():
    from nexus.test_preflight import Fixture,write,fake_resources
    with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_bank_preflight_") as name:
        f=Fixture(Path(name).resolve())
        for rel,want in p.BANK_SOURCE_PINS.items():
            raw=(p.ROOT/rel).read_bytes();assert p.hashlib.sha256(raw).hexdigest()==want;write(f.root,rel,raw)
            if rel.startswith("nexus/"):f.manifest["files"][rel]={"before":None,"after":want}
        write(f.root,"trusted_patch.json",f.manifest);f.manifest_sha=p.hashlib.sha256(f.manifest_path.read_bytes()).hexdigest()
        def cpu(root,device,vram):
            out=fake_resources(root,device,vram);out["torch"]=torch.__version__;out["bank_cpu_runtime"]=p.bank_runtime_identity(torch);return out
        before=f.state()
        report=f.report(device="cpu",train_backend=BANK,bank_tile=64,bank_ambiguity="dense-fallback",resource_probe=cpu)
        assert report["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY",report["mode_matrix"]["head"]
        assert f.state()==before
        assert report["checks"]["run"]["training_backend"]==p.bank_profile(64,"dense-fallback",str(torch.__version__),3,p.bank_runtime_identity(torch))
        for flagset in ("smoke_args","pilot_args_after_successful_smoke"):
            cmd=report["commands"][flagset]
            assert cmd[cmd.index("--bank-tile")+1]=="64" and cmd[cmd.index("--bank-ambiguity")+1]=="dense-fallback" and cmd[cmd.index("--train-backend")+1]==BANK
        for kwargs in ({"device":"cuda"},{"objectives":"full"},{"stripe_tile":64},{"bank_tile":0},{"train_backend":p.STRIPE_BACKEND,"bank_tile":64},{"train_backend":None,"bank_ambiguity":"dense-fallback"}):
            opts=dict(device="cpu",train_backend=BANK,resource_probe=cpu);opts.update(kwargs)
            bad=f.report(**opts);assert bad["selected_state"]=="BLOCKED" and bad["commands"]["smoke_args"] is None
        file,receipt=f.checkpoint("bank_resume")
        receipt["training"]["head_precision"]="fp32";receipt["training"]["training_backend"]=p.bank_profile(64,"reject",str(torch.__version__),2,p.bank_runtime_identity(torch))
        file.write_text(json.dumps(receipt))
        resume=f.report(device="cpu",run="bank_resume",resume=True,resource_probe=cpu)
        assert resume["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY",resume["mode_matrix"]["head"]
        for flagset in ("smoke_args","pilot_args_after_successful_smoke"):
            cmd=resume["commands"][flagset]
            assert cmd[cmd.index("--threads")+1]=="2" and cmd[cmd.index("--bank-tile")+1]=="64" and cmd[cmd.index("--bank-ambiguity")+1]=="reject"
        refused=f.report(device="cpu",run="bank_resume",resume=True,resource_probe=cpu,bank_ambiguity="dense-fallback")
        assert refused["selected_state"]=="BLOCKED"
        def changed_cpu(root,device,vram):
            out=cpu(root,device,vram);out["bank_cpu_runtime"]=dict(out["bank_cpu_runtime"],mkldnn_enabled=not out["bank_cpu_runtime"]["mkldnn_enabled"]);return out
        refused=f.report(device="cpu",run="bank_resume",resume=True,resource_probe=changed_cpu)
        assert refused["selected_state"]=="BLOCKED" and refused["commands"]["smoke_args"] is None
        bad={**receipt["training"]["training_backend"],"source_dependencies_sha256":"0"*64}
        for config in (dict(receipt["training"],training_backend=bad),dict(receipt["training"],teacher_retention={}),
                       dict(receipt["training"],training_backend={**receipt["training"]["training_backend"],"score_error_budget":.01})):
            try:p.training_backend_contract(config)
            except ValueError:pass
            else:raise AssertionError("Malformed BankTiles backend accepted")
        # No orphan guard observations in a successful committed receipt.
        profile=receipt["training"]["training_backend"]
        for key in ("conditioning_rows","ambiguous_rows"):
            invalid=telemetry.zero_bank_usage();invalid[key]=1
            try:telemetry.bank_usage_contract(invalid,profile,committed=True)
            except ValueError:pass
            else:raise AssertionError("Orphan successful guard observation accepted")
            telemetry.bank_usage_contract(invalid,profile,committed=False)
    return "fresh/blocked+exact resume/telemetry contracts"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,help="Exact N26-R2 parent")
    parser.add_argument("--old-worker",type=Path)
    a=parser.parse_args()
    if a.old_worker is not None:
        for striped in (False,True):
            tag="stripe" if striped else "dense"
            legacy_invoke(a.old_worker,"old_"+tag+"_one",stripe=striped,steps=1,grounded=True)
            legacy_invoke(a.old_worker,"old_"+tag+"_two",stripe=striped,steps=2,grounded=True)
        return
    results=[]
    with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n28_cli_") as name:
        home=Path(name).resolve()/"nexus";home.mkdir()
        for mode in ("head","lora","qlora"):
            bank_invoke(home,"bank_smoke_"+mode,mode,smoke=True)
            full=bank_invoke(home,"bank_full_"+mode,mode,steps=2,grounded=True,observe=True)
            first=bank_invoke(home,"bank_resume_"+mode,mode,steps=1,grounded=True,observe=True)
            resumed=bank_invoke(home,"bank_resume_"+mode,mode,steps=2,resume=True,grounded=True,observe=True)
            assert_same(full["ck"],resumed["ck"]);assert resumed["ck"]["training"]["training_backend"]==p.bank_profile(5,"dense-fallback",str(torch.__version__),1,p.bank_runtime_identity(torch))
            assert resumed["events"]["last"]["session_steps"]==1 and resumed["events"]["last"]["bank_usage"]["tiled_calls"]+resumed["events"]["last"]["bank_usage"]["fallback_calls"]>0
            tie=bank_invoke(home,"fallback_"+mode,mode,forced="tie",rows_kind="many",observe=True)
            dense=bank_invoke(home,"dense_tie_"+mode,mode,backend=None,forced="tie",rows_kind="many")
            assert tie["events"]["last"]["bank_usage"]["fallback_calls"]>0 and tie["events"]["last"]["bank_usage"]["tiled_calls"]==0
            assert_same(without_backend(tie["ck"]),dense["ck"])
            stop=bank_invoke(home,"stop_"+mode,mode,steps=2,rows_kind="one",stop_second=True,observe=True)
            single=bank_invoke(home,"single_"+mode,mode,rows_kind="one")
            assert_same(stop["ck"],single["ck"])
            assert stop["events"]["last"]["step"]==1 and stop["events"]["last"]["bank_attempt"] is not None and stop["events"]["last"]["reason"]=="stop_file"
            results.append(dict(mode=mode,smoke="PASS",exact_resume_steps=resumed["ck"]["step"],targets=resumed["ck"]["targets"],
                                dense_fallback_exact=True,fallback_calls=tie["events"]["last"]["bank_usage"]["fallback_calls"],
                                STOP_saved_step=stop["ck"]["step"],STOP_attempt_separate=True))
        strict=bank_invoke(home,"strict_stop","lora",steps=2,forced="tie",sequence=[ONE,MANY],ambiguity="reject",observe=True,extra=("--refine-steps","0"),
                           expect_error="strict numerical guard refused",expect_loaded=True)
        safe=bank_invoke(home,"strict_single","lora",forced="tie",sequence=[ONE],ambiguity="reject",extra=("--refine-steps","0"))
        assert_same(strict["ck"],safe["ck"])
        assert strict["events"]["last"]["reason"]=="bank_guard_refused" and strict["events"]["last"]["bank_attempt"]["rejected_calls"]==1
        backward=bank_invoke(home,"nonfinite_backward",steps=2,rows_kind="one",backward_refuse=True,observe=True,
                             expect_error="nonfinite backward refused",expect_loaded=True)
        single=bank_invoke(home,"single_backward",rows_kind="one")
        assert_same(backward["ck"],single["ck"]);assert backward["events"]["last"]["reason"]=="bank_backward_refused"
        domain=bank_invoke(home,"domain_fallback",forced="conditioning",rows_kind="no-source",observe=True)
        dense=bank_invoke(home,"domain_dense",backend=None,forced="conditioning",rows_kind="no-source")
        assert domain["events"]["last"]["bank_usage"]["conditioning_rows"]>0 and domain["events"]["last"]["bank_usage"]["fallback_calls"]>0
        assert_same(without_backend(domain["ck"]),dense["ck"])
        results.append(dict(strict_guard_preserved_step=1,nonfinite_backward_preserved_step=1,conditioning_aggregate_dense_fallback_exact=True))
        # Invalid options and changed resume profile reject before asset load.
        for extra in (("--device","cuda"),("--head-precision","bf16"),("--teacher-kl",".03"),("--retrieval-aux",".03"),
                      ("--status-aux",".03"),("--counterfactual-aux",".03"),("--depth-kl",".03"),("--prepare-qlora",),
                      ("--bank-tile","0"),("--stripe-tile","512")):
            bank_invoke(home,"bad_flags",extra=extra,expect_error="BankTiles" if extra[0]!="--stripe-tile" else "combined backends")
        bank_invoke(home,"repeat_backend",extra=("--train-backend",p.STRIPE_BACKEND),expect_error="may be specified once")
        bank_invoke(home,"bad_dense_bank",backend=None,extra=("--bank-tile","4"),expect_error="require explicit BankTiles")
        bank_invoke(home,"bank_resume_head",resume=True,grounded=True,tile=7,expect_error="Resume training backend")
        bank_invoke(home,"bank_resume_head",resume=True,grounded=True,ambiguity="reject",expect_error="Resume training backend")
        bank_invoke(home,"bank_resume_head",resume=True,grounded=True,backend=p.STRIPE_BACKEND,expect_error="Resume training backend")
        bank_invoke(home,"bank_resume_head",resume=True,grounded=True,extra=("--threads","2"),expect_error="Resume training backend")
        runtime=p.bank_runtime_identity(torch)
        with patch.object(p,"bank_runtime_identity",return_value=dict(runtime,mkldnn_enabled=not runtime["mkldnn_enabled"])):
            bank_invoke(home,"bank_resume_head",resume=True,grounded=True,expect_error="Resume training backend")
        # No joint/known cross ancestry; fresh explicit ordinary dense↔Bank
        # warm start creates new optimizer; Bank-derived dense anchors stay
        # disallowed for Tempo or Stripe CE.
        bank_invoke(home,"implicit_bank_warm",backend=None,extra=("--warm-start","single_head"),expect_error="explicit target --train-backend")
        bank_invoke(home,"bank_to_stripe",backend=p.STRIPE_BACKEND,extra=("--warm-start","single_head"),expect_error="Direct StripeCE/BankTiles")
        warm_dense=bank_invoke(home,"warm_dense_from_bank",backend=p.DENSE_BACKEND,extra=("--warm-start","single_head"))["ck"]
        warm_bank=bank_invoke(home,"warm_bank_from_dense",extra=("--warm-start","dense_tie_head"))["ck"]
        assert warm_dense["step"]==warm_bank["step"]==1 and p.has_bank_ancestry(warm_dense["training"])
        assert warm_bank["training"]["warm_start"]["backend_to"]["name"]==BANK
        for ck in (warm_dense,warm_bank):assert all(float(v["step"])==1. for v in ck["optimizer"]["state"].values())
        bank_invoke(home,"bank_descendant_to_stripe",backend=p.STRIPE_BACKEND,extra=("--warm-start","warm_dense_from_bank"),expect_error="BankTiles ancestry")
        assert not (home/"runs"/"bad_flags").exists()
        # Explicit source/anchor restrictions even for ordinary Bank weights.
        from nexus.tempo_train import anchor_backend
        from nexus.tempo_train_state import reject_bank_anchor
        from nexus.tempo_trace import TempoTrace,TempoConfig,side_stamp
        ck=train.read_checkpoint(home/"runs"/"single_head",allow_fixture=True)[1]
        for fn in (lambda:anchor_backend(ck["training"],True),lambda:anchor_backend(warm_dense["training"]),lambda:reject_bank_anchor({"backend":ck["training"]["training_backend"]})):
            try:fn()
            except ValueError as exc:assert "BankTiles" in str(exc)
            else:raise AssertionError("BankTiles leaked into Tempo anchor")
        net,head,_,_,_=fixture.create("head","source");head.reader_policy="source-first-v1"
        net.eval().requires_grad_(False);head.eval()
        train.apply_checkpoint(ck,head,base_model=net,allow_fixture=True);assert head._nexus_banktiles_anchor is True
        side=TempoTrace(TempoConfig(24,7,(1,4,19,256),8)).eval()
        try:side_stamp(side,head,torch.device("cpu"))
        except ValueError as exc:assert "BankTiles" in str(exc)
        else:raise AssertionError("BankTiles-loaded head allowed Tempo side")
        # Ordinary non-Tempo chat remains usable on same shape.
        from nexus import chat
        list(chat.generate(net,head,train.frozen.prompt("Give exact code.","Code=jade."),1))
        if a.baseline is not None:
            base=a.baseline.resolve();env=dict(os.environ,PYTHONPATH=str(base))
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--old-worker",str(home)],cwd=base,env=env,check=True)
            for striped in (False,True):
                tag="stripe" if striped else "dense"
                parent_ck=train.read_checkpoint(home/"runs"/("old_"+tag+"_two"),allow_fixture=True)[1]
                newer=legacy_invoke(home,"old_"+tag+"_one",stripe=striped,steps=2,resume=True,grounded=True)
                assert_same(parent_ck,newer)
            results.append(dict(exact_N26_dense_and_stripe_old_resume=True))
            bank_invoke(home,"stripe_to_bank",grounded=True,extra=("--warm-start","old_stripe_two"),expect_error="Direct StripeCE/BankTiles")
            dense_from_stripe=bank_invoke(home,"dense_from_stripe",backend=p.DENSE_BACKEND,grounded=True,extra=("--warm-start","old_stripe_two"))["ck"]
            assert p.has_stripe_ancestry(dense_from_stripe["training"])
            bank_invoke(home,"stripe_descendant_to_bank",grounded=True,extra=("--warm-start","dense_from_stripe"),expect_error="StripeCE ancestry")
        results.append(dict(explicit_fresh_dense_bank_warm_start=True,known_cross_ancestry_refused=True,changed_CPU_runtime_resume_refused=True))
        results.append(dict(profile_and_preflight=plan_checks(),tempo_bank_refused=True,ordinary_chat_preserved=True))
    print(json.dumps(results,indent=2))
if __name__=="__main__":main()
