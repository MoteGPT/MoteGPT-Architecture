"""QA ONLY: synthetic, fixture-marked runs; no real corpus or checkpoint load.

Executes actual train.main, sampler, optimizer and durable writer/reader with
Tiny source, in a unique temporary home outside the verified source checkout.
The optional --baseline argument allows old N24 default and resume parity.
"""
from contextlib import ExitStack,redirect_stdout,redirect_stderr
from pathlib import Path
from unittest.mock import patch
import argparse,io,json,os,subprocess,sys,tempfile
import torch
from nexus import train,fixture,engine,preflight as p
from nexus.head import Config,NexusHead
from nexus import curriculum

FAKE_SHA="b"*64
STRIPE="stripe-target-kl-cpu-v1"

def rowset():
    out=[]
    for i in range(12):
        prefix=train.frozen.prompt("Give exact code "+str(i),f"Record code=jade{i}.")
        answer=train.frozen.TOKEN.encode(f"jade{i}").ids
        out.append({"ids":prefix+answer+[7376,30001],"resp_start":len(prefix)})
    return out,FAKE_SHA

def assert_same(a,b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for k in a:assert_same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b):assert_same(x,y)
    else:assert a==b,(a,b)

def invoke(home,run,mode="head",*,stripe=False,tile=512,steps=1,resume=False,smoke=False,grounded=False,
           stop_second=False,extra=(),expect_error=None,expect_smoke_stop=False):
    """Only override construction/data/fixture permission, not selected step driver."""
    assert "DO_NOT_USE" in str(home) and home.is_dir()
    original={key:getattr(train,key) for key in ("save_state","read_checkpoint","load_state","adapter_info")}
    manifest=curriculum.manifest
    seen=[];logical=[0];vjp=[False,0];frozen_params=[]
    def load(spec,device,**opts):
        assert device=="cpu" and opts["training"] and not opts["stop"]()
        net=fixture.Tiny().requires_grad_(False)
        if spec.mode=="qlora":
            packed=fixture.peft.make_cache(net)
            fixture.peft.attach(net,spec,packed_state=packed,expected_content_id=fixture.peft.content_id(packed))
        else:fixture.peft.attach(net,spec)
        fixture.peft.training(net,True)
        seen.append(net)
        frozen_params.append(fixture.frozen_copy(net))
        return net
    def save(path,head,opt,config,step,targets,**kw):
        assert path.is_relative_to(home)
        return original["save_state"](path,head,opt,dict(config,fixture=True),step,targets,**kw)
    def adapter_info(path):
        return original["read_checkpoint"](path,allow_fixture=True)[0]
    def fixture_read(path,allow_fixture=False):
        return original["read_checkpoint"](path,allow_fixture=True)
    def load_state(path,head,**kw):
        if kw.get("configuration") is not None:kw["configuration"]=dict(kw["configuration"],fixture=True)
        return original["load_state"](path,head,allow_fixture=True,**kw)
    def marked_manifest(*args,**kwargs):
        kwargs["fixture"]=True
        return manifest(*args,**kwargs)
    args=["nexus.train","--run",run,"--device","cpu","--context","256","--threads","1","--mode",mode,
          "--copy-policy","source","--backbone-mode","grouped","--batch","1","--microbatch","1","--query-chunk","8",
          "--token-budget","256","--max-steps",str(steps),"--seed","614","--hidden-cache-mib","0"]
    if stripe:args+=["--train-backend",STRIPE,"--stripe-tile",str(tile)]
    if mode!="head":args+=["--lora-rank","4","--lora-alpha","8","--lora-dropout",".1","--activation-checkpoint"]
    if grounded:args+=["--curriculum","grounded-v4","--refine-schedule","mixed-v1","--reader-policy","source-first-v1"]
    if resume:args+=["--resume"]
    if smoke:args+=["--smoke","--smoke-stop-run",run]
    args+=list(extra)
    stop_path=home/"runs"/run/"STOP"
    with ExitStack() as stack:
        for ctx in (patch.object(sys,"argv",args),patch.object(train,"HOME",home),patch.object(train,"TRAIN",home/"DO_NOT_USE_DATA"),
            patch.object(train.frozen,"TRAIN_SHA",FAKE_SHA),patch.object(train.frozen,"load_for",side_effect=load),
            patch.object(train,"NexusHead",side_effect=lambda **k:NexusHead(Config(width=24,heads=2,head_dim=8),**k)),
            patch.object(train,"prepared",side_effect=lambda *a,**k:rowset()),patch.object(train,"save_state",side_effect=save),
            patch.object(train,"adapter_info",side_effect=adapter_info),patch.object(train,"load_state",side_effect=load_state),
            patch.object(train,"read_checkpoint",side_effect=fixture_read),
            patch.object(curriculum,"manifest",side_effect=marked_manifest)):
            stack.enter_context(ctx)
        if stop_second:
            from nexus import stripe_ce
            orig_step=engine.optimize_step;orig_poll=engine.check_stop;orig_vjp=stripe_ce._Stripe._vjp
            def step(*args,**kwargs):
                logical[0]+=1
                return orig_step(*args,**kwargs)
            def in_vjp(*args,**kwargs):
                vjp[0]=True
                try:return orig_vjp(*args,**kwargs)
                finally:vjp[0]=False
            def poll(stop):
                if vjp[0] and logical[0]==2:
                    vjp[1]+=1
                    if vjp[1]==2:stop_path.write_text("QA stop inside backward")
                return orig_poll(stop)
            stack.enter_context(patch.object(engine,"optimize_step",side_effect=step))
            stack.enter_context(patch.object(engine,"check_stop",side_effect=poll))
            stack.enter_context(patch.object(stripe_ce._Stripe,"_vjp",side_effect=in_vjp))
        with redirect_stdout(io.StringIO()) as out,redirect_stderr(io.StringIO()) as err:
            try:train.main()
            except SystemExit as exc:
                assert expect_error is not None and exc.code==2,(err.getvalue(),expect_error)
                assert expect_error in err.getvalue(),err.getvalue()
                assert not seen or expect_smoke_stop,"Unexpected asset load before refusal"
                return err.getvalue()
            else:assert expect_error is None,"Expected fail-closed CLI"
    assert len(seen)==1
    for net,before in zip(seen,frozen_params):
        for k,v in before.items():assert torch.equal(v,net.state_dict()[k]),k
    if smoke:
        assert "PASS: Pilot20 source weights frozen" in out.getvalue()
        assert not (home/"runs"/run).exists()
        return out.getvalue()
    if stop_second:
        assert logical[0]==2 and vjp[1]==2 and stop_path.exists()
        assert "no partial update saved" in out.getvalue()
    info,ck=original["read_checkpoint"](home/"runs"/run,allow_fixture=True)
    assert ck["training"]["fixture"] and ck["training"]["dataset"]==FAKE_SHA
    if grounded:assert ck["training"]["curriculum"]["fixture"]
    try:original["read_checkpoint"](home/"runs"/run)
    except ValueError as exc:assert "QA fixture" in str(exc)
    else:raise AssertionError("Fixture escaped production read gate")
    return ck

def check_preflight():
    from nexus.test_preflight import Fixture,write,fake_resources
    with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_stripe_preflight_") as name:
        f=Fixture(Path(name).resolve())
        for rel,want in p.STRIPE_SOURCE_PINS.items():
            raw=(p.ROOT/rel).read_bytes()
            assert p.hashlib.sha256(raw).hexdigest()==want
            write(f.root,rel,raw)
            if rel.startswith("nexus/"):f.manifest["files"][rel]={"before":None,"after":want}
        write(f.root,"trusted_patch.json",f.manifest)
        f.manifest_sha=p.hashlib.sha256(f.manifest_path.read_bytes()).hexdigest()
        def cpu(root,device,vram):
            out=fake_resources(root,device,vram)
            out["torch"]=torch.__version__
            return out
        before=f.state()
        report=f.report(device="cpu",train_backend=STRIPE,stripe_tile=256,resource_probe=cpu)
        assert f.state()==before
        assert report["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY",report["mode_matrix"]["head"]
        for flagset in ("smoke_args","pilot_args_after_successful_smoke"):
            cmd=report["commands"][flagset]
            assert cmd[cmd.index("--train-backend")+1]==STRIPE and cmd[cmd.index("--stripe-tile")+1]=="256"
        assert report["checks"]["run"]["training_backend"]==p.stripe_profile(256,str(torch.__version__),3)
        for kwargs in ({"device":"cuda"},{"objectives":"full"},{"stripe_tile":0}):
            args=dict(device="cpu",train_backend=STRIPE,resource_probe=cpu);args.update(kwargs)
            bad=f.report(**args)
            assert bad["selected_state"]=="BLOCKED" and bad["commands"]["smoke_args"] is None
        path,receipt=f.checkpoint("stripe_resume")
        receipt["training"]["head_precision"]="fp32"
        receipt["training"]["training_backend"]=p.stripe_profile(384,str(torch.__version__),2)
        path.write_text(json.dumps(receipt))
        resume=f.report(device="cpu",run="stripe_resume",resume=True,resource_probe=cpu)
        assert resume["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY",resume["mode_matrix"]["head"]
        for flagset in ("smoke_args","pilot_args_after_successful_smoke"):
            cmd=resume["commands"][flagset]
            assert cmd[cmd.index("--train-backend")+1]==STRIPE and cmd[cmd.index("--stripe-tile")+1]=="384" and cmd[cmd.index("--threads")+1]=="2"
        receipt["training"]["training_backend"]["torch"]="2.11+cpu" if str(torch.__version__)=="2.11.0+cpu" else "9.01.0+different"
        path.write_text(json.dumps(receipt))
        rejected=f.report(device="cpu",run="stripe_resume",resume=True,resource_probe=cpu)
        assert rejected["selected_state"]=="BLOCKED" and rejected["commands"]["smoke_args"] is None
        # Exact resume checks build; explicit fresh warm-start can change it
        # and backend, but omitting the target from an existing Stripe source
        # is deliberately ambiguous and blocked.
        warm_block=f.report(device="cpu",run="warm_block",warm_start="stripe_resume",resource_probe=cpu)
        assert warm_block["selected_state"]=="BLOCKED"
        warm_dense=f.report(device="cpu",run="warm_dense",warm_start="stripe_resume",resource_probe=cpu,train_backend=p.DENSE_BACKEND)
        assert warm_dense["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY",warm_dense["mode_matrix"]["head"]
        assert warm_dense["commands"]["pilot_args_after_successful_smoke"][-2:]==["--warm-start","stripe_resume"]
        for flagset in ("smoke_args","pilot_args_after_successful_smoke"):
            cmd=warm_dense["commands"][flagset];assert cmd[cmd.index("--train-backend")+1]==p.DENSE_BACKEND
        # Receipt structural validation with altered implementation, malformed
        # field, and optional objective all fail (absence alone is dense).
        profile=p.stripe_profile(512,str(torch.__version__),1)
        for bad in (None,dict(profile,implementation_sha256="0"*64),dict(profile,source_dependencies_sha256="0"*64),dict(profile,tile=True)):
            try:p.training_backend_contract(dict(head_precision="fp32",training_backend=bad))
            except ValueError:pass
            else:raise AssertionError("Malformed backend accepted")
        try:p.training_backend_contract(dict(head_precision="fp32",training_backend=profile,teacher_retention={}))
        except ValueError:pass
        else:raise AssertionError("Active incompatible objective accepted")
        assert p.training_backend_contract({}) is None
        # The checked v2 projection equation is a separate stable-source pin;
        # direct training bypasses doctor, so it too must reject edited code.
        write(f.root,"v2/architecture.py",b"# altered projection")
        try:p.verify_stripe_sources(f.root)
        except ValueError:pass
        else:raise AssertionError("Altered stable projection equation accepted")
        # Header keeps legacy shape; optional backend appears only when active.
        from nexus import telemetry
        cfg={"peft":{"mode":"head"},"context":256,"dataset":FAKE_SHA,"head_precision":"fp32"}
        old=telemetry.profile_from(cfg,"cpu");telemetry.profile_contract(old)
        new=telemetry.profile_from(dict(cfg,training_backend=profile),"cpu");telemetry.profile_contract(new)
        assert set(old)==telemetry.PROFILE_FIELDS and new["training_backend"]==profile
        try:telemetry.profile_contract(dict(new,device="cuda"))
        except ValueError:pass
        else:raise AssertionError("Invalid Stripe telemetry device")
    return "fresh preflight, exact resume flags, changed Torch, incompatible CUDA/aux/tile, receipts"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,help="Exact sealed N24 checkout read-only")
    parser.add_argument("--old-worker",type=Path,help="QA helper subprocess; supplied temporary home only")
    a=parser.parse_args()
    if a.old_worker is not None:
        invoke(a.old_worker,"old_one",steps=1)
        invoke(a.old_worker,"old_two",steps=2)
        return
    results=[]
    with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_stripe_cli_") as name:
        home=Path(name).resolve()
        for mode in ("head","lora","qlora"):
            invoke(home,"smoke_"+mode,mode,stripe=True,smoke=True)
            full=invoke(home,"full_"+mode,mode,stripe=True,steps=2,grounded=True)
            first=invoke(home,"resume_"+mode,mode,stripe=True,steps=1,grounded=True)
            assert first["step"]==1
            resumed=invoke(home,"resume_"+mode,mode,stripe=True,steps=2,resume=True,grounded=True)
            assert_same(full,resumed)
            assert full["training"]["training_backend"]==p.stripe_profile(512,str(torch.__version__),1)
            results.append({"mode":mode,"smoke":"PASS","fresh_resume_exact":"PASS","steps":resumed["step"],"targets":resumed["targets"]})
        stopped=invoke(home,"vjp_stop",stripe=True,steps=2,stop_second=True,grounded=True)
        one=invoke(home,"single_compare",stripe=True,steps=1,grounded=True)
        assert_same(stopped,one)
        assert stopped["step"]==1 and stopped["targets"]==one["targets"]
        # Explicit mismatched options reject before constructing the source.
        invoke(home,"resume_head",stripe=True,resume=True,grounded=True,tile=256,expect_error="Resume training backend")
        invoke(home,"resume_head",stripe=False,resume=True,grounded=True,expect_error="Resume training backend")
        invoke(home,"resume_head",stripe=True,resume=True,grounded=True,extra=("--threads","2"),expect_error="Resume training backend")
        for extra in (("--device","cuda"),("--head-precision","bf16"),("--teacher-kl",".03"),
                      ("--retrieval-aux",".03"),("--status-aux",".03"),("--counterfactual-aux",".03"),("--depth-kl",".03"),
                      ("--prepare-qlora",),("--stripe-tile","0")):
            invoke(home,"bad_flags",stripe=True,extra=extra,expect_error="StripeCE")
        invoke(home,"dense_tile",extra=("--stripe-tile","4"),expect_error="requires explicit StripeCE")
        invoke(home,"vjp_stop",stripe=True,resume=True,grounded=True,expect_error="STOP before model preparation")
        invoke(home,"vjp_stop",stripe=True,smoke=True,expect_error="STOP before model preparation")
        assert not (home/"runs"/"bad_flags").exists()
        # Explicit dense flag identical to omission; old fixture generated by actual N24.
        dense=invoke(home,"dense_default",steps=2)
        explicit=invoke(home,"dense_explicit",steps=2,extra=("--train-backend","dense-n24"))
        assert_same(dense,explicit);assert "training_backend" not in dense["training"]
        invoke(home,"warm_implicit",grounded=True,extra=("--warm-start","resume_head"),expect_error="explicit target --train-backend")
        warm_dense=invoke(home,"warm_dense",grounded=True,extra=("--warm-start","resume_head","--train-backend","dense-n24"))
        warm_stripe=invoke(home,"warm_stripe",stripe=True,extra=("--warm-start","dense_default"))
        assert warm_dense["step"]==warm_stripe["step"]==1
        assert warm_dense["training"]["warm_start"]["backend_from"]["name"]==STRIPE
        assert warm_dense["training"]["warm_start"]["backend_to"]==p.DENSE_BACKEND
        assert warm_stripe["training"]["warm_start"]["backend_from"]==p.DENSE_BACKEND
        assert warm_stripe["training"]["warm_start"]["backend_to"]["name"]==STRIPE
        for ck in (warm_dense,warm_stripe):
            assert all(float(v["step"])==1. for v in ck["optimizer"]["state"].values())
        results.append({"explicit_fresh_warm_start_backend_transitions":"PASS"})
        if a.baseline is not None:
            oldroot=a.baseline.resolve()
            assert oldroot.is_dir() and oldroot!=p.ROOT
            env=dict(os.environ,PYTHONPATH=str(oldroot))
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--old-worker",str(home)],cwd=oldroot,env=env,check=True)
            old2=train.read_checkpoint(home/"runs"/"old_two",allow_fixture=True)[1]
            assert_same(dense,old2)
            old_resumed=invoke(home,"old_one",steps=2,resume=True)
            assert_same(dense,old_resumed)
            results.append({"dense_n24_default_and_old_resume_exact":"PASS"})
        results.append({"partial_second_vjp_stop":"PASS","saved_step":stopped["step"],"targets":stopped["targets"],"mismatch_refusal":"PASS"})
        results.append({"preflight":check_preflight()})
    print(json.dumps(results,indent=2))

if __name__=="__main__":main()
