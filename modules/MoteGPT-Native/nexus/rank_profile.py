"""Static opt-in LoRA site allocation. Pure map/export logic, no model load.

Not AdaLoRA: no dynamic rank, importance estimator, regex matching, optimizer
shape changes or automatic profile selection.
"""
import argparse
import hashlib
import json

UNIFORM="uniform-v1"
BALANCED="balanced-qo-v1"
PROFILES=(UNIFORM,BALANCED)
SCHEMA="nexus-static-lora-rank-map-v1"
GEOMETRY=(768,128,5120,14)  # d_model, projected KV width, d_ff, block count
PARTS=("attn.q_proj","attn.k_proj","attn.v_proj","attn.o_proj","mlp.up","mlp.down")
RANKS={"attn.q_proj":12,"attn.k_proj":8,"attn.v_proj":8,"attn.o_proj":12,"mlp.up":7,"mlp.down":7}


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()


def validate_profile(profile,mode,rank,alpha,targets,last_layers):
    if type(profile) is not str or profile not in PROFILES:
        raise ValueError("Unknown static LoRA rank profile")
    if profile==BALANCED and (mode not in ("lora","qlora") or type(rank) is not int or rank!=8 or alpha!=16. or
        targets!="all" or type(last_layers) is not int or not 1<=last_layers<=14):
        raise ValueError("balanced-qo-v1 requires LoRA/QLoRA, explicit rank 8 alpha 16, all targets and 1..14 last layers")


def dimensions():
    d,kv,ff,layers=GEOMETRY
    if layers!=14 or min(d,kv,ff)<12:raise ValueError("Unsupported static rank geometry")
    return {"attn.q_proj":(d,d),"attn.k_proj":(d,kv),"attn.v_proj":(d,kv),
            "attn.o_proj":(d,d),"mlp.up":(d,ff),"mlp.down":(ff,d)}


def expected_manifest(profile,mode,rank,alpha,targets,last_layers):
    validate_profile(profile,mode,rank,alpha,targets,last_layers)
    if profile==UNIFORM:return None
    d,kv,ff,layers=GEOMETRY;shapes=dimensions()
    sites=[]
    for index in range(layers-last_layers,layers):
        for part in PARTS:
            fi,fo=shapes[part];r=RANKS[part]
            if r>min(fi,fo):raise ValueError("Static site rank exceeds supported geometry")
            sites.append(dict(path=f"base.blocks.{index}.{part}",in_features=fi,out_features=fo,
                              rank=r,alpha=float(2*r),scale=2.))
    body=dict(schema=SCHEMA,profile=BALANCED,mode=mode,geometry=dict(d_model=d,kv_width=kv,d_ff=ff,n_layers=layers),
              uniform_rank=8,uniform_alpha=16.,targets="all",last_layers=last_layers,sites=sites,
              trainable_params=sum(x["rank"]*(x["in_features"]+x["out_features"]) for x in sites),
              uniform_trainable_params=sum(8*(x["in_features"]+x["out_features"]) for x in sites))
    return dict(body,sha256=digest(body))


def verify_manifest(actual,expected):
    if expected is None:
        if actual is not None:raise ValueError("Uniform LoRA must not carry a static rank map")
        return
    if type(actual) is not dict or set(actual)!=set(expected) or actual!=expected or actual.get("sha256")!=digest({k:v for k,v in actual.items() if k!="sha256"}):
        raise ValueError("Static LoRA rank map path/geometry/profile/fingerprint differs")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("lora","qlora"),default="lora")
    parser.add_argument("--last-layers",type=int,default=14)
    parser.add_argument("--profile",choices=(BALANCED,),default=BALANCED)
    a=parser.parse_args()
    # Read-only analytical export, no files, no model/data import.
    print(json.dumps(expected_manifest(a.profile,a.mode,8,16.,"all",a.last_layers),indent=2))


if __name__=="__main__":main()
