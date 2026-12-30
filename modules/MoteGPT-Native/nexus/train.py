"""Train only Nexus on local approved train split + procedural recall data.

No evaluation suites, test/validation files, external calls or base weight writes.
"""
import argparse
from functools import partial
from datetime import datetime, timedelta, timezone
import json
import random
import re
import time
from pathlib import Path
import torch
from .head import NexusHead, Config, ARCH, LEGACY_READER, SOURCE_READER, READER_POLICIES
from .engine import Execution,HiddenCache,StepCancelled,optimize_step,configure_cuda
from . import base as frozen
from . import peft as adapters
from . import curriculum
from . import grounding,retention,answerability,state_mix,counterfactual,depth_consistency,rank_profile as rank_profiles
from .runlock import open_run
from . import preflight as backend_profiles
from .atomic import torch_state,json_state
from .chunks import PROFILE as SEGMENT_PROFILE
from data_contract import prepared, validate_example, sha, SPECIAL, VOCAB
from checkpoint_contract import checked_load, validate_tensors

MSK = timezone(timedelta(hours=3))
HOME = Path(__file__).resolve().parent
TRAIN = frozen.ROOT / "continuation_data" / "v2-sft"


def validate_generated(ids,start):
    if len(ids)<=2049:
        return validate_example(ids,start)
    # The reviewed SFT contract is 2K; only self-generated, explicitly bounded
    # Nexus rows may extend it. Preserve all token framing checks.
    if not (type(ids) is list and type(start) is int and 5<=start<len(ids)-2 and len(ids)<=8193
            and all(type(t) is int and 0<=t<VOCAB for t in ids)):
        raise ValueError("Invalid generated Nexus row")
    if ids[0]!=30000 or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001]:
        raise ValueError("Generated framing mismatch")
    prefix=[t for t in ids[1:start-2] if t in SPECIAL]
    if prefix not in ([7375],[30002,7376,7375]) or any(t in SPECIAL for t in ids[start:-2]):
        raise ValueError("Invalid control tokens in generated row")
    return ids,start


def procedural(rng, width):
    """Balanced fresh record retrieval, not derived from any evaluation suite."""
    for attempt in range(32):
        ru = rng.choice((True, False))
        n = max(3, min(160, width//32)-attempt//4)
        names = ["".join(rng.choices("BCDFGHJKLMNPQRSTVWXZ", k=5)) for _ in range(n)]
        if len(set(names)) != n:
            continue
        vals = ["".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=rng.randint(5,9))) for _ in names]
        j = rng.randrange(n)
        key=names[j]
        answer_text=vals[j]
        mode=rng.randrange(10)
        if mode==0:
            while key in names:
                key="".join(rng.choices("BCDFGHJKLMNPQRSTVWXZ",k=5))
            answer_text="НЕИЗВЕСТНО" if ru else "UNKNOWN"
        elif mode==1:
            conflict="".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789",k=8))
            while conflict==vals[j]:
                conflict="".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789",k=8))
            insert=rng.randrange(len(names)+1)
            names.insert(insert,key)
            vals.insert(insert,conflict)
            answer_text="НЕОДНОЗНАЧНО" if ru else "AMBIGUOUS"
        if ru:
            context = "\n".join(f"Запись {k}: идентификатор={v}." for k,v in zip(names,vals))
            q = f"Укажи идентификатор записи {key}. Если записи нет: НЕИЗВЕСТНО. Если идентификаторы различаются: НЕОДНОЗНАЧНО. Только ответ."
        else:
            context = "\n".join(f"Entry {k}: identifier={v}." for k,v in zip(names,vals))
            q = f"Give the identifier for entry {key}. If missing: UNKNOWN. If conflicting: AMBIGUOUS. Only the answer."
        prefix = frozen.prompt(q, context)
        if width >= 1024 and len(prefix)<width*3//4:
            # Populate the document with unrelated, freshly generated entries.
            # Long samples genuinely cross the backbone window rather than just
            # raising a configuration limit; answer-bearing records stay intact.
            filler=[]
            approx=len(prefix)
            chars=len(context)
            while approx<width*3//4 and chars<21500:
                n1,n2,n3=rng.randrange(100,999),rng.randrange(10,99),rng.randrange(1,30)
                line=(f"Отчёт {n1}: ящик {n2}, единиц товара {n3}, проверено." if ru
                      else f"Report {n1}: crate {n2}, {n3} inventory units, checked.")
                filler.append(line)
                approx+=len(frozen.TOKEN.encode("\n"+line).ids)
                chars+=len(line)+1
            middle=rng.randrange(len(filler)+1)
            context="\n".join(filler[:middle]+[context]+filler[middle:])
            prefix=frozen.prompt(q,context)
        answer = frozen.TOKEN.encode(answer_text).ids
        if mode not in (0,1):
            # BPE whitespace changes the first token. Verify that every exact
            # target ID is actually contiguous at the intended record and in source.
            record=f"Запись {key}: идентификатор={answer_text}." if ru else f"Entry {key}: identifier={answer_text}."
            record_ids=frozen.TOKEN.encode(record).ids
            source_ids=frozen.TOKEN.encode(context).ids
            def includes(values):
                return any(values[i:i+len(answer)]==answer for i in range(len(values)-len(answer)+1))
            if record not in context or not includes(record_ids) or not includes(source_ids):
                continue
        ids = prefix + answer + [7376,30001]
        if len(ids)-1 <= width:
            return validate_generated(ids,len(prefix))
    raise RuntimeError("Cannot fit a procedural row in requested context")


def step_depth(maximum,schedule,step,seed):
    """One deterministic depth per logical batch. No RNG state consumption."""
    if type(maximum) is not int or maximum not in (0,1,2) or schedule not in ("fixed","mixed-v1") or type(step) is not int or step<1:
        raise ValueError("Invalid refinement schedule")
    if schedule=="fixed":
        return maximum
    if maximum==0:
        raise ValueError("Mixed refinement requires depth >=1")
    # Coprime cycle lengths avoid lock-step with procedural (stride 4) data.
    options=(1,0,1) if maximum==1 else (2,1,2,0,1,2,2)
    return options[(step-1+seed)%len(options)]


def grounded_smoke_row(seed,width,*,need_long=False,need_retrieval=False,need_status=False,recipe=curriculum.RECIPE):
    """Find a bounded, deterministic functional fixture exercising the path.

    This is not a training-sampler selection: --smoke never saves weights or
    advances the curriculum. In particular configured width is not proof
    the generated document crosses the actual 2048-token encoder boundary.
    """
    for i in range(20):
        if need_retrieval and curriculum.TASK_CYCLE[i%len(curriculum.TASK_CYCLE)]!="extract":continue
        record,row=curriculum.make_record(seed,i,width,recipe=recipe)
        if need_long and len(row[0])-1<=2048:continue
        metadata=grounding.annotate(record,row) if need_retrieval else None
        if need_retrieval and metadata is None:continue
        if need_status:
            status=answerability.annotate(record,row)
            if status is None:continue
            return row,dict(retrieval=metadata,status=status)
        return row,metadata
    raise RuntimeError("No grounded smoke fixture exercises the requested context/evidence path")


def batch_rows(source, step, seed, batch_size, width):
    r = random.Random(seed + step*100003)
    # Interleave rather than training a copy-only system.
    rows = []
    for i in range(batch_size):
        if (step + i)%4 == 0:
            sizes=[n for n in (128,384,1024,3072,width) if n<=width]
            rows.append(procedural(r,r.choice(sizes)))
        else:
            rows.append(source[r.randrange(len(source))])
    return rows




def directory(run):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}",run):
        raise ValueError("Invalid run name")
    path = HOME/"runs"/run
    if path.resolve()!=path:
        raise ValueError("Unsafe run path")
    return path


# Exact N6 objective implementation digests from the verified N6 archive.
# Status-disabled v2/legacy math is unchanged; do not silently alias v3/status.
N6_AUX_SHA={"retrieval_supervision":"84abd40558cd8c35c4e4d42d7cc3e5146667743296af5a5a79839b62871dd7e1",
            "teacher_retention":"85d8a408d289b9a492a7723bbdd90cb50e2d481a296c6e60cb9c125697fd60eb"}
N7_AUX_SHA={"retrieval_supervision":"871321d31a1a8a44af75e7d8c9353a89dee9299f5a6325642fff886f73ec62d6",
            "teacher_retention":"4b6111954fa282754ec1b204eaefa12e1a3488f7304b4d31a3a247f2dd2e21d6",
            "answerability_supervision":"8111616cb669bfde49c5df8d1aaf48bbce346b5788082005ec81e2d5bac3e75c"}
N8_AUX_SHA={"retrieval_supervision":"9fbbff7a896c6f05c7a33eda3de8297aa8c6a92531b446c98441791c5f8cd138",
            "teacher_retention":"702772f38a63148c992123c057354db32520f1ecb2d1fa5364c0d35852ac4be0",
            "answerability_supervision":"15188748eecdb8472f3138d74458ba2d2e7bed30f5f1782868567b20e01cb48b"}


N9_AUX_SHA={"retrieval_supervision":"72781aad83c8731ec5d4e3a938f2eaa17899a67aacda459fd1a6d84cbf57fd4f",
            "teacher_retention":"6d6e80c0282d522ab64f4e4fc9c3816f667f7b9b63ab429f7fb924a6b7ed164b",
            "answerability_supervision":"db48ba4499daa991bc37eda37b39eeab76c894df48d4c87d181421dd43f38668"}


N10_AUX_SHA={"retrieval_supervision":"b53ff3183f79b5f61499fad01f632ccb226461c1202cebc24b65f806157be6c1",
             "teacher_retention":"d1e0d7c8a8c2773c2981fb60f4c189c7a206806b1f8f611980c57be9645f214d",
             "answerability_supervision":"787d91c484799dba0fdb608a6219d0147c1711e55e1abf3c33f9c9828cd12afe",
             "counterfactual_supervision":"b0320b1286fdf965823270ac3fb5762834259d3b2bcb5fd77bad31d087cd5436"}


N12_AUX_SHA={"retrieval_supervision":"2624b46d86a0dad949fd4e806d444cb89bdbd3e1aea0cbc2d0e66107b6e22701",
             "teacher_retention":"850e97e5f1f6a4911f46c6606da069796f6d0472d0d40a8e651ec79eb422b2ab",
             "answerability_supervision":"9a8c80ecbb42db42ad6623a92b196fd81e64aaae532c2dfe7bb3c2b5145bf51e",
             "counterfactual_supervision":"1154975ff5f06c61677577a3af4d91f71f821d4fa63d1876791689f254ea8bc2"}


N13_AUX_SHA={"retrieval_supervision":"9aae2ffd86d2a194dcb8a9d01027f22dcb74e639ecad31353882a862cb867137",
             "teacher_retention":"e45cf3a0f02f3aa3689278a6bf9f0fc416e64cea4795e46907033179e309fb81",
             "answerability_supervision":"7c87af764175215f36d7bca86640207ebfa15df4750b881717bae5895707c7c9",
             "counterfactual_supervision":"3c4058cd34a97059c9138c14bfa223ebd21a675846147c1d00fd04a8e9e7f260",
             "depth_consistency":"520c9dbc64b5fbb462e999b887210d4bb1c5a5ca902f353e2d6b639236ea6ed8"}


# N15 changed only chat. Exact N14/N15 objective digests retain the
# same training math, including explicit balanced static rank contracts.
N14_AUX_SHA={"retrieval_supervision":"ee1be9602d34ff764cfb9ede7822014f6c10d9b9b22ed3d9ec1e91db2d88758b",
             "teacher_retention":"eac3957cae26747304cfc7d586e66fd71e6411d452284bca77fc93caa6f2edd2",
             "answerability_supervision":"0828a2d68ad7ca2646af24705352bef2701afa17c706bd2a3010ef26e224a3fd",
             "counterfactual_supervision":"a936e5eb0bae32f16527075d5d71c523290e40ac4a7c4dbf38634f55f769ab0a",
             "depth_consistency":"975d2780b2d1032a63966b153faecfbd1583424853531e07d89ac930ec0fb053"}


# N16 observation-only training profile: exact archived digests, including
# verified static balanced maps. New derived source is inference-only and
# never accepted for training, so old original/pinned math is unchanged.
N16_AUX_SHA={"retrieval_supervision":"1677a48eaff4f6fd4b0be09eda82b199f571b5e057a5a04ef5c2c2363b4333c8",
             "teacher_retention":"16dbfa4b5a3543926c802d3065b6fafa1603f0ace08f2d94ff6034d6aca18c81",
             "answerability_supervision":"c19fefb2f3412ab22d0fa8e0dc9763f0cd0e41d356bd3b2b889569ff392a3d6b",
             "counterfactual_supervision":"08b48bd7fe50528ab266e701eed4dc42433a17497bb54544af292f9ad3bb3ab8",
             "depth_consistency":"f8db356288aaae6c9a789064faacb0adb3179b4b2010f1e01239f53a8357daf5"}


# N17–N19 share byte-identical objective implementations. N24 changes
# only smoke cancellation outside the math. Bind the five exact composite
# SHA256 values derived independently from the sealed N19 source.
N19_AUX_SHA={"retrieval_supervision":"d4106329c4518a985b952c249ad5f69ac1f1eef238260014d9d5ed2c2152cbb8",
             "teacher_retention":"49f97342a77a6d95e30fa28f0a452b17a95046adc17bae0b4fbb1fbc2557c755",
             "answerability_supervision":"0fcbe6f43332548357d1fee55904cbb28e19f96d993c433dc64514d23aff0ece",
             "counterfactual_supervision":"eccc42fe81ebd988cf38d3972a3e8f52933d6e853d9270a4a40fd09ec746f67f",
             "depth_consistency":"de91e8e8b68a02795e6fd8e4bb30b235c18fa9ca34b6ecdd4458dab91ebebe68"}


def rank_contract(training):
    spec=adapters.Spec(**training.get("peft",{}))
    expected=adapters.expected_rank_map(spec)
    if expected is None and ("rank_map" in training or "rank_optimizer_order" in training or "rank_profile" in training.get("peft",{})):
        raise ValueError("Uniform/head checkpoint must use the historical schema without a static rank map/profile field")
    rank_profiles.verify_manifest(training.get("rank_map"),expected)
    if expected is not None:
        order=training.get("rank_optimizer_order")
        tail=["backbone."+site["path"]+"."+factor for site in expected["sites"] for factor in ("A","B")]
        if (type(order) is not list or len(order)<=len(tail) or any(type(n) is not str for n in order) or
            len(set(order))!=len(order) or order[-len(tail):]!=tail or any(not n.startswith("head.") for n in order[:-len(tail)])):
            raise ValueError("Static rank checkpoint optimizer named order differs")
    return expected


def _uniform_rank(training):
    return (training.get("peft") or {}).get("rank_profile",rank_profiles.UNIFORM)==rank_profiles.UNIFORM and "rank_map" not in training


def counterfactual_contract(training,for_save=False):
    item=training.get("counterfactual_supervision")
    if item is None:return
    if (type(item) is not dict or set(item)!={"profile","weight","margin","scope","implementation_sha"}
        or item["profile"]!=counterfactual.PROFILE or type(item["weight"]) not in (int,float) or not 0<item["weight"]<=.1
        or item["margin"]!=counterfactual.MARGIN or item["scope"]!=counterfactual.SCOPE
        or type(item["implementation_sha"]) is not str or not re.fullmatch(r"[a-f0-9]{64}",item["implementation_sha"])
        or training.get("copy_policy")!="source" or (not training.get("fixture") and (training.get("curriculum") or {}).get("recipe")!=curriculum.V4_RECIPE)):
        raise ValueError("Invalid counterfactual state-pair checkpoint profile")
    if for_save and item["implementation_sha"]!=counterfactual.implementation_sha() and not compatible_n10_aux(training,"counterfactual_supervision") and not compatible_n12_aux(training,"counterfactual_supervision") and not compatible_n13_aux(training,"counterfactual_supervision") and not compatible_n14_aux(training,"counterfactual_supervision") and not compatible_n16_aux(training,"counterfactual_supervision") and not compatible_n19_aux(training,"counterfactual_supervision"):
        raise ValueError("Counterfactual implementation differs from save profile")


def depth_contract(training,for_save=False):
    item=training.get("depth_consistency")
    if item is None:return
    if (type(item) is not dict or set(item)!={"profile","weight","teacher","teacher_depth","scope","position_limit","chunk","implementation_sha"} or
        item["profile"]!=depth_consistency.PROFILE or type(item["weight"]) not in (int,float) or not 0<item["weight"]<=.1 or
        item["teacher"]!="current-shared-detached" or type(item["teacher_depth"]) is not int or item["teacher_depth"]!=2 or
        item["scope"]!=depth_consistency.SCOPE or item["position_limit"]!=depth_consistency.POSITION_LIMIT or item["chunk"]!=depth_consistency.CHUNK or
        type(item["implementation_sha"]) is not str or not re.fullmatch(r"[a-f0-9]{64}",item["implementation_sha"]) or
        training.get("refine_steps")!=2 or training.get("refine_schedule")!="mixed-v1"):
        raise ValueError("Invalid shared-depth consistency checkpoint profile")
    if for_save and item["implementation_sha"]!=depth_consistency.implementation_sha() and not compatible_n13_aux(training,"depth_consistency") and not compatible_n14_aux(training,"depth_consistency") and not compatible_n16_aux(training,"depth_consistency") and not compatible_n19_aux(training,"depth_consistency"):
        raise ValueError("Depth consistency implementation differs from save profile")


def reader_contract(training):
    policy=training.get("reader_policy",LEGACY_READER)
    if policy not in READER_POLICIES or (policy==SOURCE_READER and training.get("copy_policy","all")!="source"):
        raise ValueError("Invalid latent reader checkpoint profile")
    return policy


def compatible_n6_aux(training,key):
    return (key in N6_AUX_SHA and reader_contract(training)==LEGACY_READER and not training.get("answerability_supervision")
            and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE)==curriculum.RECIPE
            and (training.get(key) or {}).get("implementation_sha")==N6_AUX_SHA[key])


def compatible_n7_aux(training,key):
    # Separate N8 source-first profile changes training equations; never alias
    # any historical objective digest when selecting it. Legacy math is exact.
    return key in N7_AUX_SHA and reader_contract(training)==LEGACY_READER and (training.get(key) or {}).get("implementation_sha")==N7_AUX_SHA[key]


def compatible_n8_aux(training,key):
    # N9 changes only explicit V4 data selection. Historical N8 objective
    # aliases are allowed within a matching legacy/v2/v3 config and reader,
    # never on V4, which needs its own pinned new optimizer/objective profile.
    return key in N8_AUX_SHA and reader_contract(training) in READER_POLICIES and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) in curriculum.RECIPES and (training.get(key) or {}).get("implementation_sha")==N8_AUX_SHA[key]


def compatible_n9_aux(training,key):
    return key in N9_AUX_SHA and not training.get("counterfactual_supervision") and reader_contract(training) in READER_POLICIES and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) in curriculum.SAMPLER_RECIPES and (training.get(key) or {}).get("implementation_sha")==N9_AUX_SHA[key]


def compatible_n10_aux(training,key):
    # N11 changes only deployment; exact original training math unchanged.
    return _uniform_rank(training) and training.get("depth_consistency") is None and key in N10_AUX_SHA and reader_contract(training) in READER_POLICIES and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) in curriculum.SAMPLER_RECIPES and (training.get(key) or {}).get("implementation_sha")==N10_AUX_SHA[key]


def compatible_n12_aux(training,key):
    return _uniform_rank(training) and training.get("depth_consistency") is None and key in N12_AUX_SHA and reader_contract(training) in READER_POLICIES and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) in curriculum.SAMPLER_RECIPES and (training.get(key) or {}).get("implementation_sha")==N12_AUX_SHA[key]


def compatible_n13_aux(training,key):
    # N14's explicit rank profile is a separate parameter-shape contract.
    # Only unchanged uniform N13 objectives can use exact historical pins.
    return _uniform_rank(training) and key in N13_AUX_SHA and reader_contract(training) in READER_POLICIES and (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) in curriculum.SAMPLER_RECIPES and (training.get(key) or {}).get("implementation_sha")==N13_AUX_SHA[key]


def compatible_n14_aux(training,key):
    if (key not in N14_AUX_SHA or (training.get(key) or {}).get("implementation_sha")!=N14_AUX_SHA[key] or
        reader_contract(training) not in READER_POLICIES or (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) not in curriculum.SAMPLER_RECIPES):
        return False
    try:rank_contract(training)
    except (ValueError,TypeError,KeyError):return False
    return True


def _compatible_exact_rank_aux(training,key,pins):
    if (key not in pins or (training.get(key) or {}).get("implementation_sha")!=pins[key] or
        reader_contract(training) not in READER_POLICIES or (training.get("curriculum") or {}).get("recipe",curriculum.RECIPE) not in curriculum.SAMPLER_RECIPES):
        return False
    try:rank_contract(training)
    except (ValueError,TypeError,KeyError):return False
    return True


def compatible_n16_aux(training,key):return _compatible_exact_rank_aux(training,key,N16_AUX_SHA)


def compatible_n19_aux(training,key):return _compatible_exact_rank_aux(training,key,N19_AUX_SHA)


def compatible_previous_aux(training,key):
    if compatible_n19_aux(training,key):return True
    if compatible_n16_aux(training,key):return True
    if compatible_n14_aux(training,key):return True
    if not _uniform_rank(training):return False
    if compatible_n13_aux(training,key):return True
    if training.get("depth_consistency") is not None:return False
    if compatible_n12_aux(training,key):return True
    if compatible_n10_aux(training,key):return True
    if training.get("counterfactual_supervision"):return False
    if (training.get("curriculum") or {}).get("recipe")==curriculum.V4_RECIPE:return compatible_n9_aux(training,key)
    return compatible_n6_aux(training,key) or compatible_n7_aux(training,key) or compatible_n8_aux(training,key) or compatible_n9_aux(training,key)


def adopt_n6_aux(config,existing):
    # Historical method name retained for old callers; exact N7/N8/N9 pins.
    for key in N13_AUX_SHA:
        old=existing.get(key);current=config.get(key)
        if old is not None and current is not None and compatible_previous_aux(config|{key:old},key) and {k:v for k,v in old.items() if k!="implementation_sha"}=={k:v for k,v in current.items() if k!="implementation_sha"}:
            config[key]=old


def status_contract(training,for_save=False):
    item=training.get("answerability_supervision")
    if item is None:return
    if (type(item) is not dict or set(item)!={"profile","weight","implementation_sha","classes","scope","diagnostic_only"}
        or item["profile"]!=answerability.PROFILE or type(item["weight"]) not in (int,float) or not 0<item["weight"]<=.1
        or item["classes"]!=list(answerability.CLASSES) or item["scope"]!="paired-grounded-v3" or item["diagnostic_only"] is not True
        or type(item["implementation_sha"]) is not str or not re.fullmatch(r"[a-f0-9]{64}",item["implementation_sha"])
        or training.get("copy_policy")!="source" or (not training.get("fixture") and (training.get("curriculum") or {}).get("recipe") not in (curriculum.V3_RECIPE,curriculum.V4_RECIPE))):
        raise ValueError("Invalid source answerability checkpoint profile")
    if for_save and item["implementation_sha"]!=answerability.implementation_sha() and not compatible_previous_aux(training,"answerability_supervision"):
        raise ValueError("Status implementation differs from save profile")


def retrieval_contract(training,for_save=False):
    profile=training.get("retrieval_supervision")
    if profile is None:return
    if (type(profile) is not dict or set(profile)!={"profile","weight","implementation_sha"}
        or profile["profile"]!=grounding.PROFILE or type(profile["weight"]) not in (int,float)
        or not 0<profile["weight"]<=.2 or type(profile["implementation_sha"]) is not str
        or not re.fullmatch(r"[a-f0-9]{64}",profile["implementation_sha"])
        or training.get("copy_policy")!="source" or (not training.get("fixture") and not training.get("curriculum"))):
        raise ValueError("Invalid retrieval-supervision checkpoint profile")
    if for_save and profile["implementation_sha"]!=grounding.implementation_sha() and not compatible_previous_aux(training,"retrieval_supervision"):
        raise ValueError("Retrieval supervision implementation differs from save profile")


def teacher_contract(training,for_save=False):
    item=training.get("teacher_retention")
    if item is None:return
    spec=adapters.Spec(**training.get("peft",{}))
    expected_prior="nf4-pinned-prior" if spec.mode=="qlora" else "dense-pilot20-prior"
    if (type(item) is not dict or set(item)!={"profile","weight","implementation_sha","prior","position_limit","chunk","scope","anchor"}
        or item["profile"]!=retention.PROFILE or type(item["weight"]) not in (int,float) or not 0<item["weight"]<=.1
        or item["prior"]!=expected_prior or item["position_limit"]!=retention.POSITION_LIMIT or item["chunk"]!=retention.CHUNK
        or item["scope"]!="general-no-context" or item["anchor"]!="replaced"
        or type(item["implementation_sha"]) is not str or not re.fullmatch(r"[a-f0-9]{64}",item["implementation_sha"])):
        raise ValueError("Invalid frozen-teacher retention profile")
    if for_save and item["implementation_sha"]!=retention.implementation_sha() and not compatible_previous_aux(training,"teacher_retention"):
        raise ValueError("Teacher retention implementation differs from save profile")


def segment_contract(training,allow_fixture=False):
    if training.get("segments")!=SEGMENT_PROFILE:
        fixture=training.get("fixture") or (training.get("curriculum") or {}).get("fixture")
        if not (allow_fixture and fixture and training.get("segments") is None):
            raise ValueError("Unknown/unpinned Nexus segment profile; use a compatible new adapter")


def backend_runtime_contract(profile):
    if profile is not None:
        if (torch.is_autocast_enabled("cpu") or torch.get_default_dtype()!=torch.float32 or
            torch.get_float32_matmul_precision()!="highest" or str(torch.__version__)!=profile["torch"] or
            torch.get_num_threads()!=profile["threads"]):
            raise ValueError("Experimental backend requires matching FP32/no-autocast, highest matmul precision, saved Torch build and CPU threads")
        if profile["name"]==backend_profiles.BANK_BACKEND and backend_profiles.bank_runtime_identity(torch)!=profile["cpu_runtime"]:
            raise ValueError("BankTiles needs identical CPU runtime/build identity for this profile")
        backend_profiles.verify_backend_sources(frozen.ROOT,profile)


def backend_model_contract(base,head):
    from . import tied_w8
    from .head import NexusHead as ExactHead
    tied_w8.require_original(base)
    adapters.require_training_source(base)
    w=base.base.embed.weight
    if (type(head) is not ExactHead or getattr(base.head,"__func__",None) is not frozen.MoteGPT.head or
        w.device.type!="cpu" or w.dtype!=torch.float32 or w.requires_grad or not w.is_contiguous() or
        w.shape!=(head.cfg.vocab,head.cfg.width) or head.answerability is not None or
        any(p.device.type!="cpu" or p.dtype!=torch.float32 for p in head.parameters())):
        raise ValueError("Experimental backend requires exact NexusHead/plain frozen contiguous FP32 tied vocabulary")


def save_state(path, head, opt, config, step, targets, base_model=None, sampler=None):
    from . import tied_w8
    tied_w8.require_original(base_model)
    adapters.require_training_source(base_model)
    adapters.require_complete(base_model)
    if base_model is not None:adapters.validate_head_storage(base_model,head)
    segment_contract(config,allow_fixture=True)
    backend=backend_profiles.training_backend_contract(config)
    if backend is not None:
        backend_runtime_contract(backend)
        if base_model is None:raise ValueError("Experimental backend save requires checked source geometry")
        backend_model_contract(base_model,head)
    rank_contract(config)
    if reader_contract(config)!=head.reader_policy:raise ValueError("Latent reader differs from save profile")
    retrieval_contract(config,for_save=True)
    teacher_contract(config,for_save=True)
    status_contract(config,for_save=True)
    counterfactual_contract(config,for_save=True)
    depth_contract(config,for_save=True)
    if bool(config.get("answerability_supervision"))!=(head.answerability is not None):raise ValueError("Status head differs from save profile")
    if config.get("copy_policy","all")!=head.copy_policy or config.get("refine_steps",2)!=head.refine_limit:
        raise ValueError("Head role/depth contract differs from save config")
    step_depth(config.get("refine_steps",2),config.get("refine_schedule","fixed"),1,0)
    previous = path/"latest.json"
    if previous.is_symlink():
        raise ValueError("Unsafe manifest path")
    old = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else {"slot":1}
    if type(old["slot"]) is not int or old["slot"] not in (0,1):
        raise ValueError("Invalid snapshot slot")
    slot = 1-old["slot"]
    output = path/f"adapter-{slot}.pt"
    payload=dict(arch=ARCH,base=frozen.BASE_ID,training=config,step=step,targets=targets,
                 adapter=head.state_dict(),optimizer=opt.state_dict())
    if config.get("curriculum") is not None:
        if sampler is None or sampler.manifest!=config["curriculum"]:
            raise ValueError("Curriculum checkpoint requires its sampler")
        state=sampler.snapshot()
        sampler.validate_state(state,step,targets)
        payload["sampler"]=state
    elif sampler is not None:
        raise ValueError("Unexpected sampler for legacy training")
    spec=adapters.Spec(**config.get("peft",{}))
    adapters.validate_initialization(spec.mode,config.get("qlora_init","standard"))
    if spec.mode!="head":
        if base_model is None or adapters.metadata(base_model)!=(config["peft"],config.get("quantized")) or adapters.residual_id(base_model)!=config.get("residual") or adapters.rank_manifest(base_model)!=config.get("rank_map"):
            raise ValueError("PEFT save lineage/static rank map mismatch")
        if spec.rank_profile!=rank_profiles.UNIFORM:
            if adapters.rank_optimizer_order(base_model,head,opt)!=config["rank_optimizer_order"]:
                raise ValueError("Static rank save optimizer named order differs")
            adapters.validate_rank_optimizer_state(base_model,head,opt,payload["optimizer"])
        payload["lora"]=adapters.state_dict(base_model)
        if not payload["lora"]:
            raise ValueError("No LoRA tensors to save")
    elif base_model is not None and adapters.Spec(**adapters.metadata(base_model)[0]).mode!="head":
        raise ValueError("Head-only checkpoint cannot omit attached PEFT weights")
    fingerprint=torch_state(output,payload)
    receipt = {"arch":ARCH,"base":frozen.BASE_ID,"training":config,"step":step,"targets":targets,
               "slot":slot,"sha256":fingerprint}
    if "sampler" in payload:
        receipt["sampler"]=payload["sampler"]
    json_state(previous,receipt)


def adapter_info(path):
    manifest=path/"latest.json"
    if manifest.is_symlink():
        raise ValueError("Unsafe manifest path")
    info=json.loads(manifest.read_text(encoding="utf-8"))
    if info["arch"]!=ARCH or info["base"]!=frozen.BASE_ID or info["training"].get("fixture") or (info["training"].get("curriculum") or {}).get("fixture"):
        raise ValueError("Unrelated Nexus run or QA fixture")
    segment_contract(info["training"])
    backend_profiles.training_backend_contract(info["training"])
    rank_contract(info["training"])
    retrieval_contract(info["training"])
    teacher_contract(info["training"])
    status_contract(info["training"])
    counterfactual_contract(info["training"])
    depth_contract(info["training"])
    reader_contract(info["training"])
    return info


def adapter_profile(path):
    info=adapter_info(path)
    return adapters.Spec(**info["training"].get("peft",{})),info["training"].get("quantized")


def read_checkpoint(path,allow_fixture=False):
    manifest=path/"latest.json"
    if manifest.is_symlink():
        raise ValueError("Unsafe manifest path")
    for attempt in range(3):
        receipt=manifest.read_bytes()
        info=json.loads(receipt)
        if info["arch"]!=ARCH or info["base"]!=frozen.BASE_ID or type(info["slot"]) is not int or info["slot"] not in (0,1):
            raise ValueError("Wrong Nexus adapter or backbone")
        try:
            ck=checked_load(path/f"adapter-{info['slot']}.pt",root=path,sha256=info["sha256"],max_bytes=256*1024**2)
        except (ValueError,FileNotFoundError):
            if attempt==2 or manifest.read_bytes()==receipt:
                raise
            continue
        break
    for k in ("arch","base","training","step","targets"):
        if ck[k] != info[k]:
            raise ValueError("Nexus manifest mismatch")
    if type(ck["step"]) is not int or ck["step"] < 1 or type(ck["targets"]) is not int or ck["targets"]<1:
        raise ValueError("No trained adapter")
    if ck["training"].get("fixture") and not allow_fixture:
        raise ValueError("QA fixture cannot be loaded as a production adapter")
    segment_contract(ck["training"],allow_fixture)
    backend_profiles.training_backend_contract(ck["training"])
    rank_contract(ck["training"])
    retrieval_contract(ck["training"])
    teacher_contract(ck["training"])
    status_contract(ck["training"])
    counterfactual_contract(ck["training"])
    depth_contract(ck["training"])
    reader_contract(ck["training"])
    if ck.get("sampler")!=info.get("sampler"):
        raise ValueError("Sampler receipt mismatch")
    manifest=ck["training"].get("curriculum")
    if manifest is not None:
        if type(manifest) is not dict or manifest.get("split")!="train" or (manifest.get("fixture") and not allow_fixture) or manifest.get("sha256")!=curriculum.digest({k:v for k,v in manifest.items() if k!="sha256"}) or type(ck.get("sampler")) is not dict or ck["sampler"].get("manifest_sha")!=manifest["sha256"] or ck["sampler"].get("run_steps")!=ck["step"] or ck["sampler"].get("run_targets")!=ck["targets"]:
            raise ValueError("Invalid curriculum checkpoint lineage")
        if manifest.get("tokenizer_sha")!=frozen.BASE_ID["tokenizer"] or (not manifest.get("fixture") and manifest.get("source_sha")!=frozen.TRAIN_SHA):
            raise ValueError("Curriculum tokenizer / train split lineage mismatch")
    elif "sampler" in ck:
        raise ValueError("Unexpected sampler in legacy checkpoint")
    return info,ck


def apply_checkpoint(ck,head,*,optimizer=None,configuration=None,base_model=None,sampler=None,allow_fixture=False,allow_new_status=False,allow_reader_change=False,allow_head_to_peft=False,receipt_stop=None):
    from . import tied_w8
    tied_w8.require_original(base_model)
    if optimizer is not None or allow_new_status or allow_reader_change or allow_head_to_peft:adapters.require_training_source(base_model)
    adapters.require_complete(base_model)
    if base_model is not None:adapters.validate_head_storage(base_model,head)
    segment_contract(ck["training"],allow_fixture)
    backend=backend_profiles.training_backend_contract(ck["training"])
    if optimizer is not None and backend is not None:
        backend_runtime_contract(backend)
        if base_model is None:raise ValueError("Experimental backend resume requires checked source geometry")
        backend_model_contract(base_model,head)
    rank_contract(ck["training"])
    retrieval_contract(ck["training"])
    teacher_contract(ck["training"])
    status_contract(ck["training"])
    counterfactual_contract(ck["training"])
    depth_contract(ck["training"])
    source_reader=reader_contract(ck["training"])
    reader_contract(dict(reader_policy=head.reader_policy,copy_policy=head.copy_policy))
    if source_reader!=head.reader_policy and not (allow_reader_change and optimizer is None and head.copy_policy=="source"):
        raise ValueError("Latent reader differs from checkpoint; new run required")
    if ck["training"].get("copy_policy","all") != head.copy_policy:
        raise ValueError("Copy policy differs from checkpoint")
    trained_depth=ck["training"].get("refine_steps",2)
    schedule=ck["training"].get("refine_schedule","fixed")
    step_depth(trained_depth,schedule,1,0)
    if trained_depth != head.refine_limit:
        raise ValueError("Refinement budget differs from checkpoint")
    if optimizer is not None:
        if type(configuration) is not dict:
            raise ValueError("Resume requires an explicit configuration")
        # Legacy N1 without the two fields is the same fixed depth 2 contract;
        # add only these defaults, never relax data, segment or PEFT lineage.
        actual=dict(ck["training"])
        for key,value in (("refine_steps",2),("refine_schedule","fixed"),("qlora_init","standard")):
            if key in configuration:
                actual.setdefault(key,value)
        if configuration!=actual:
            raise ValueError("Resume config differs from original run")
        if ck["training"].get("curriculum") is not None:
            if sampler is None or sampler.manifest!=ck["training"]["curriculum"]:
                raise ValueError("Resume curriculum sampler differs")
            sampler.validate_state(ck["sampler"],ck["step"],ck["targets"])
        elif sampler is not None:
            raise ValueError("Unexpected sampler for legacy resume")
    had_status=bool(ck["training"].get("answerability_supervision"));has_status=head.answerability is not None
    adding=allow_new_status and optimizer is None and not had_status and has_status
    if had_status!=has_status and not adding:raise ValueError("Status head differs from checkpoint")
    expected=head.state_dict()
    if adding:expected={k:v for k,v in expected.items() if not k.startswith("answerability.")}
    validate_tensors(ck["adapter"],expected)
    spec=adapters.Spec(**ck["training"].get("peft",{}))
    adapters.validate_initialization(spec.mode,ck["training"].get("qlora_init","standard"))
    if spec.mode!="head":
        if base_model is None or adapters.metadata(base_model)!=(ck["training"]["peft"],ck["training"].get("quantized")) or adapters.residual_id(base_model)!=ck["training"].get("residual") or adapters.rank_manifest(base_model)!=ck["training"].get("rank_map"):
            raise ValueError("PEFT checkpoint does not match attached base/profile/residual/static rank map")
        if spec.rank_profile!=rank_profiles.UNIFORM and optimizer is not None:
            if adapters.rank_optimizer_order(base_model,head,optimizer)!=ck["training"]["rank_optimizer_order"]:
                raise ValueError("Static rank resume optimizer named order differs")
            adapters.validate_rank_optimizer_state(base_model,head,optimizer,ck["optimizer"])
        adapters.load_state(base_model,ck["lora"])
    elif "lora" in ck:
        raise ValueError("Unexpected LoRA payload in head-only snapshot")
    elif base_model is not None and adapters.Spec(**adapters.metadata(base_model)[0]).mode!="head" and not (allow_head_to_peft and optimizer is None):
        raise ValueError("Head-only checkpoint may initialize PEFT only through explicit fresh warm-start")
    result=head.load_state_dict(ck["adapter"],strict=not adding)
    if adding and (set(result.missing_keys)!={"answerability.weight","answerability.bias"} or result.unexpected_keys):
        raise ValueError("Unexpected warm-start status keys")
    if optimizer is not None:
        optimizer.load_state_dict(ck["optimizer"])
        if sampler is not None:
            sampler.restore(ck["sampler"],ck["step"],ck["targets"],stop=receipt_stop)
    if backend_profiles.has_bank_ancestry(ck["training"]):
        head._nexus_banktiles_anchor=True
    elif hasattr(head,"_nexus_banktiles_anchor"):
        delattr(head,"_nexus_banktiles_anchor")
    return ck["step"], ck["targets"]


def load_state(path,head,*,optimizer=None,configuration=None,base_model=None,allow_fixture=False,sampler=None,receipt_stop=None,w8_ready=False):
    from . import tied_w8,portable
    tied_w8.require_original(base_model)
    adapters.require_complete(base_model)
    if portable.derived_active(base_model):
        if optimizer is not None or configuration is not None or sampler is not None or w8_ready:adapters.require_training_source(base_model)
        portable.before_adapter_load(base_model)
    if w8_ready and (optimizer is not None or configuration is not None or allow_fixture or sampler is not None or base_model is None):
        raise ValueError("W8 preparation needs a checked nonfixture inference adapter")
    info,ck=read_checkpoint(path,allow_fixture)
    selected=apply_checkpoint(ck,head,optimizer=optimizer,configuration=configuration,base_model=base_model,sampler=sampler,allow_fixture=allow_fixture,receipt_stop=receipt_stop)
    if w8_ready:tied_w8.mark_adapter(base_model,head,info)
    if portable.derived_active(base_model):portable.mark_adapter(base_model,head,info,allow_fixture=allow_fixture)
    return selected


def warm_start(info,ck,head,base_model,sampler,source_run,*,allow_reader_change=False,receipt_stop=None):
    """Warm-start with weights only; always a fresh optimizer/run counter."""
    adapters.require_training_source(base_model)
    previous=adapters.Spec(**ck["training"].get("peft",{}))
    current=adapters.Spec(**adapters.metadata(base_model)[0])
    if previous.mode!="head" and previous!=current:
        raise ValueError("Warm-start PEFT profile differs; no silent cross-mode merge")
    if ck["training"].get("segments")!=SEGMENT_PROFILE:
        raise ValueError("Warm-start segment profile differs")
    prior_reader=reader_contract(ck["training"])
    if prior_reader!=head.reader_policy and not allow_reader_change:
        raise ValueError("Warm-start latent reader differs; explicitly select --reader-policy for a fresh run")
    prior_manifest=ck["training"].get("curriculum")
    if prior_manifest is not None:
        if sampler is None:
            raise ValueError("Grounded warm-start must preserve curriculum lineage")
        sampler.inherit(prior_manifest,ck["sampler"],ck["step"],ck["targets"],stop=receipt_stop)
    apply_checkpoint(ck,head,base_model=base_model,allow_new_status=True,allow_reader_change=allow_reader_change,
                     allow_head_to_peft=(previous.mode=="head" and current.mode!="head"))
    receipt=dict(run=source_run,step=ck["step"],sha256=info["sha256"],mode=previous.mode,
                sampler="inherited" if prior_manifest is not None else "legacy-untracked",
                reader_from=prior_reader,reader_to=head.reader_policy)
    if previous.rank_profile!=rank_profiles.UNIFORM or current.rank_profile!=rank_profiles.UNIFORM:
        receipt.update(rank_from=previous.rank_profile,rank_to=current.rank_profile)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",default=None)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--context",type=int,default=384)
    parser.add_argument("--max-steps",type=int,default=1000)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--seed",type=int,default=20261224)
    parser.add_argument("--deadline",help="ISO datetime with timezone, required for CUDA")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--warm-start",help="New run from verified adapter weights; source optimizer is never loaded")
    parser.add_argument("--curriculum",choices=("legacy","grounded-v2","grounded-v3","grounded-v4","grounded-v1"),default="legacy",help="Opt-in train-only target-token sampler and grounded fictional worlds")
    parser.add_argument("--real-target-share",type=int,default=60,help="Desired real supervised-token share for grounded-v2, 45..80")
    parser.add_argument("--retrieval-aux",type=float,default=0.,help="Opt-in marginal source-hop loss, weight 0..0.2; grounded-v2/source only")
    parser.add_argument("--teacher-kl",type=float,default=0.,help="Opt-in prior-to-final-mixture KL, 0..0.1, general no-context assistant positions only")
    parser.add_argument("--status-aux",type=float,default=0.,help="Opt-in diagnostic-only source status CE, 0..0.1, neutral paired grounded-v3/v4 source only")
    parser.add_argument("--counterfactual-aux",type=float,default=0.,help="Opt-in paired V4 state first-differing-token final-mixture margin, 0..0.1, source only")
    parser.add_argument("--depth-kl",type=float,default=0.,help="Opt-in detached current depth2 → shallow final-mixture KL, 0..0.1, requires depth2 mixed schedule; excludes computed state rows")
    parser.add_argument("--smoke",action="store_true",help="One functional step, no checkpoint (CUDA requires deadline)")
    parser.add_argument("--smoke-stop-run",help="Smoke only: read the named experimental run STOP marker without creating, locking, loading or resuming that run")
    parser.add_argument("--telemetry",action="store_true",help="Optional bounded local committed-run observations; no model promotion or benchmark")
    parser.add_argument("--mode",choices=("head","lora","qlora"),default="head")
    parser.add_argument("--lora-rank",type=int,default=8)
    parser.add_argument("--lora-alpha",type=float,default=16.)
    parser.add_argument("--lora-dropout",type=float,default=0.)
    parser.add_argument("--lora-targets",choices=("qv","attention","all"),default="all")
    parser.add_argument("--lora-last-layers",type=int,default=14)
    parser.add_argument("--lora-rank-profile",choices=rank_profiles.PROFILES,default=rank_profiles.UNIFORM,help="Explicit static balanced-Q/O profile only for rank8 alpha16 all targets; uniform default unchanged")
    parser.add_argument("--qlora-init",choices=adapters.INIT_PROFILES,default="standard",help="Optional fixed-Q residual low-rank init from checksum-verified original FP32 weights; expensive CPU preparation")
    parser.add_argument("--prepare-qlora",action="store_true",help="Prepare a separate CPU-derived NF4 artifact; no training")
    parser.add_argument("--copy-policy",choices=("all","source"),default="all",help="Opt-in source-only copy distribution")
    parser.add_argument("--reader-policy",choices=READER_POLICIES,default=None,help="Opt-in source-first latent hops; fresh default mixed-v1, warm-start inherits omitted profile")
    parser.add_argument("--refine-steps",type=int,choices=(0,1,2),default=2,help="Maximum latent FFN updates; 0 direct associative read, 1/2 tied updates")
    parser.add_argument("--refine-schedule",choices=("fixed","mixed-v1"),default="fixed",help="Opt-in deterministic mixed depth training, preserving resume/OOM semantics")
    parser.add_argument("--microbatch",type=int,default=None)
    parser.add_argument("--token-budget",type=int,default=1536)
    parser.add_argument("--query-chunk",type=int,default=32)
    parser.add_argument("--activation-checkpoint",action="store_true",help="Recompute each bounded query chunk instead of storing its activations")
    parser.add_argument("--head-precision",choices=("auto","fp32","bf16"),default="auto")
    parser.add_argument("--train-backend",choices=backend_profiles.TRAIN_BACKENDS,action=backend_profiles.SingleBackend,help="Explicit CPU FP32 StripeCE OR BankTiles; dense default unchanged")
    parser.add_argument("--stripe-tile",type=int,help="StripeCE only, 1..4096; defaults to 512")
    parser.add_argument("--bank-tile",type=int,help="BankTiles only, 1..4096; defaults to 512")
    parser.add_argument("--bank-ambiguity",choices=backend_profiles.BANK_AMBIGUITY,help="BankTiles only: reject default or explicit original dense fallback")
    parser.add_argument("--backbone-mode",choices=("auto","reference","grouped"),default="auto")
    parser.add_argument("--hidden-cache-mib",type=int,default=None,help="Exact FP32 natural-row hidden cache in host RAM; auto=256 MiB CUDA, 0 CPU")
    parser.add_argument("--vram-budget-mib",type=int,default=6144,help="Application-local PyTorch CUDA allocator ceiling; not GPU hardware settings")
    a=parser.parse_args()
    try:
        tile=backend_profiles.training_backend_options(a.train_backend,a.stripe_tile,a.device,a.head_precision,
            aux=any((a.retrieval_aux,a.teacher_kl,a.status_aux,a.counterfactual_aux,a.depth_kl)),prepare=a.prepare_qlora,bank_tile=a.bank_tile,bank_ambiguity=a.bank_ambiguity)
    except ValueError as exc:parser.error(str(exc))
    if a.smoke_stop_run is not None and (not a.smoke or a.prepare_qlora or a.run not in (None,a.smoke_stop_run)):
        parser.error("--smoke-stop-run requires an unambiguous smoke-only run anchor")
    if a.run is None:a.run="dec24-nexus"
    if a.telemetry and (a.smoke or a.prepare_qlora):parser.error("Telemetry is only for an actual isolated training run, never smoke or standalone preparation")
    reader_requested=a.reader_policy is not None
    a.reader_policy=a.reader_policy or LEGACY_READER
    if a.curriculum=="grounded-v1":
        print("Grounded-v1 CLI alias now selects the audited grounded-v2 recipe; old v1 checkpoints cannot resume.",flush=True)
        a.curriculum="grounded-v2"
    grounded=a.curriculum!="legacy"
    recipe={"grounded-v3":curriculum.V3_RECIPE,"grounded-v4":curriculum.V4_RECIPE}.get(a.curriculum,curriculum.RECIPE)
    try:
        step_depth(a.refine_steps,a.refine_schedule,1,a.seed)
        spec=adapters.Spec.create(a.mode,a.lora_rank,a.lora_alpha,a.lora_dropout,a.lora_targets,a.lora_last_layers,a.lora_rank_profile)
        adapters.validate_initialization(spec.mode,a.qlora_init)
    except (ValueError,TypeError) as exc:
        parser.error(str(exc))
    if a.warm_start and (a.resume or a.smoke or a.warm_start==a.run):
        parser.error("Warm-start requires a separate fresh run, not --resume or --smoke")
    if grounded and (a.context<256 or not 45<=a.real_target_share<=80):
        parser.error("Grounded curriculum requires context >=256 and real target share 45..80")
    if a.curriculum=="legacy" and a.real_target_share!=60:
        parser.error("--real-target-share applies only to grounded-v2")
    if not 0<=a.retrieval_aux<=.2 or (a.retrieval_aux and (not grounded or a.copy_policy!="source")):
        parser.error("Retrieval auxiliary requires grounded-v2/v3 and source, weight 0..0.2")
    if not 0<=a.teacher_kl<=.1:
        parser.error("Teacher KL weight must be 0..0.1")
    if not 0<=a.status_aux<=.1 or (a.status_aux and (recipe not in (curriculum.V3_RECIPE,curriculum.V4_RECIPE) or a.copy_policy!="source")):
        parser.error("Status auxiliary requires neutral paired grounded-v3/v4 source, weight 0..0.1")
    if not 0<=a.counterfactual_aux<=.1 or (a.counterfactual_aux and (recipe!=curriculum.V4_RECIPE or a.copy_policy!="source")):
        parser.error("Counterfactual auxiliary requires strict grounded-v4/source, weight 0..0.1")
    if not 0<=a.depth_kl<=.1 or (a.depth_kl and (a.refine_steps!=2 or a.refine_schedule!="mixed-v1")):
        parser.error("Depth consistency requires --refine-steps 2 --refine-schedule mixed-v1, weight 0..0.1")
    if a.reader_policy==SOURCE_READER and a.copy_policy!="source":
        parser.error("Source-first latent reader requires explicit source copy policy")
    if a.prepare_qlora:
        if a.device!="cpu" or a.smoke or a.resume or a.warm_start or a.curriculum!="legacy" or a.retrieval_aux or a.teacher_kl or a.status_aux or a.counterfactual_aux or a.depth_kl or a.reader_policy!=LEGACY_READER or a.qlora_init!="standard" or a.lora_rank_profile!=rank_profiles.UNIFORM or not 1<=a.threads<=8:
            parser.error("NF4 preparation is CPU-only, independent of training")
        try:end=datetime.fromisoformat(a.deadline) if a.deadline else None
        except ValueError:parser.error("Deadline must be a valid ISO datetime")
        if end is not None and end.tzinfo is None:parser.error("Deadline must include timezone")
        prep_stop=(lambda:datetime.now(MSK)>=end-timedelta(minutes=2)) if end is not None else None
        stop_kw={"stop":prep_stop} if prep_stop is not None else {}
        torch.set_num_threads(a.threads)
        from . import portable,nf4
        try:
            adapters.check_preparation(prep_stop,"before CPU NF4 preparation")
            if portable.available():
                net=portable.load(adapters.Spec.create("qlora"),**stop_kw)
                packed=[m for m in net.modules() if isinstance(m,nf4.NF4Linear)]
                cid=adapters.metadata(net)[1]
                print(f"Standalone NF4 cache verified: {len(packed)} matrices; {sum(m.packed_bytes for m in packed):,} bytes packed weights+scales; content {cid}",flush=True)
            else:
                net=frozen.load("cpu",**stop_kw)
                packed,cid=adapters.quantized(net,persist=True,**stop_kw)
                print(f"NF4 cache ready: {len(packed)} matrices; {sum(v['packed'].numel()+4*v['scales'].numel() for v in packed.values()):,} bytes packed weights+scales; content {cid}",flush=True)
        except adapters.PreparationCancelled as exc:parser.error(str(exc))
        return
    if a.microbatch is None:
        a.microbatch=1 if spec.mode!="head" else 2
    if spec.mode!="head" and a.hidden_cache_mib not in (0,None):
        parser.error("Frozen hidden cache is invalid while LoRA parameters train")
    if not 1<=a.threads<=8 or not 1<=a.batch<=16 or not 128<=a.context<=8192 or not 1<=a.max_steps<=100000 or not 0<a.lr<=0.01:
        parser.error("Unsupported training geometry")
    try:end=datetime.fromisoformat(a.deadline) if a.deadline else None
    except ValueError:parser.error("Deadline must be a valid ISO datetime")
    if end is not None and end.tzinfo is None:
        parser.error("Deadline must include timezone")
    if a.device=="cuda" and (end is None or not torch.cuda.is_available()):
        parser.error("CUDA training needs an explicit deadline and available CUDA")
    if a.smoke and a.resume:
        parser.error("A functional smoke cannot resume")
    if not 1<=a.microbatch<=16 or not 128<=a.token_budget<=8192 or not 4<=a.query_chunk<=128:
        parser.error("Unsupported execution geometry")
    if a.hidden_cache_mib is not None and not 0<=a.hidden_cache_mib<=1024:
        parser.error("Host hidden cache must be 0..1024 MiB")
    if a.device=="cpu" and a.head_precision=="bf16":
        parser.error("Use FP32 Nexus head on CPU")
    execution=Execution(a.microbatch,a.token_budget,a.query_chunk,a.activation_checkpoint,
                        ("bf16" if a.device=="cuda" else "fp32") if a.head_precision=="auto" else a.head_precision,
                        ("grouped" if a.device=="cuda" else "reference") if a.backbone_mode=="auto" else a.backbone_mode)
    execution.peft_train=spec.mode!="head"
    execution.retrieval_weight=a.retrieval_aux
    execution.teacher_weight=a.teacher_kl
    execution.status_weight=a.status_aux
    execution.counterfactual_weight=a.counterfactual_aux
    execution.depth_weight=a.depth_kl
    def time_left():
        return end is None or datetime.now(MSK) < end-timedelta(minutes=2)
    if not time_left():
        parser.error("Deadline reached")
    torch.set_num_threads(a.threads)
    backend=None
    step_fn=optimize_step
    bank_usage=None
    bank_usage_total=None
    bank_attempt=None
    bank_ambiguity_error=()
    bank_backward_error=()
    if tile is not None:
        try:
            if a.train_backend==backend_profiles.BANK_BACKEND:
                backend=backend_profiles.bank_profile(tile,backend_profiles.bank_ambiguity_option(a.bank_ambiguity),str(torch.__version__),torch.get_num_threads(),backend_profiles.bank_runtime_identity(torch))
            else:backend=backend_profiles.stripe_profile(tile,str(torch.__version__),torch.get_num_threads())
            backend_runtime_contract(backend)
        except (ValueError,OSError,RuntimeError) as exc:parser.error(str(exc))
        if backend["name"]==backend_profiles.BANK_BACKEND:
            from .bank_tiles import optimize_step_banktiles,Usage,BankTilesRefusal,NonfiniteBankVJP
            bank_ambiguity_error=(BankTilesRefusal,NonfiniteBankVJP)
            bank_backward_error=NonfiniteBankVJP
            bank_usage_total=Usage().report()
            def step_bank(*args,**kwargs):
                nonlocal bank_usage
                bank_usage=Usage()
                return optimize_step_banktiles(*args,**kwargs,tile=tile,ambiguity=backend["ambiguity"],usage=bank_usage)
            step_fn=step_bank
            print(f"Experimental training backend {backend['name']} | source tile {tile} | ambiguity={backend['ambiguity']} | CPU FP32; original dense fallback can require full native storage; no total-RAM or speed claim",flush=True)
        else:
            from .stripe_ce import optimize_step_stripe
            step_fn=partial(optimize_step_stripe,tile=tile)
            print(f"Experimental training backend {backend['name']} | tile {tile} | CPU FP32; no total-RAM or speed claim",flush=True)
    torch.manual_seed(a.seed)
    path=directory(a.smoke_stop_run if a.smoke_stop_run is not None else a.run)
    def preparation_stop():
        if not time_left():return True
        # Unnamed manual smoke remains independent of historical runs. The doctor
        # always supplies a named read-only anchor; never create it or open STOP.
        if a.smoke and a.smoke_stop_run is None:return False
        try:(path/"STOP").lstat()
        except FileNotFoundError:return False
        return True
    if preparation_stop():parser.error("Deadline/STOP before model preparation")
    if not a.smoke:
        # Fast preflight only. Acquire/create a run after both weights and data
        # validate; the locked recheck still closes the race with other starts.
        if a.resume and not (path/"latest.json").is_file():
            parser.error("No resumable checkpoint")
        if not a.resume and (path/"latest.json").is_file():
            parser.error("Run already has a checkpoint; choose --resume or another run")
        if a.resume:
            try:previous_backend=backend_profiles.training_backend_contract(adapter_info(path)["training"])
            except (ValueError,OSError,KeyError,TypeError) as exc:parser.error(str(exc))
            if previous_backend!=backend:
                parser.error("Resume training backend/tile/ambiguity/Torch/threads differs from saved profile; use matching options or a fresh warm-start")
    sampler=None;source=None;warm_info=None;warm_ck=None;warm_mode=None
    if not a.smoke:
        # Only the canonical train split, and check its actual file SHA before
        # expensive model loading. Never discover other datasets as fallback.
        if (TRAIN/"manifest.json").is_symlink():
            raise ValueError("Unsafe train manifest")
        rows,fingerprint=prepared(TRAIN,"train")
        if fingerprint!=frozen.TRAIN_SHA:
            raise ValueError("Unexpected corpus")
        all_source=[(row["ids"],row["resp_start"]) for row in rows]
        del rows
        source=[row for row in all_source if len(row[0])-1<=a.context]
        if not source:raise ValueError("No rows fit")
        if grounded:
            sampler=curriculum.Sampler(all_source,fingerprint,a.context,a.seed,a.real_target_share,recipe=recipe)
            if a.resume:
                previous=adapter_info(path)["training"].get("curriculum")
                sampler.adopt_compatible_manifest(previous)
        del all_source
        if not time_left():
            parser.error("Deadline reached while verifying train corpus")
    if a.warm_start:
        warm_path=directory(a.warm_start)
        if warm_path.name.lower().startswith(("qa_","do_not_use","fixture_")):
            parser.error("QA artifacts cannot be warm-start sources")
        warm_info,warm_ck=read_checkpoint(warm_path)
        prior_backend=backend_profiles.training_backend_contract(warm_ck["training"])
        if prior_backend is not None and a.train_backend is None:
            parser.error("StripeCE/BankTiles warm-start requires explicit target --train-backend (fresh optimizer only)")
        if prior_backend is not None and backend is not None and {prior_backend["name"],backend["name"]}=={backend_profiles.STRIPE_BACKEND,backend_profiles.BANK_BACKEND}:
            parser.error("Direct StripeCE/BankTiles warm-start combination is unverified; use a dense source and separate fresh run")
        if backend is not None and backend["name"]==backend_profiles.STRIPE_BACKEND and backend_profiles.has_bank_ancestry(warm_ck["training"]):
            parser.error("StripeCE warm-start from BankTiles ancestry is not verified")
        if backend is not None and backend["name"]==backend_profiles.BANK_BACKEND and backend_profiles.has_stripe_ancestry(warm_ck["training"]):
            parser.error("BankTiles warm-start from StripeCE ancestry is not verified")
        if not reader_requested:a.reader_policy=reader_contract(warm_ck["training"])
        if a.reader_policy==SOURCE_READER and a.copy_policy!="source":
            parser.error("Inherited/selected source-first reader requires --copy-policy source")
        warm_spec=adapters.Spec(**warm_ck["training"].get("peft",{}))
        warm_mode=warm_spec.mode
        if warm_mode!="head" and (warm_spec!=spec or a.qlora_init!="standard"):
            parser.error("PEFT warm-start requires identical profile and no new initialization")
    if a.device=="cuda":
        configure_cuda(a.vram_budget_mib)
    init="standard" if a.resume or (warm_mode is not None and warm_mode!="head") else a.qlora_init
    if init!="standard":
        print("QLoRA fixed-Q residual initialization from verified original CPU matrices; one layer at a time.",flush=True)
    try:
        base=frozen.load_for(spec,a.device,persist_quant=(not a.smoke),training=True,
            initialization=init,init_seed=a.seed,stop=preparation_stop)
    except adapters.PreparationCancelled as exc:parser.error(str(exc))
    if preparation_stop():
        parser.error("Deadline/STOP reached during model preparation")
    frozen.prepare_projection(base)
    head=NexusHead(copy_policy=a.copy_policy,refine_steps=a.refine_steps,answerability=bool(a.status_aux),reader_policy=a.reader_policy).to(a.device)
    if backend is not None:
        try:backend_model_contract(base,head)
        except (ValueError,TypeError,AttributeError) as exc:parser.error(str(exc))
        if backend["name"]==backend_profiles.BANK_BACKEND:head._nexus_banktiles_anchor=True
    trainable=list(head.parameters())+adapters.trainable(base)
    optimizer=torch.optim.AdamW(trainable,lr=a.lr,betas=(.9,.98),weight_decay=.01,
                                fused=True if a.device=="cuda" else None)
    profile,quant_id=adapters.metadata(base)
    print("Execution: "+execution.summary(),flush=True)
    print(f"PEFT: {spec.mode} | backbone adapter params {sum(p.numel() for p in adapters.trainable(base)):,}",flush=True)
    config=dict(dataset=frozen.TRAIN_SHA,recipe="sft-v2+records-v3",seed=a.seed,batch=a.batch,context=a.context,lr=a.lr,head_precision=execution.head_precision,backbone=execution.backbone_mode,peft=profile,quantized=quant_id,residual=adapters.residual_id(base),segments=SEGMENT_PROFILE,geometry=execution.geometry(),copy_policy=a.copy_policy,refine_steps=a.refine_steps,refine_schedule=a.refine_schedule,qlora_init=a.qlora_init)
    if backend is not None:config["training_backend"]=backend
    static_map=adapters.rank_manifest(base)
    if static_map is not None:
        config["rank_map"]=static_map
        config["rank_optimizer_order"]=adapters.rank_optimizer_order(base,head,optimizer)
        print(f"Static LoRA {static_map['profile']} | {len(static_map['sites'])} exact sites | {static_map['trainable_params']:,} vs {static_map['uniform_trainable_params']:,} uniform adapter params | map {static_map['sha256']}",flush=True)
    if a.reader_policy!=LEGACY_READER:config["reader_policy"]=a.reader_policy
    if sampler is not None:
        config["recipe"]="sft-v2+"+sampler.manifest["recipe"]
        config["curriculum"]=sampler.manifest
    if a.retrieval_aux:
        config["retrieval_supervision"]=dict(profile=grounding.PROFILE,weight=a.retrieval_aux,
            implementation_sha=grounding.implementation_sha())
    if a.teacher_kl:
        config["teacher_retention"]=dict(profile=retention.PROFILE,weight=a.teacher_kl,
            implementation_sha=retention.implementation_sha(),prior="nf4-pinned-prior" if spec.mode=="qlora" else "dense-pilot20-prior",
            position_limit=retention.POSITION_LIMIT,chunk=retention.CHUNK,scope="general-no-context",anchor="replaced")
    if a.status_aux:
        config["answerability_supervision"]=dict(profile=answerability.PROFILE,weight=a.status_aux,implementation_sha=answerability.implementation_sha(),classes=list(answerability.CLASSES),scope="paired-grounded-v3",diagnostic_only=True)
    if a.counterfactual_aux:
        config["counterfactual_supervision"]=dict(profile=counterfactual.PROFILE,weight=a.counterfactual_aux,margin=counterfactual.MARGIN,scope=counterfactual.SCOPE,implementation_sha=counterfactual.implementation_sha())
    if a.depth_kl:
        config["depth_consistency"]=dict(profile=depth_consistency.PROFILE,weight=a.depth_kl,teacher="current-shared-detached",teacher_depth=2,
            scope=depth_consistency.SCOPE,position_limit=depth_consistency.POSITION_LIMIT,chunk=depth_consistency.CHUNK,implementation_sha=depth_consistency.implementation_sha())
    if a.warm_start:
        config["warm_start"]=warm_start(warm_info,warm_ck,head,base,sampler,a.warm_start,allow_reader_change=reader_requested,receipt_stop=preparation_stop)
        receipt=config["warm_start"]
        if prior_backend is not None or backend is not None:
            receipt.update(backend_from=prior_backend or backend_profiles.DENSE_BACKEND,
                           backend_to=backend or backend_profiles.DENSE_BACKEND)
        if backend_profiles.has_bank_ancestry(warm_ck["training"]):
            receipt["bank_ancestry"]=True
        if backend_profiles.has_stripe_ancestry(warm_ck["training"]):
            receipt["stripe_ancestry"]=True
        if backend is not None and backend["name"]==backend_profiles.BANK_BACKEND:head._nexus_banktiles_anchor=True
        elif backend_profiles.has_bank_ancestry(warm_ck["training"]):
            # Even fresh dense warm-start weights retain BankTiles provenance
            # until a separately reviewed Tempo compatibility contract.
            head._nexus_banktiles_anchor=True
        if receipt["reader_from"]!=receipt["reader_to"]:
            print(f"Explicit fresh reader profile: {receipt['reader_from']} -> {receipt['reader_to']}",flush=True)
        del warm_ck,warm_info
        print("Warm-started verified adapter weights; optimizer and run step initialized fresh.",flush=True)
    if a.smoke:
        # Ordinary correctness smoke: one short row, no persistent changes.
        retrieval_metadata=status_metadata=None
        if grounded:
            smoke_recipe=curriculum.V3_RECIPE if recipe==curriculum.V4_RECIPE else recipe
            row,meta=grounded_smoke_row(a.seed,min(a.context,3072) if a.device=="cuda" else 256,
                need_long=a.context>=3072 and a.device=="cuda",need_retrieval=bool(a.retrieval_aux),need_status=bool(a.status_aux),recipe=smoke_recipe)
            if a.status_aux:
                status_metadata=(meta["status"],)
                if a.retrieval_aux:retrieval_metadata=(meta["retrieval"],)
            elif a.retrieval_aux:retrieval_metadata=(meta,)
        else:
            row=procedural(random.Random(721),min(a.context,3072) if a.device=="cuda" else 128)
        if a.context>=3072 and a.device=="cuda" and len(row[0])-1<=2048:
            raise RuntimeError("Extended smoke failed to build a genuinely long input")
        started=time.monotonic()
        smoke_rows=[row];pure=[False] if recipe==curriculum.V4_RECIPE else None
        cfm=[None] if a.counterfactual_aux else None
        if recipe==curriculum.V4_RECIPE:
            choice=state_mix.smoke_choice(a.seed,a.context);computed=choice.row
            if retention.prepare_batch([computed]).total_positions:
                raise RuntimeError("State reasoning must not receive frozen-teacher targets")
            smoke_rows.append(computed);pure.append(True)
            if cfm is not None:cfm.append(counterfactual.annotate(choice))
            if retrieval_metadata is not None:retrieval_metadata+=(None,)
            if status_metadata is not None:status_metadata+=(None,)
            print(f"Verified state smoke: {len(computed[0])-computed[1]-2} numeric supervised tokens, no auxiliary labels.",flush=True)
        if a.teacher_kl:
            prefix=frozen.prompt("Give a short greeting.")
            answer=frozen.TOKEN.encode("Hello.").ids
            smoke_rows.append((prefix+answer+[7376,30001],len(prefix)))
            if pure is not None:pure.append(False)
            if cfm is not None:cfm.append(None)
            if retrieval_metadata is not None:retrieval_metadata+= (None,)
            if status_metadata is not None:status_metadata+=(None,)
        if a.depth_kl:
            # Exercise the actual shallow branch (teacher stays explicit
            # depth2) even when the mixed schedule's first step is depth2.
            head.set_refine_steps(1)
        try:
            loss,count=step_fn(base,head,optimizer,smoke_rows,a.device,execution,stop=preparation_stop,retrieval_metadata=retrieval_metadata,status_metadata=status_metadata,nll_only=tuple(pure) if pure is not None else None,counterfactual_metadata=tuple(cfm) if cfm is not None else None)
        except StepCancelled:parser.error("Deadline/STOP during functional smoke; no run checkpoint saved")
        except bank_ambiguity_error as exc:
            parser.error(f"{exc}; no smoke checkpoint saved; explicit dense-fallback is a different fresh profile")
        if bank_usage is not None:print("BankTiles smoke dispatch (attempted, may include replay): "+json.dumps(bank_usage.report(),sort_keys=True),flush=True)
        if a.depth_kl:
            if not 1<=execution.last_depth_positions<=depth_consistency.POSITION_LIMIT:
                raise RuntimeError("Depth consistency smoke had no eligible shallow content queries")
            print(f"Verified shallow consistency smoke: {execution.last_depth_positions} content queries, detached depth2 teacher.",flush=True)
        if a.counterfactual_aux and execution.last_counterfactual_rows!=1:raise RuntimeError("State smoke did not exercise one counterfactual pair label")
        if pure is not None and execution.last_nll_only_rows!=1:raise RuntimeError("State smoke did not apply exact NLL-only mask")
        if a.device=="cuda":
            torch.cuda.synchronize()
            if datetime.now(MSK).hour>=23 or datetime.now(MSK).hour<10:
                delay=(time.monotonic()-started)*(1/.60-1)
                while delay>0 and not preparation_stop():
                    sleep=min(delay,1.0);time.sleep(sleep);delay-=sleep
        if preparation_stop():parser.error("Deadline/STOP during/after functional smoke; no run checkpoint saved")
        assert count>0 and all(p.grad is None for p in base.parameters() if not p.requires_grad)
        if a.retrieval_aux and execution.last_retrieval_groups<1:
            raise RuntimeError("Retrieval smoke had no aligned evidence labels")
        if a.teacher_kl and execution.last_teacher_positions<1:
            raise RuntimeError("Teacher smoke had no general replay positions")
        if a.status_aux and execution.last_status_rows<1:
            raise RuntimeError("Status smoke had no neutral paired source labels")
        if spec.mode!="head":
            assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in adapters.trainable(base))
            assert any(isinstance(m,adapters.LoRALinear) and m.B.abs().sum().item()>0 for m in base.modules())
        print(f"PASS: Pilot20 source weights frozen, finite {spec.mode} forward/backward, isolated adapter update.",flush=True)
        return
    if preparation_stop():
        parser.error("Deadline/STOP reached before run creation")
    import psutil
    requested=(256 if a.device=="cuda" else 0) if a.hidden_cache_mib is None else a.hidden_cache_mib
    host_cap=min(requested*1024**2,max(0,psutil.virtual_memory().available-1024**3))
    execution.hidden_cache=HiddenCache(source,host_cap) if host_cap and spec.mode=="head" else None
    print("Final execution: "+execution.summary(),flush=True)
    try:
        run_lock=open_run(path,a.resume)
    except (ValueError,RuntimeError) as exc:
        parser.error(str(exc))
    with run_lock:
        if sampler is not None:
            manpath=path/"curriculum.json"
            if manpath.is_symlink():raise ValueError("Unsafe curriculum manifest path")
            if manpath.is_file():
                if json.loads(manpath.read_text(encoding="utf-8"))!=sampler.manifest:
                    raise ValueError("Run's curriculum manifest differs")
            elif a.resume:
                raise ValueError("Grounded resume lacks its curriculum manifest")
            else:
                json_state(manpath,sampler.manifest)
        if a.resume:
            existing=adapter_info(path)["training"]
            adopt_n6_aux(config,existing)
            if "warm_start" in existing:
                config["warm_start"]=existing["warm_start"]
            saved_geometry=existing.get("geometry")
            if saved_geometry is None:
                raise ValueError("Old training geometry is unpinned; start a fresh run")
            execution.restore_geometry(saved_geometry)
            config["geometry"]=execution.geometry()
            print("Restored effective execution: "+execution.summary(),flush=True)
            step,targets=load_state(path,head,optimizer=optimizer,configuration=config,base_model=base,sampler=sampler,receipt_stop=preparation_stop)
        else:
            step=targets=0
        saved=step
        next_save=time.monotonic()+300
        print(f"Nexus train | {len(source)} verified local rows | trainable {sum(p.numel() for p in trainable):,} | step {step}",flush=True)
        telemetry_session=None
        if a.telemetry:
            from .telemetry import open_session
            telemetry_session=open_session(path,config,a.device,a.max_steps,end,step,targets,sampler)
        terminal_reason="error"
        def stop_reason(fallback):
            if (path/"STOP").exists() or (path/"STOP").is_symlink():return "stop_file"
            if not time_left():return "deadline"
            return fallback
        try:
            in_step=False
            finish_reason=None
            try:
                while step<a.max_steps and not preparation_stop():
                    active_start=time.monotonic()
                    if sampler is not None:
                        def meta(record,row):return dict(retrieval=grounding.annotate(record,row) if a.retrieval_aux else None,status=answerability.annotate(record,row))
                        annotator=meta if a.status_aux else (grounding.annotate if a.retrieval_aux else None)
                        plan=sampler.plan(a.batch,step+1,annotator=annotator,counterfactual_enabled=bool(a.counterfactual_aux))
                        if plan is None:
                            print("Grounded curriculum exhausted eligible natural pass; stopping without repeated real rows.",flush=True)
                            finish_reason="corpus_exhausted"
                            break
                        rows=plan.rows
                    else:
                        plan=None
                        rows=batch_rows(source,step+1,a.seed,a.batch,a.context)
                    in_step=True
                    # Reproducible adapter dropout starting point across resume. Shape
                    # changes on OOM can still change individual dropout mask layout.
                    if spec.mode!="head":
                        torch.manual_seed(a.seed+(step+1)*7919)
                    head.set_refine_steps(step_depth(a.refine_steps,a.refine_schedule,step+1,a.seed))
                    rm=sm=None
                    if plan is not None:
                        if a.status_aux:
                            sm=tuple(m["status"] if m is not None else None for m in plan.annotations)
                            if a.retrieval_aux:rm=tuple(m["retrieval"] if m is not None else None for m in plan.annotations)
                        elif a.retrieval_aux:rm=plan.annotations
                        if a.counterfactual_aux:sampler.verify_counterfactual_plan(plan)
                    loss,count=step_fn(base,head,optimizer,rows,a.device,execution,stop=preparation_stop,retrieval_metadata=rm,status_metadata=sm,nll_only=plan.nll_only if plan is not None and plan.nll_only else None,counterfactual_metadata=plan.counterfactual_annotations if plan is not None and a.counterfactual_aux else None)
                    if a.device=="cuda":
                        torch.cuda.synchronize()
                    if sampler is not None:
                        sampler.commit(plan,count)
                    step+=1
                    targets+=count
                    in_step=False
                    if bank_usage_total is not None:
                        if bank_usage is None:raise RuntimeError("Missing BankTiles per-step dispatch receipt")
                        usage=bank_usage.report()
                        for k in bank_usage_total:bank_usage_total[k]+=usage[k]
                    if telemetry_session is not None:
                        committed_hour=datetime.now(MSK).hour
                        telemetry_session.committed(step,targets,rows,count,loss,head.refine_steps,
                            a.device=="cuda" and (committed_hour>=23 or committed_hour<10),time.monotonic()-active_start,sampler,
                            **({"bank_usage":usage} if bank_usage_total is not None else {}))
                    if step==1 or step%25==0:
                        extra=f" | retrieval groups {execution.last_retrieval_groups}" if a.retrieval_aux else ""
                        if a.teacher_kl:extra+=f" | teacher positions {execution.last_teacher_positions}"
                        if a.status_aux:extra+=f" | status rows {execution.last_status_rows} (supported/missing/conflict {execution.last_status_classes})"
                        if bank_usage_total is not None:extra+=f" | BankTiles dispatch calls tiled={bank_usage_total['tiled_calls']} dense={bank_usage_total['fallback_calls']} ambiguous rows={bank_usage_total['ambiguous_rows']} conditioning rows={bank_usage_total['conditioning_rows']} (incl replay)"
                        if recipe==curriculum.V4_RECIPE:extra+=f" | state response rows {execution.last_nll_only_rows}"
                        if a.counterfactual_aux:extra+=f" | counterfactual rows {execution.last_counterfactual_rows}"
                        if a.depth_kl:extra+=f" | shallow consistency positions {execution.last_depth_positions}"
                        label="train objective" if a.retrieval_aux or a.teacher_kl or a.status_aux or a.counterfactual_aux or a.depth_kl else "train loss"
                        print(f"step {step} | assistant targets {targets} | {label} {loss:.4f} | refine {head.refine_steps}/{a.refine_steps}"+extra,flush=True)
                        if sampler is not None:print(sampler.summary(),flush=True)
                    now=time.monotonic()
                    if now>=next_save:
                        config['geometry']=execution.geometry()
                        save_state(path,head,optimizer,config,step,targets,base_model=base,sampler=sampler)
                        saved=step
                        if telemetry_session is not None:telemetry_session.checkpoint()
                        next_save=now+300
                    # Quiet schedule: local process duty cycle, no driver/fan/clock changes.
                    hour=datetime.now(MSK).hour
                    if a.device=="cuda" and (hour>=23 or hour<10):
                        delay=(now-active_start)*(1/.60-1)
                        while delay>0 and not preparation_stop():
                            sleep=min(delay,1.0)
                            time.sleep(sleep)
                            delay-=sleep
            except StepCancelled:
                # The engine cancelled before touching optimizer state. Save the last
                # complete step, if newer than the existing durable snapshot.
                in_step=False
                finish_reason=stop_reason("step_cancelled")
                if bank_usage is not None:bank_attempt=bank_usage.report()
                print("Deadline/STOP reached between partial computations; no partial update saved.",flush=True)
            except bank_ambiguity_error as exc:
                # The isolated BankTiles wrapper has rejected before the
                # optimizer, cleared partial grads and restored CPU RNG.
                in_step=False;finish_reason="bank_backward_refused" if isinstance(exc,bank_backward_error) else "bank_guard_refused"
                bank_attempt=bank_usage.report()
                print(f"{exc}; no partial update committed. Preserving last complete step.",flush=True)
            except KeyboardInterrupt:
                if in_step:
                    terminal_reason="interrupted_in_step"
                    print("Interrupted inside an update; preserving the last durable snapshot.",flush=True)
                    return
                finish_reason="interrupted"
                print("Interrupted between updates.",flush=True)
            if step>saved:
                config['geometry']=execution.geometry()
                save_state(path,head,optimizer,config,step,targets,base_model=base,sampler=sampler)
                if telemetry_session is not None:telemetry_session.checkpoint()
            if sampler is not None:print(sampler.summary(),flush=True)
            if bank_usage_total is not None:
                print("BankTiles committed-step dispatch observations (incl replay; not unique rows): "+json.dumps(bank_usage_total,sort_keys=True),flush=True)
                if bank_attempt is not None:print("BankTiles aborted-step dispatch observations: "+json.dumps(bank_attempt,sort_keys=True),flush=True)
            print(f"Stopped at step {step}; adapter only; original source weights untouched.",flush=True)
            terminal_reason=finish_reason or ("max_steps" if step>=a.max_steps else stop_reason("step_cancelled"))
        finally:
            if telemetry_session is not None:telemetry_session.finish(terminal_reason,**({"bank_attempt":bank_attempt} if bank_usage_total is not None else {}))
        if terminal_reason=="bank_guard_refused":parser.error("BankTiles strict numerical guard refused; no partial update. Last complete checkpoint preserved; use a NEW explicit dense-fallback run if desired")
        if terminal_reason=="bank_backward_refused":parser.error("BankTiles nonfinite backward refused; no partial update or dense retry. Last complete checkpoint preserved")


if __name__=="__main__":
    main()
