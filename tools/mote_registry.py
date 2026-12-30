"""Explicit CPU check registry. A suite is never discovered from arbitrary plugins."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Check:
    name: str
    where: str
    args: tuple
    # Compile a sibling C file into the .so path expected by the vendored loader.
    builds: tuple = ()

def test(label, where, *args, builds=()):
    return Check(label, where, args, builds)

@dataclass(frozen=True)
class Module:
    deps: tuple
    checks: tuple
    outside: str = ""

T = ("torch", "numpy")
N = ("numpy",)
MODULES = {
    "MoteGPT-Native": Module(T, (
        test("Native microdecoder: causality + projected gradients", ".", "suite", "motegpt_micro.test_micro"),
        test("Nano1M: real forward + backward on random IDs", ".", "native"),
        test("Maintained native inference: cache lifetime, parity and rollover", ".", "suite", "test_native_inference"),
        test("Nexus RC: cache ownership, holdout and lifecycle guards", ".", "suite", "nexus.test_rc_hardening"),
    ), "Nexus/Pilot20 runs require the original pinned tokenizer, model assets and release receipts."),
    "MoteTrain": Module(("torch",), (
        test("Streamed NF4 forward + input VJP", ".", "tile"),
        test("C tile decoder: exact tiles, gradients and mutation guards", ".", "suite", "tests",
             builds=(("decode.c", "decode.so"),)),
    )),
    "MoteDirect": Module(T, (
        test("Packed INT4 projection reference", "int4", "packed"),
        test("C INT4 GEMV: scalar/auto, numerical oracle and guards", "int4", "suite", "test_direct",
             builds=(("direct.c", "direct.so"),)),
        test("C NF4 GEMV: scalar/auto, fallback and guards", "nf4", "suite", "test_nf4",
             builds=(("nf4_direct.c", "nf4_direct.so"),)),
    ), "Whole-checkpoint T1 playback requires the separate pinned weights; no speed benchmark is run."),
    "MoteReason": Module(T, (
        test("Explicit-depth routing: non-neural fixture", "effort", "suite", "test_source"),
        test("Pointer loop: exact depth, shared gradients, synthetic save/reload", "pointer", "suite", "test_pointer"),
    ), "Trained pointer replay requires pointer_results weights; routing fixtures do not measure reasoning quality."),
    "MoteMemory": Module(N, (
        test("Hashed memory: features, probabilities and gradients", ".", "suite", "test_motememory"),
    )),
    "MoteGPT-PEFT-Research": Module(("torch",), (
        test("LoRA anchor: gradient and projection oracles", "anchor", "scripts", "test_anchor.py", "test_prox.py"),
        test("LoRA anchor: finite-value and rank guards", "anchor", "scripts", "test_anchor_edge.py", "test_prox_edge.py"),
    ), "PrefixVJP needs the exact MoteGPT-Next/RC5 source release and receipts; it is not silently substituted."),
    "MoteFrontier": Module(N, (
        test("Curriculum and verifier; local HTTP mock (not a model)", ".", "suite", "test_frontier"),
        test("Evolve: source-only selection, transaction and checkpoint checks", "evolve", "suite",
             "tests.Tests.test_oracle", "tests.Tests.test_split", "tests.Tests.test_select",
             "tests.Tests.test_checkpoint", "tests.Tests.test_gate", "tests.Tests.test_nonfinite_update_rollback",
             "tests.Tests.test_paired_identity", "tests.Tests.test_capacity_import_isolated"),
    ), "Evolve archived evidence/replay receipts are not included; those three tests require the original artifacts."),
    "MoteEval": Module((), (
        test("Strict scorer + loopback endpoint validation", ".", "suite", "test_source"),
    ), "No benchmark answers, live model or MERA evaluation are bundled."),
}
