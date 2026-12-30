"""Dense reference training step for the isolated MoteGPT RC.

Same forward, backward, clipping and Adam step as nexus.engine. Public entry
assumes a single training thread/device, stock AdamW, no user hooks that mutate
model state, and no unrelated concurrent use of the process Torch RNG. Before
the optimizer begins, errors discard transient grads, rewind Torch RNG and
restore the caller's execution settings. After that boundary, never retry in
place: discard model and optimizer, reload the last verified disk checkpoint.
This module is not a replacement backend for FlatReplay, StripeCE or BankTiles.
"""
from contextlib import nullcontext
import torch
from .cpu_head_cache import CPUHeadCache
from . import engine

PROFILE = "dense-step-rc2"


class UnusableTrainingState(RuntimeError):
    """Optimizer update started but did not complete successfully."""


class _Boundary:
    """Only the public methods the pinned native dense step needs."""
    def __init__(self, opt):
        self._opt = opt
        self.param_groups = opt.param_groups
        self.started = False
        self.active = None

    def zero_grad(self, *, set_to_none):
        return self._opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        if self.started:
            raise RuntimeError("Attempted a second optimizer update")
        self.started = True
        self.active = {i for i,p in enumerate(self.param_groups[0]["params"]) if p.grad is not None}
        return self._opt.step()


def optimize_step(base, head, optimizer, rows, device, execution=None, stop=None,
                  *, retrieval_metadata=None, status_metadata=None,
                  nll_only=None, counterfactual_metadata=None):
    if device not in ("cpu", "cuda"):
        raise ValueError("RC expects an explicit 'cpu' or 'cuda' device")
    if type(optimizer) is not torch.optim.AdamW:
        raise ValueError("RC requires the native AdamW optimizer")
    if any(getattr(x, "_nexus_rc_unusable", False) for x in (optimizer, head, base)):
        raise UnusableTrainingState("Discard the failed in-memory run and reload the last verified checkpoint")

    # Native safety checks below continue to validate A/B, tied/frozen leaves,
    # storage aliases, source lineage and (where applicable) rank profile.
    head_params = tuple(head.parameters())
    if not head_params or any(not p.requires_grad for p in head_params):
        raise ValueError("RC requires the complete trainable Nexus head")
    factors = tuple(p for p in base.parameters() if p.requires_grad) if base is not None else ()
    expected = (*head_params, *factors)
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    if (len(optimizer.param_groups) != 1 or len(actual) != len(expected)
            or len({id(p) for p in actual}) != len(actual)
            or any(p is not q for p, q in zip(actual, expected))):
        raise ValueError("Optimizer must own every trainable head/adapter leaf exactly once in canonical order, in one group")
    if any(p.device.type != device or (device == "cuda" and p.device.index != torch.cuda.current_device()) for p in actual):
        raise ValueError("All optimizer parameters must be on the selected single device")
    if execution is None:
        execution = engine.Execution()
    if type(execution) is not engine.Execution:
        raise ValueError("RC requires native dense Execution")
    prior=getattr(optimizer,"_nexus_rc_active_slots",None)
    current={i for i,p in enumerate(actual) if p in optimizer.state}
    if prior is None:
        if current or optimizer.state:raise ValueError("Existing AdamW state has no RC slot history")
        prior=()
    if type(prior) is not tuple or any(type(i) is not int or not 0<=i<len(actual) for i in prior) or tuple(sorted(set(prior)))!=prior or current!=set(prior) or len(optimizer.state)!=len(current):
        raise ValueError("AdamW active-slot history differs before update; discard/reload checkpoint")
    state_before = vars(execution).copy()
    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state() if device == "cuda" else None
    boundary = _Boundary(optimizer)
    try:
        cache=execution.hidden_cache
        if cache is not None and type(cache) is not CPUHeadCache:
            raise ValueError("RC refuses legacy or foreign hidden caches")
        with cache.step(base,execution,device) if cache is not None else nullcontext():
            result=engine.optimize_step(base, head, boundary, rows, device, execution, stop,
                                        retrieval_metadata=retrieval_metadata, status_metadata=status_metadata,
                                        nll_only=nll_only, counterfactual_metadata=counterfactual_metadata)
        if boundary.active is None or not boundary.started:raise RuntimeError("Missing optimizer commit evidence")
        expected_slots=set(prior)|boundary.active
        observed={i for i,p in enumerate(actual) if p in optimizer.state}
        if observed!=expected_slots or len(optimizer.state)!=len(observed):
            raise RuntimeError("AdamW active-slot coverage changed during update")
        optimizer._nexus_rc_active_slots=tuple(sorted(expected_slots))
        return result
    except BaseException as exc:
        # Directly dropping temporary gradients allocates no new tensors.
        for p in expected:
            p.grad = None
        if boundary.started:
            for obj in (optimizer, head, base):
                if obj is not None:
                    obj._nexus_rc_unusable = True
            raise UnusableTrainingState("Optimizer update started: do not save or retry this in-memory run; reload last verified checkpoint") from exc
        torch.set_rng_state(cpu_before)
        if cuda_before is not None:
            torch.cuda.set_rng_state(cuda_before)
        vars(execution).update(state_before)
        raise
