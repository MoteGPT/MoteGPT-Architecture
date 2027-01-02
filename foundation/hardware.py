"""Local FP32 compatibility checks. No network, user files or raw exception messages."""
import platform
import sys
from types import SimpleNamespace

ISSUE = "https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml"
PROBE_ERRORS = (RuntimeError, ValueError, AssertionError, OSError, ImportError,
                AttributeError, FloatingPointError, MemoryError)


def smoke(name):
    import torch

    from tools import cloud_train as trainer

    device = trainer.select_device(SimpleNamespace(device=name, precision="fp32"))
    cfg = trainer.ModelConfig(vocab_size=64, d_model=32, n_layer=1, n_head=2,
                              n_kv_head=1, head_dim=16, d_ff=64, max_seq_len=8)
    if device.type != "cpu":
        getattr(torch, device.type).mem_get_info(device)
    net = trainer.Nano1M(cfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), foreach=False, fused=False)
    ids = torch.arange(8, device=device).unsqueeze(0)
    before = net.embed.weight.detach().clone()
    _, loss = net(ids, ids.roll(-1, 1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
    opt.step()
    trainer.synchronize(device)
    if (not torch.isfinite(loss).item() or torch.equal(before, net.embed.weight)
            or not torch.isfinite(net.embed.weight).all().item()):
        raise FloatingPointError("Invalid training update")


def inspect_devices(*, first=False):
    report = {"os": sys.platform, "python": platform.python_version(),
              "devices": [], "selected": None, "issue": ISSUE}
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        report["torch_error"] = type(exc).__name__
        return report
    report.update(torch=str(torch.__version__), cuda=torch.version.cuda, rocm=torch.version.hip)
    for kind in ("cuda", "xpu", "cpu"):
        backend = "rocm" if kind == "cuda" and torch.version.hip else kind
        try:
            api = getattr(torch, kind, None)
            count = 1 if kind == "cpu" else (api.device_count() if api and api.is_available() else 0)
        except PROBE_ERRORS as exc:
            report["devices"].append({"backend": backend, "error": type(exc).__name__})
            continue
        if not count:
            report["devices"].append({"backend": backend, "status": "unavailable"})
        for index in range(count):
            name = "cpu" if kind == "cpu" else f"{kind}:{index}"
            row = {"device": name, "backend": backend, "beta": backend in ("rocm", "xpu")}
            report["devices"].append(row)
            try:
                if kind != "cpu":
                    row["model"] = api.get_device_name(index)
                if backend == "cuda":
                    row["capability"] = list(api.get_device_capability(index))
                smoke(name)
            except PROBE_ERRORS as exc:
                row.update(status="failed", error=type(exc).__name__)
                continue
            row["status"] = "fp32_update_ok"
            if report["selected"] is None:
                report["selected"] = name
                if first:
                    return report
    return report


def auto_device():
    report = inspect_devices(first=True)
    for row in report["devices"]:
        if row.get("error"):
            print(f"Skipped {row.get('device', row['backend'])}: {row['error']}", file=sys.stderr)
    if not report["selected"]:
        raise RuntimeError("No working FP32 device. Run python -m foundation doctor")
    print(f"Foundation auto: {report['selected']} (FP32)", file=sys.stderr)
    return report["selected"]
