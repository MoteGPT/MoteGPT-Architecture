"""Temporary run-local state round trip; no real weight or optimizer writes."""
from pathlib import Path
import tempfile
import torch
from .head import NexusHead,Config
from .train import HOME,save_state,load_state

def main():
    torch.set_num_threads(2)
    cfg=Config(width=24,heads=2,head_dim=8,vocab=31,context=32)
    a=NexusHead(cfg)
    opt=torch.optim.AdamW(a.parameters(),lr=1e-3)
    loss=sum(p.square().sum() for p in a.parameters())
    loss.backward()
    opt.step()
    setting={"fixture":True,"test":"isolated checkpoint functional fixture"}
    with tempfile.TemporaryDirectory(prefix="qa_",dir=HOME) as dn:
        path=Path(dn).resolve()
        if path.parent!=HOME.resolve():
            raise ValueError("Unsafe fixture path")
        save_state(path,a,opt,setting,1,7)
        save_state(path,a,opt,setting,2,11)
        b=NexusHead(cfg)
        other=torch.optim.AdamW(b.parameters(),lr=1e-3)
        assert load_state(path,b,optimizer=other,configuration=setting,allow_fixture=True)==(2,11)
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
        assert len(other.state)==len(opt.state) and other.param_groups[0]["lr"]==opt.param_groups[0]["lr"]
        for left,right in zip(opt.state.values(),other.state.values()):
            for k,v in left.items():
                torch.testing.assert_close(v,right[k],rtol=0,atol=0)
    print("PASS: atomic alternating snapshots, digest verification, optimizer resume, temporary fixture cleanup.")

if __name__=="__main__":
    main()
