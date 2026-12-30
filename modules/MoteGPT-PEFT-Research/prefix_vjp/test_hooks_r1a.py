"""Fail-closed regressions for independent review's Tensor/AdamW hook finding."""
from test_prefix_vjp import *
import contextlib
from torch.optim import optimizer as optim_impl

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);args=a.parse_args();assert not args.out.exists()
    st=state(seed=555,mode='lora',micro=3);net,head,opt,exe=st;batch=rows(128,3,seed=12)
    results=[];trainable=peft.trainable(net)[0];frozen_param=next(q for q in net.parameters() if not q.requires_grad)
    # Native positive control: a tensor hook legitimately modifies gradient.
    positive=state(seed=555,mode='lora',micro=3);calls=[]
    with contextlib.closing(contextlib.ExitStack()) as es:
        handle=peft.trainable(positive[0])[0].register_hook(lambda g:(calls.append(1) or g+0.001));es.callback(handle.remove);step(positive,batch,'baseline')
    results.append(dict(case='native_nonzero_tensor_hook_control',calls=len(calls),ran=len(calls)>0));assert calls
    # R1a must reject before any callback/AdamW/RNG mutation, not fallback.
    def run(label,install,*,rows_in=batch,prepare=None,cleanup=None,contains='Hooks'):
        if prepare:prepare()
        before=snapshot(st);rng=torch.get_rng_state();called=[]
        def hook(*arg):called.append(1);return None
        def grad_hook(g):called.append(1);return g+0.001
        try:
            with contextlib.ExitStack() as stack:
                install(stack,hook,grad_hook)
                try:p.step(net,head,opt,rows_in,exe)
                except ValueError as ex:
                    msg=str(ex);assert contains in msg,msg
                else:raise AssertionError(label+' accepted')
            assert not called and equal_nested(snapshot(st),before) and torch.equal(torch.get_rng_state(),rng)
            results.append(dict(case=label,refusal=msg,callback_count=0,state_exact=True,rng_exact=True,all_grad_none=all(q.grad is None for q in list(head.parameters())+peft.trainable(net))))
            print('PASS',label,msg,flush=True)
        finally:
            if cleanup:cleanup()
    def install(handle):return lambda es,*_:es.callback(handle.remove)
    # Exact reviewer reproducer on one LoRA leaf, and no loophole through the
    # fallback path or a head leaf. Also post-accumulate and multi-grad hook.
    run('lora_nonzero_tensor_gradient_hook',lambda es,h,g:es.callback(trainable.register_hook(g).remove))
    run('lora_nonzero_tensor_gradient_hook_unique_fallback',lambda es,h,g:es.callback(trainable.register_hook(g).remove),rows_in=rows(128,3,seed=12,unique=True))
    run('head_gradient_hook',lambda es,h,g:es.callback(next(head.parameters()).register_hook(g).remove))
    run('tensor_post_accumulate',lambda es,h,g:es.callback(trainable.register_post_accumulate_grad_hook(h).remove))
    run('multi_grad_hook',lambda es,h,g:es.callback(torch.autograd.graph.register_multi_grad_hook((trainable,next(head.parameters())),h).remove))
    # Register while trainable then restore requires_grad=False.
    def frozen_hook(es,h,g):
        frozen_param.requires_grad_(True);handle=frozen_param.register_hook(g);frozen_param.requires_grad_(False);es.callback(handle.remove)
    run('frozen_parameter_residual_hook',frozen_hook)
    run('module_backward_pre',lambda es,h,g:es.callback(net.register_full_backward_pre_hook(h).remove))
    run('module_backward',lambda es,h,g:es.callback(net.register_full_backward_hook(h).remove))
    run('global_module_backward_pre',lambda es,h,g:es.callback(torch.nn.modules.module.register_module_full_backward_pre_hook(h).remove))
    for key in ('register_step_pre_hook','register_step_post_hook','register_state_dict_pre_hook','register_state_dict_post_hook','register_load_state_dict_pre_hook','register_load_state_dict_post_hook'):
        run('optimizer_'+key,lambda es,h,g,key=key:es.callback(getattr(opt,key)(h).remove))
    for key in ('register_optimizer_step_pre_hook','register_optimizer_step_post_hook'):
        run('global_'+key,lambda es,h,g,key=key:es.callback(getattr(optim_impl,key)(h).remove))
    run('saved_tensors_hook',lambda es,h,g:es.enter_context(torch.autograd.graph.saved_tensors_hooks(g,lambda z:z)))
    # After all guards cleanly removed, native and R1a must train and match.
    ref=state(seed=555,mode='lora',micro=3);eq,stats=paired(ref,st,batch);results.append(dict(case='clean_retry',correctness=eq,stats=stats))
    args.out.write_text(json.dumps(dict(profile=p.PROFILE,code_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),results=results),indent=2,allow_nan=False));print('PASS',len(results),'hook regressions',flush=True)
if __name__=='__main__':main()
