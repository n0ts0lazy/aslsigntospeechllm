"""Frozen base, synthetic cached-input shapes and input derivatives. No training or weight gradients."""
from blocks import *
from torch.nn import functional as F
def get(key):
    with safe_open(base/mapping[key],framework='pt') as f:
        return f.get_tensor(key)
def capacity():
    if free()<3.6 or psutil.virtual_memory().available/Gi<24:raise MemoryError('protect user reserve')
def measure(layers,head,norm,bs,n,nout):
    capacity()
    x=torch.randn((bs,n,4096),dtype=bf,device='cuda',requires_grad=True)*0.03
    pe=rope(x,torch.arange(n,device='cuda')[None,None].expand(3,bs,-1))
    def go():
        h=x
        for layer in layers:
            h=checkpoint(lambda t,l=layer:l(t,position_embeddings=pe,attention_mask=None,cache=None,use_cache=False),h,use_reentrant=False,preserve_rng_state=False)
        logits=F.linear(norm(h[:,-nout:,:]),head)
        # Apply a random output derivative; no labels, model gradients, loss or optimizer.
        return torch.autograd.grad(logits,x,torch.ones_like(logits)/1024)[0]
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    times=[];mins=[]
    for rep in range(4):
        capacity()
        t=time.perf_counter();g=go();torch.cuda.synchronize()
        times.append(time.perf_counter()-t);mins.append(free())
        if not torch.isfinite(g).all():raise ValueError('nonfinite derivative')
        del g
    result=dict(batch=bs,tokens=n,targets=nout,seconds_per_batch=round(statistics.median(times[1:]),4),times=times,
            peak_alloc_GiB=round(torch.cuda.max_memory_allocated()/Gi,3),peak_reserved_GiB=round(torch.cuda.max_memory_reserved()/Gi,3),
            minfree_GiB=round(min(mins),3))
    print(result,flush=True)
    return result
def main():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    mode=sys.argv[1] if len(sys.argv)>1 else 'nf'
    assert mode in ('nf','i8','edge4')
    max_mem=min(11.6,free()-3.1)
    if max_mem<9.5:raise MemoryError('insufficient idle GPU')
    torch.cuda.set_per_process_memory_fraction(max_mem*Gi/torch.cuda.mem_get_info()[1])
    layers=[]
    for i in range(32):
        capacity()
        mlp = ('bf' if i in (0,1,30,31) else 'nf') if mode=='edge4' else mode
        layers.append(block(i,mlp,'bf'))
        if (i+1)%8==0: print('loaded',i+1,'GiB',torch.cuda.memory_allocated()/Gi,flush=True)
    norm=Qwen3_5RMSNorm(4096,eps=cfg.rms_norm_eps)
    norm.load_state_dict({'weight':get('model.language_model.norm.weight').cuda()},assign=True)
    norm.requires_grad_(False)
    rows=json.loads(Path('.cache/vocabulary/new_to_old_147456.json').read_text())
    assert len(rows)==147456
    head=get('lm_head.weight')[torch.tensor(rows)].cuda()
    assert head.dtype==bf and all(not p.requires_grad for l in layers for p in l.parameters())
    torch.cuda.empty_cache()
    base_gib=torch.cuda.memory_allocated()/Gi
    print('decoder and selected head, GiB',base_gib,flush=True)
    out=[]
    for args in [(1,1024,32),(1,512,8),(1,128,4),(2,512,8),(4,128,4),(2,1024,32)]:
        try:
            out.append(measure(layers,head,norm,*args))
            file={'nf':'stack.json','i8':'stack_int8.json','edge4':'stack_edge4.json'}[mode]
            Path('runs/capacity').mkdir(parents=True, exist_ok=True)
            Path('runs/capacity',file).write_text(json.dumps(dict(weights=base_gib,tests=out),indent=2))
        except torch.cuda.OutOfMemoryError:
            print('limited by memory guard',args,flush=True);break
        gc.collect(); torch.cuda.empty_cache()
if __name__=='__main__':main()
