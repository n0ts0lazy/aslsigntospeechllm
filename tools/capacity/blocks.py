"""No training: representative frozen decoder blocks, synthetic inputs, input derivative only."""
from pathlib import Path
import time, gc, math, statistics, json, os, sys
import pynvml as nv, psutil
nv.nvmlInit(); gpu=nv.nvmlDeviceGetHandleByIndex(0); Gi=2**30
free=lambda:nv.nvmlDeviceGetMemoryInfo(gpu).free/Gi
def check():
    if free()<5.5 or psutil.virtual_memory().available/Gi<24:raise RuntimeError('reserve')
check()
import torch, bitsandbytes as bnb
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer,Qwen3_5TextRotaryEmbedding
from transformers import Qwen3_5Config
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
base=Path('models/original/Qwen3.5-9B-Base')
mapping=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
cfg=Qwen3_5Config.from_pretrained(base,local_files_only=True).text_config
cfg._attn_implementation='sdpa'
torch.set_num_threads(2)
torch.manual_seed(42)
before=free()
torch.cuda.set_per_process_memory_fraction(.22)
torch.empty(1,device='cuda')
bf=torch.bfloat16
rope=Qwen3_5TextRotaryEmbedding(config=cfg).cuda()
print('GPU',torch.cuda.get_device_name(),'free GiB at start',before, 'initial context delta',before-free(),flush=True)
def block(i,mlp,attn):
    with torch.device('meta'):layer=Qwen3_5DecoderLayer(cfg,i)
    prefix=f'model.language_model.layers.{i}.'
    state={}
    for key,file in mapping.items():
        if key.startswith(prefix):
            with safe_open(base/file,framework='pt') as f:state[key[len(prefix):]]=f.get_tensor(key)
    layer.load_state_dict(state,assign=True,strict=True)
    layer.eval().requires_grad_(False)
    for name,sub in list(layer.named_modules()):
        if type(sub)!=torch.nn.Linear or sub.out_features<128:continue
        mode=mlp if name.startswith('mlp.') else attn
        if mode=='bf':continue
        if mode=='i8':
            mod=bnb.nn.Linear8bitLt(sub.in_features,sub.out_features,bias=False,has_fp16_weights=False,threshold=6.0)
        else:
            mod=bnb.nn.Linear4bit(sub.in_features,sub.out_features,bias=False,compute_dtype=bf,compress_statistics=True,quant_type='nf4')
        mod.load_state_dict(sub.state_dict())
        layer.set_submodule(name,mod.eval().requires_grad_(False).cuda())
    return layer.cuda().requires_grad_(False).eval()

def bench(i,mlp,attn,n):
    check();gc.collect();torch.cuda.empty_cache()
    layer=block(i,mlp,attn)
    x=torch.randn((1,n,4096),dtype=bf,device='cuda',requires_grad=True)
    dy=torch.randn_like(x)/1024
    pos=rope(x,torch.arange(n,device='cuda')[None,None].expand(3,1,-1))
    def fn(x):return layer(x,position_embeddings=pos,attention_mask=None,cache=None,use_cache=False)
    def go():
        y=checkpoint(fn,x,use_reentrant=False,preserve_rng_state=False)
        return torch.autograd.grad(y,x,dy)[0]
    grad=go();assert torch.isfinite(grad).all()
    del grad
    torch.cuda.synchronize()
    resident=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    elapsed=[]
    for rep in range(4):
        t=time.perf_counter();g=go();torch.cuda.synchronize();del g
        elapsed.append((time.perf_counter()-t)*1000)
    res=dict(layer=i,mlp=mlp,attn=attn,tokens=n,ms=round(statistics.median(elapsed),3),extra_MiB=round((torch.cuda.max_memory_allocated()-resident)/2**20,1),resident_MiB=round(resident/2**20,1),free_GiB=round(free(),2))
    print(res,flush=True)
    return res
if __name__=='__main__':
    out=[]
    for m,a in [('bf','bf'),('nf','bf'),('i8','bf'),('nf','nf'),('i8','i8'),('nf','i8')]:
        for i in [0,3]:
            try:out.append(bench(i,m,a,1024))
            except Exception as e:
                print('error',i,m,a,type(e).__name__,str(e)[:200],flush=True)
                if 'reserve' in str(e) or 'CUDA error' in str(e):raise
        Path('runs/capacity').mkdir(parents=True, exist_ok=True)
        Path('runs/capacity/blocks.json').write_text(json.dumps(out,indent=2))
