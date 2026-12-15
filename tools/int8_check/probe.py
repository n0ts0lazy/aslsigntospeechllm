"""In-memory visual precision and staging probe. Reads training media, never writes features."""
import os,sys,random,json,statistics,time,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import vision_features as v
import torch, numpy as np, pynvml as nv
F=torch.nn.functional
nv.nvmlInit()
gpu=nv.nvmlDeviceGetHandleByIndex(0)
def check():
    v.guard()
    if nv.nvmlDeviceGetMemoryInfo(gpu).free<3.5*2**30 or v.psutil.virtual_memory().available<23*2**30:raise RuntimeError('Reserve guard')
def pack(x,k):
    a=x.float().reshape(-1,k)
    s=(a.abs().amax(1,keepdim=True)/127).clamp_min(1e-7).half()
    return (a/s).round().clamp(-127,127).to(torch.int8),s
def unpack(q,s):
    return (q.float()*s).bfloat16().view(-1,4096)
def summary(a):
    return [round(float(x),7) for x in (np.mean(a),np.min(a),np.quantile(a,.05),np.median(a),np.quantile(a,.95),np.max(a))]
def samples(n=12):
    rng=random.Random(5566)
    for t in ['sentences','words','alphabet']:
        groups=collections.defaultdict(list)
        for task,r in v.rows(t): groups[r['dataset']].append((task,r))
        for ds,items in groups.items():
            items.sort(key=lambda p:p[1].get('frames',0))
            yield ds,[items[rng.randrange(j*len(items)//n,(j+1)*len(items)//n)] for j in range(n)]
def speed(x):
    results={}
    for k in [0,4096,128,64,32]:
        inp=[x] if not k else pack(x,k)
        cpu=[t.cpu().pin_memory() for t in inp]
        gpu=[torch.empty_like(t,device='cuda') for t in inp]
        def transfer():
            for a,b in zip(cpu,gpu):b.copy_(a,non_blocking=True)
            return unpack(*gpu) if k else gpu[0]
        for i in range(10):transfer()
        torch.cuda.synchronize()
        times=[]
        for i in range(21):
            t=time.perf_counter()
            for j in range(12):transfer()
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000/12)
        results[k]=summary(times)
    return results
@torch.inference_mode()
def main():
    check()
    torch.cuda.set_per_process_memory_fraction(.26)
    model=v.load_vision()
    proc=v.Qwen3VLVideoProcessor.from_pretrained(v.DEST,local_files_only=True)
    rows=[]; perf={}
    for ds,items in samples():
        check()
        for task,r in items:
            check()
            decoded=v.decode((task,r))
            x,grid=v.encode(model,proc,[decoded])
            assert x.dtype==torch.bfloat16
            x=x.cuda()
            if len(x) in (784,392,49) and len(x) not in perf:
                perf[len(x)]=speed(x);print('transfer_ms',len(x),{k:s[3] for k,s in perf[len(x)].items()})
            a=x.float()
            for k in [4096,128,64,32]:
                q,s=pack(x,k);z=unpack(q,s).float()
                rows.append([ds,k,len(x),F.cosine_similarity(a,z,dim=-1).mean().item(),((a-z).norm()/a.norm()).item(),F.cosine_similarity(a.mean(0),z.mean(0),dim=0).item()])
        print(ds,'done',flush=True)
    print('count',len(rows)//4,'visual tokens',sum(r[2] for r in rows)//4)
    for k in [4096,128,64,32]:
        print(k,'cos,relative L2,pooled cos',*[summary([r[j] for r in rows if r[1]==k]) for j in [3,4,5]])
    Path('runs/int8_check').mkdir(parents=True, exist_ok=True)
    Path('runs/int8_check/quality.json').write_text(json.dumps(dict(rows=rows,speed=perf)))
if __name__=='__main__':main()
