"""Batch-four transfer benchmark. No writes to the feature drive."""
import time, json, itertools, statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import vision_features as vf
from cache_attention import batch_spatial_attention
from cache_streams import Capture, StreamEncoder, identical


def same(left,right):
    if not identical(left,right):
        raise AssertionError('BF16 bits or metadata changed')


def check_disk(target,ref):
    with vf.safe_open(target,framework='pt') as f:
        same(ref,({k:f.get_tensor(k) for k in f.keys()},json.loads(f.metadata()['rows'])))


@torch.inference_mode()
def bench():
    vf.guard()
    root=vf.OUT/vf.signature()
    torch.cuda.set_per_process_memory_fraction(min(.50,(torch.cuda.mem_get_info()[0]-3.5*2**30)/torch.cuda.mem_get_info()[1]))
    model=vf.load_vision()
    batch_spatial_attention(model)
    proc=vf.Qwen3VLVideoProcessor.from_pretrained(vf.DEST,local_files_only=True)
    enc=StreamEncoder(model,proc)
    capture=Capture()
    report=[]
    def regular(items,group):
        return vf.publish(None,items,group,model,proc,gpu_processor=True,writer=capture)
    for task,index in [('words',1274),('words',0),('sentences',0),('sentences',971)]:
        items=list(itertools.islice(vf.rows(task),index*32,index*32+32))
        label=items[0][1]['dataset']
        target=root/f'{task}-{index:06d}.safetensors'
        print('Checking',label,target.name,flush=True)
        with ThreadPoolExecutor(4) as pool:
            group=list(pool.map(vf.decode,items))
        ref=regular(items,group)
        on_disk=target.exists()
        if on_disk:check_disk(target,ref)
        same(ref,enc.encode(items,group))
        print('Initial parity OK | disk',on_disk,flush=True)
        times=[[],[]]
        peaks=[0,0]
        for mode in (0,1,1,0,1,0,0,1):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            result=(regular,enc.encode)[mode](items,group)
            torch.cuda.synchronize()
            dt=time.perf_counter()-start
            times[mode].append(dt)
            peaks[mode]=max(peaks[mode],torch.cuda.max_memory_allocated()/2**30)
            same(ref,result)
            del result
        med=[statistics.median(x) for x in times]
        record=dict(dataset=label,shard=target.name,checked_disk=on_disk,batch=4,clips=len(items),identical=True,
                    times_s=times,clips_per_s=[round(len(items)/m,3) for m in med],
                    gain_pct=round(100*(med[0]/med[1]-1),2),peak_allocated_gib=peaks)
        print(record,flush=True)
        report.append(record)
        Path('runs/capacity/stream_bench.json').write_text(json.dumps(report,indent=2))
        del ref,group


if __name__=='__main__':bench()
