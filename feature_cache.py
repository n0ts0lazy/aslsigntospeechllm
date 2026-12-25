"""Overlap ordered CPU, NVDEC and Radeon decoding, BF16 extraction and disk writes."""
import argparse
import validation_cache as vc
from storage_paths import set_cache_destination
import csv
import json
import os
import threading
import time
import pynvml as nv
from collections import Counter, deque
import vision_features as vf
from cache_attention import batch_spatial_attention
from cache_decode import DecodePools, OrderedBatch
from cache_workers import LoaderBudget
from cache_schedule import ORDER, owner, schedule
from cache_streams import Capture, StreamEncoder
from cache_writer import BufferedWriter, MAX_WRITE_DEPTH

GiB = 2**30
CPUS = os.cpu_count() or 4
MAX_WORKERS = max(1,int(os.getenv('S2S_WORKERS',str(2*max(1,CPUS-4)))))
WRITE_DEPTH = int(os.getenv('S2S_WRITE_DEPTH',str(MAX_WRITE_DEPTH)))
WRITE_WORKERS = int(os.getenv('S2S_WRITERS','10'))
RESERVE_RAM = 20*GiB
RESERVE_GPU = 2.2*GiB

class Admission:
    def __init__(self):
        nv.nvmlInit()
        self.gpu=nv.nvmlDeviceGetHandleByIndex(0)
        self.lock = threading.Condition()
        self.pending = 0
        self.active = self.peak = 0
        self.cpu_active = self.cpu_peak = 0
        self.waiting = deque()
        self.budget = LoaderBudget(MAX_WORKERS)
        self.how2sign_area = {}
        with (vf.DATA/'V2.0'/'how2sign.jsonl').open(encoding='utf8') as src:
            for line in src:
                r=json.loads(line)
                if r.get('status')=='ok':
                    self.how2sign_area[r['id']]=r['width']*r['height']
        vf.psutil.cpu_percent()
        self.min_ram = self.min_gpu = float('inf')

    def adjust(self,batch,elapsed):
        load=vf.psutil.cpu_percent()
        free=vf.psutil.virtual_memory().available/GiB
        with self.lock:
            change=self.budget.observe(elapsed,batch.wait['cpu'],load,free)
            batch.loader_limit=self.budget.limit
            batch.cpu_peak=self.cpu_peak
            self.cpu_peak=self.cpu_active
            if change:
                self.lock.notify_all()
        batch.pressure=(elapsed,load,free,self.budget.last_change)
        if change:
            print(f'CPU slots {change[0]} -> {change[1]} | {change[2]}',flush=True)

    def decode(self,item,device,pool):
        task,row = item
        # Use the verified size of each clip, with a conservative fallback.
        area = self.how2sign_area.get(row['id'],1920*1080) if row['dataset']=='how2sign' else 224*224
        cost = 192*2**20 + 2*area*row.get('frames',0)
        if task=='words': cost = GiB
        if task=='alphabet': cost = 32*2**20
        cpu=device=='cpu'
        ticket=object()
        with self.lock:
            # Start CPU work in order. Otherwise new jobs can starve early
            # clips when the pool shrinks. Hardware lanes only share the RAM gate.
            if cpu: self.waiting.append(ticket)
            try:
                while True:
                    if cpu and (self.waiting[0] is not ticket or self.cpu_active>=self.budget.limit):
                        self.lock.wait()
                        continue
                    available=vf.psutil.virtual_memory().available
                    self.min_ram=min(self.min_ram,available)
                    if available > RESERVE_RAM+2*GiB+self.pending+cost: break
                    if not self.active: raise MemoryError('RAM reserve prevents decode. Resume when available.')
                    self.lock.wait(.25)
                self.pending+=cost
                self.active+=1
                if cpu:
                    self.cpu_active+=1
                    self.cpu_peak=max(self.cpu_peak,self.cpu_active)
                self.peak=max(self.peak,self.active)
            finally:
                if cpu:
                    self.waiting.remove(ticket)
                    if self.waiting and self.cpu_active<self.budget.limit: self.lock.notify_all()
        try:
            return pool.read(item,device)
        finally:
            with self.lock:
                self.pending-=cost
                self.active-=1
                if cpu: self.cpu_active-=1
                self.lock.notify_all()

    def check_gpu(self):
        free,_=vf.torch.cuda.mem_get_info()
        free=min(free,nv.nvmlDeviceGetMemoryInfo(self.gpu).free)
        self.min_gpu=min(self.min_gpu,free)
        if free < RESERVE_GPU+GiB: raise MemoryError('VRAM guard. Resume when available.')
        vf.guard()
        return free

def pending(directory, validation=False, *, test=False):
    heldout = validation or test
    split = 'test' if test else 'val'
    groups = vc.batches(vf.BLOCK,test=test) if heldout else schedule(vf.rows,vf.BLOCK)
    for task,idx,items in groups:
        if heldout and any(row.get('split',split) != split for _,row in items):
            raise ValueError(f'Unexpected split in {split} manifest')
        folder = directory/task if heldout else directory
        if heldout:
            folder.mkdir(exist_ok=True, parents=True)
        target=folder/f'{task}-{idx:06}.safetensors'
        exists=target.exists()
        if exists:
            with vf.safe_open(target,framework='pt') as f:
                meta=f.metadata()
                rows=json.loads(meta['rows'])
                if meta['revision']!=vf.REV or len(f.keys())!=len(items) or [r[3] for r in rows]!=[i[1]['sha256'] for i in items]:
                    raise ValueError(f'Mismatched cache at {target}')
                for i,row in enumerate(rows):
                    tensor=f.get_slice(str(i))
                    if tensor.get_dtype()!='BF16' or tensor.get_shape()!=[row[4][0]*49,4096]:
                        raise ValueError(f'Invalid feature at {target} row {i}')
        yield target,items,exists

def check_existing(sample,items,model,processor):
    group=[vf.decode(i) for i in items[:4]]
    out,grid=vf.encode(model,processor,group,gpu_processor=True)
    with vf.safe_open(sample,framework='pt') as f:
        old=vf.torch.cat([f.get_tensor(str(i)) for i in range(len(group))])
        if not vf.torch.equal(out,old): raise ValueError('Feature parity failure')
        meta=json.loads(f.metadata()['rows'])[:4]
        if any(r[4:]!=[g,d[1],d[2]] for r,g,d in zip(meta,grid,group)):
            raise ValueError('Timing parity failure')
    print('Verified first 4 cached tensors, timestamps and grids | exact match',flush=True)

def clock_text(seconds):
    minutes,seconds=divmod(max(0, round(seconds)),60)
    hours,minutes=divmod(minutes,60)
    return f'{hours:02}:{minutes:02}:{seconds:02}'


class Progress:
    def __init__(self,total,gate,directory,folder=None):
        self.gate=gate
        self.directory=directory
        self.total=total
        self.done=self.fresh=0
        self.counts=Counter()
        self.by_dataset=Counter()
        self.folder=folder or vf.RUN/'cache'
        self.prefix='test-' if self.folder.parent.name=='test' else 'val-'
        self.per_task=Counter()
        self.folder.mkdir(parents=True,exist_ok=True)
        self.start=self.last=None
        self.printed=0
        self.task=None
        self.history=deque(maxlen=60)

    def begin(self):
        self.start=self.last=time.monotonic()
        self.history.append((self.start,0))
        print(f'Committed {self.done:,}/{self.total:,} | CPU {MAX_WORKERS} loaders + NVDEC + Radeon | RTX BF16 x4 | {WRITE_WORKERS} writers, {WRITE_DEPTH} slots',flush=True)
        print(f'Elapsed  | Dataset | Committed / total | Rate | ETA (h:m:s) | Clips by decoder | GPU | {self.directory.drive} free',flush=True)

    def record(self,items,batch):
        label=owner(items)
        now=time.monotonic()
        self.last=now
        self.done+=len(items)
        self.fresh+=len(items)
        self.per_task[items[0][0]]+=len(items)
        self.counts.update(batch.counts)
        self.by_dataset.update(r['dataset'] for _,r in items)
        self.history.append((now,self.fresh))
        start,initial=self.history[0]
        rate=(self.fresh-initial)/max(.01,now-start)
        eta=(self.total-self.done)/rate
        gpu=nv.nvmlDeviceGetUtilizationRates(self.gate.gpu).gpu
        free=round(vf.cache_free()/GiB,1)
        data=dict(task=items[0][0],completed=self.done,total=self.total,rows_s=round(rate,2),
                  eta_hours=round(eta/3600,3),workers=batch.loader_limit,peak_workers=self.gate.peak,
                  min_free_RAM_GiB=round(self.gate.min_ram/GiB,2),
                  min_free_VRAM_GiB=round(self.gate.min_gpu/GiB,2),free_GiB=free)
        details=dict(dataset=label,cpu=self.counts['cpu'],nvdec=self.counts['nvdec'],
                     radeon=self.counts['radeon'],gpu_percent=gpu,
                     elapsed=clock_text(now-self.start),eta=clock_text(eta))
        elapsed,load,ram,reason=batch.pressure
        tuning=dict(completed=self.done,dataset=label,limit=batch.loader_limit,ceiling=MAX_WORKERS,
                    peak_cpu=batch.cpu_peak,cpu_pct=load,free_ram_GiB=round(ram,1),
                    shard_s=round(elapsed,4),cpu_wait_s=round(batch.wait['cpu'],4),
                    nvdec_wait_s=round(batch.wait['nvdec'],4),radeon_wait_s=round(batch.wait['radeon'],4),
                    last_adjustment=reason)
        status=self.folder/'progress.json'
        tmp=status.with_suffix('.tmp')
        counts={key:self.by_dataset[key] for key in ORDER}
        if self.folder != vf.RUN/'cache':
            counts.update({self.prefix+k:self.per_task[k] for k in vc.TASKS})
        tmp.write_text(json.dumps({**data,**details,'output':str(self.directory),'loaders':tuning,'by_dataset':counts}))
        os.replace(tmp,status)
        for file,fields in [('progress.csv',data),('decoder_progress.csv',{**data,**details}),
                            ('loader_progress.csv',tuning),
                            ('dashboard.csv',{**data,**details,'ceiling':MAX_WORKERS,**counts})]:
            with (self.folder/file).open('a',newline='') as log:
                w=csv.writer(log)
                if not log.tell(): w.writerow(['time',*fields])
                w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'),*fields.values()])
        if now-self.printed>=8 or self.done==self.total or self.fresh<=96 or label!=self.task:
            print(f"{details['elapsed']} | {label} | {self.done:,}/{self.total:,} {self.done/self.total:.2%}"
                  f" | {rate:.1f}/s | ETA {details['eta']} | CPU {details['cpu']} NV {details['nvdec']} AMD {details['radeon']}"
                  f" | RTX {gpu}% | {self.directory.drive} {free:.0f} GiB",flush=True)
            self.printed=now
        self.task=label


@vf.torch.inference_mode()
def main(validation=False, *, test=False):
    print('Sign2Speech V2 | Frozen BF16 feature cache only | CPU + NVDEC + Radeon | Training disabled',flush=True)
    heldout=validation or test
    training=vf.OUT/vf.signature()
    spec=vc.validation_worker_spec(training, test=test) if heldout else None
    directory=vc.output(spec) if heldout else training
    set_cache_destination(directory)
    gate=Admission()
    if not vf.torch.cuda.is_available(): raise RuntimeError('CUDA required')
    free=gate.check_gpu()
    _,total=vf.torch.cuda.mem_get_info()
    budget=free-RESERVE_GPU-GiB  # Leave additional space for video decode outside PyTorch.
    if budget<2*GiB: raise MemoryError('Waiting for more VRAM. Resume when available.')
    vf.torch.cuda.set_per_process_memory_fraction(budget/total)
    directory.mkdir(exist_ok=True,parents=True)
    print(f'Input {vf.DATA} | Output {directory} | {directory.drive} free {vf.cache_free()/GiB:.1f} GiB',flush=True)
    print('Loading frozen vision encoder and verifying committed shards...',flush=True)
    model=vf.load_vision()
    batch_spatial_attention(model)
    processor=vf.Qwen3VLVideoProcessor.from_pretrained(vf.DEST,local_files_only=True)
    streams=StreamEncoder(model,processor) if os.getenv('S2S_STREAMS','1')=='1' else None
    total=(sum(spec['counts'].values()) if heldout else
           sum(sum(1 for _ in vf.rows(t)) for t in ('sentences','words','alphabet')))
    progress=Progress(total,gate,directory,vc.log_folder(spec) if heldout else None)
    capture=Capture()
    def low_memory():
        return vf.psutil.virtual_memory().available < RESERVE_RAM + 2*GiB
    with DecodePools(MAX_WORKERS,gate) as pool, BufferedWriter(
            vf.commit, progress.record, progress.folder/'writer_pool.csv', WRITE_DEPTH,
            WRITE_WORKERS, free_bytes=vf.cache_free) as writer:
        checked=False
        jobs=iter(pending(directory, validation, test=test))
        q=deque()
        while True:
            while len(q)<3:
                job=next(jobs,None)
                if job is None: break
                target,items,exists=job
                if exists:
                    writer.drain()  # Serialize resume accounting with completed writes.
                    if not checked:
                        check_existing(target,items,model,processor)
                        checked=True
                    progress.done+=len(items)
                    progress.per_task[items[0][0]]+=len(items)
                    progress.by_dataset.update(r['dataset'] for _,r in items)
                    continue
                if progress.start is None: progress.begin()
                gate.check_gpu()
                q.append((target,items,OrderedBatch(pool,items)))
            if not q: break
            target,items,batch=q.popleft()
            writer.before_encode(low_memory)
            gate.check_gpu()
            started=time.monotonic()
            if streams is not None:
                tensors,metadata=streams.publish(target,items,batch,capture)
            else:
                tensors,metadata=vf.publish(target,items,batch,model,processor,
                                            gpu_processor=True,writer=capture)
            elapsed=time.monotonic()-started
            gate.adjust(batch,elapsed)
            if len(items)==vf.BLOCK:
                # Disk catch-up bursts are not a measure of decoder demand.
                pool.feedback(owner(items),elapsed)
            batch.futures.clear()  # Do not retain decoded RGB clips in the output queue.
            writer.submit(target,tensors,metadata,(items,batch))
            del tensors,metadata
        writer.drain()
        if progress.done!=total: raise RuntimeError('Incomplete selection')
    if heldout:
        vc.finish(spec, {progress.prefix+k:v for k,v in progress.per_task.items()})
    print(f'Complete | {progress.done:,} BF16 examples committed | Training disabled',flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--probe', action='store_true')
    mode.add_argument('--validation', action='store_true')
    mode.add_argument('--test', action='store_true')
    args = parser.parse_args(argv)
    if args.probe:
        return vf.main(True)
    if args.test:
        return main(test=True)
    return main(validation=args.validation)


if __name__=='__main__':
    cli()
