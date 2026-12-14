"""Bound concurrent work within one active dataset."""
import os, time, threading
import psutil
import pynvml as nv

class Controller:
    def __init__(self):
        self.ceiling=os.cpu_count() or 4
        self.condition=threading.Condition()
        self.active=0
        self.limit=1
        self.gpu=None
        try:
            nv.nvmlInit()
            self.gpu=nv.nvmlDeviceGetHandleByIndex(0)
        except nv.NVMLError:
            pass
        self.stop=threading.Event()
        self.metrics={}
        self.name=None
        self.tick=0
        self.disk=self.disk_sample()
        self.begin=time.time()

    @staticmethod
    def disk_sample():
        # G: is on PhysicalDrive1 on this workstation.
        try:
            d=psutil.disk_io_counters(perdisk=True).get('PhysicalDrive1')
            return (d.read_time+d.write_time,d.read_count+d.write_count) if d else (0,0)
        except (OSError,RuntimeError):
            return (0,0)

    def sample(self):
        dec=free=None
        if self.gpu is not None:
            try:
                dec=nv.nvmlDeviceGetDecoderUtilization(self.gpu)[0]
                free=round(nv.nvmlDeviceGetMemoryInfo(self.gpu).free/2**30,1)
            except nv.NVMLError:
                pass
        latency,ops=self.disk_sample()
        ms=max(0,latency-self.disk[0])/max(1,ops-self.disk[1])
        self.disk=latency,ops
        return dict(cpu_pct=psutil.cpu_percent(),ram_free=round(psutil.virtual_memory().available/2**30,1),
                    nvdec_pct=dec,vram_free=free,disk_ms=round(ms,2))

    def start(self,name):
        self.name=name
        self.begin=time.time()
        self.maximum=min(self.ceiling,1 if name=='asl-lex' else self.ceiling)
        self.limit=min(8 if name.startswith('pose-') or name=='openasl' else 4,self.maximum)
        self.metrics=self.sample()
        self.tick=0
        self.stop.clear()
        self.thread=threading.Thread(target=self.watch,daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join()

    def tune(self,m):
        uses_gpu=self.name not in ('asl-alphabet','wlasl','asl-lex')
        low_gpu=uses_gpu and m['vram_free'] is not None and m['vram_free']<1.5
        high=m['cpu_pct']>=96 or m['ram_free']<5 or m['disk_ms']>30 or low_gpu
        spare=m['cpu_pct']<88 and m['ram_free']>7 and m['disk_ms']<15
        if high:
            return max(1,self.limit-max(1,self.limit//5))
        if spare:
            return min(self.maximum,self.limit+max(1,self.limit//3))
        return self.limit

    def watch(self):
        psutil.cpu_percent()
        while not self.stop.wait(5):
            m=self.sample()
            with self.condition:
                self.metrics=m
                self.tick+=1
                # The tar reader visits the JSON section sequentially.
                if self.active==0 and self.name.startswith('pose-'):
                    continue
                target=self.tune(m)
                if target!=self.limit:
                    print(time.strftime('%H:%M:%S'),self.name,self.limit,'->',target,m,flush=True)
                    self.limit=target
                    self.condition.notify_all()

    def call(self,func,*args):
        with self.condition:
            self.condition.wait_for(lambda:self.active<self.limit)
            self.active+=1
        try:
            return func(*args)
        finally:
            with self.condition:
                self.active-=1
                self.condition.notify()

    def snapshot(self):
        with self.condition:
            return dict(self.metrics,workers=self.limit,busy=self.active,started=self.begin)
