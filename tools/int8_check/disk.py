"""Aligned unbuffered read-only I/O on a local weight shard as a proxy for E: cache storage."""
import ctypes as c,random,time,statistics as st,json
from ctypes import wintypes as w
from pathlib import Path
k=c.WinDLL('kernel32',use_last_error=True)
def bind(name,rest,*args):
 f=getattr(k,name);f.restype=rest;f.argtypes=args;return f
open_read=bind('CreateFileW',w.HANDLE,w.LPCWSTR,w.DWORD,w.DWORD,c.c_void_p,w.DWORD,w.DWORD,w.HANDLE)
alloc=bind('VirtualAlloc',c.c_void_p,c.c_void_p,c.c_size_t,w.DWORD,w.DWORD)
seek=bind('SetFilePointerEx',w.BOOL,w.HANDLE,c.c_longlong,c.c_void_p,w.DWORD)
read=bind('ReadFile',w.BOOL,w.HANDLE,c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.c_void_p)
close=bind('CloseHandle',w.BOOL,w.HANDLE)
free=bind('VirtualFree',w.BOOL,c.c_void_p,c.c_size_t,w.DWORD)
p=next(Path('models/original/Qwen3.5-9B-Base').glob('*00001*.safetensors'))
h=open_read(str(p),0x80000000,1,None,3,0x20000000,None)
if h==c.c_void_p(-1).value:raise c.WinError(c.get_last_error())
buf=alloc(None,8*1024**2,0x3000,4); assert buf
rng=random.Random(124);measure={}
try:
 for tokens in [784,392,49]:
  bytype={k:[] for k in [0,128,64,32]}
  for i in range(18):
   for group in rng.sample(list(bytype),4):
    size=tokens*(8192 if not group else 4096+8192//group)
    nbytes=(size+4095)//4096*4096
    offset=rng.randrange((p.stat().st_size-nbytes)//4096)*4096
    got=w.DWORD()
    t=time.perf_counter()
    if not (seek(h,offset,None,0) and read(h,buf,nbytes,c.byref(got),None) and got.value==nbytes):raise c.WinError(c.get_last_error())
    bytype[group].append((time.perf_counter()-t)*1000)
  measure[tokens]=bytype
  print(tokens,{k:round(st.median(a),3) for k,a in bytype.items()})
finally:
 close(h);free(buf,0,0x8000)
Path('runs/int8_check').mkdir(parents=True, exist_ok=True)
Path('runs/int8_check/disk.json').write_text(json.dumps(measure))
