import time,csv,shutil,re,subprocess,concurrent.futures,collections,threading,os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import yt_dlp
root=DATA
d=root/'openasl'
out=d/'videos'
def guard():
 if shutil.disk_usage(root).free < 34*2**30:raise RuntimeError('Storage reserve reached')
with (d/'openasl-v1.0.tsv').open(encoding='utf8') as f:
 ids=collections.Counter(r['yid'] for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
assert len(ids)==2043 and all(re.fullmatch('[A-Za-z0-9_-]{11}',x) for x in ids)
lock=threading.Lock()
def acquire(k):
 guard()
 dest=out/(k+'.mp4')
 try:
  if not dest.exists():
   options=dict(format='bv[ext=mp4][height<=720][vcodec^=avc1]/bv[ext=mp4][height<=720]/b[ext=mp4][height<=720]',outtmpl=str(dest),retries=2,extractor_retries=1,fragment_retries=2,quiet=True,no_warnings=True,noprogress=True,noplaylist=True,socket_timeout=30,js_runtimes={'node':{}},progress_hooks=[lambda _:guard()],continuedl=True)
   with yt_dlp.YoutubeDL(options) as y:y.download(['https://www.youtube.com/watch?v='+k])
  if not dest.is_file():raise IOError('no file')
  info=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,duration','-of','csv=p=0',str(dest)],timeout=40,text=True).strip().split(',')
  if len(info)!=3 or int(info[0])<1 or int(info[1])<1 or float(info[2])<=0:raise ValueError('Invalid stream')
  row=[k,'ok',ids[k],dest.stat().st_size,*info,'']
 except Exception as e:
  row=[k,'failed',ids[k],0,'','','',str(e).replace('\n',' ')[:200]]
 with lock:
  writer.writerow(row);f.flush()
 return row[1]
p=d/'transfer.csv'
done=set()
if p.exists():
 with p.open(encoding='utf8') as f:done={r['source'] for r in csv.DictReader(f) if r['status']=='ok' and (out/(r['source']+'.mp4')).exists()}
with p.open('a',encoding='utf8',newline='') as f,concurrent.futures.ThreadPoolExecutor(3) as pool:
 writer=csv.writer(f)
 if not f.tell():writer.writerow(['source','status','sentences','bytes','width','height','seconds','error'])
 print('Starting',time.ctime(),len(ids)-len(done),'sources',flush=True)
 counts=collections.Counter()
 for n,s in enumerate(pool.map(acquire,(k for k in ids if k not in done)),1):
  counts[s]+=1
  if n==1 or n%10==0:print(time.ctime(),n,counts,round(shutil.disk_usage(root).free/2**30,2),'GiB free',flush=True)
print('Finished attempts',counts,flush=True)
