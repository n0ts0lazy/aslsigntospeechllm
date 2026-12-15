from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import shutil,csv,concurrent.futures,time,logging,re,subprocess,collections
import yt_dlp
root=(DATA / 'ms-asl')
out=root/'clips';out.mkdir(exist_ok=True)
jobs=collections.defaultdict(list)
for r in csv.DictReader(open(root/'selected.csv',encoding='utf8')):
 if not re.fullmatch(r'[a-zA-Z0-9_-]{11}',r['source']):raise ValueError(r['source'])
 jobs[r['source']].append(r)
def check():
 if shutil.disk_usage(root).free < 36*2**30:raise RuntimeError('Storage reserve reached')
def run(k):
 check()
 rows=[r for r in jobs[k] if not (out/(r['id']+'.mp4')).is_file()]
 if not rows:return (k,0,'already')
 work=root/'sources';work.mkdir(exist_ok=True)
 p=work/(k+'.mp4')
 options=dict(format='bv[ext=mp4][height<=720]/b[ext=mp4][height<=720]',outtmpl=str(p),retries=2,extractor_retries=1,fragment_retries=2,quiet=True,no_warnings=True,noplaylist=True,socket_timeout=25,max_filesize=512*1024**2,js_runtimes={'node':{}},progress_hooks=[lambda _:check()])
 try:
  if not p.exists():
   with yt_dlp.YoutubeDL(options) as y:y.download(['https://www.youtube.com/watch?v='+k])
  if not p.is_file():return k,0,'no file or size limit'
  ok=0
  for r in rows:
   check()
   target=out/(r['id']+'.mp4')
   temp=work/(r['id']+'.tmp.mp4')
   a=float(r['start']);length=float(r['end'])-a
   if not (0<=a and 0<length<120):continue
   result=subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-ss',str(a),'-i',str(p),'-t',str(length),'-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','17',str(temp)],capture_output=True,timeout=90)
   if result.returncode==0 and temp.stat().st_size>1024:
    temp.replace(target);ok+=1

  return k,ok,'ok' if ok==len(rows) else 'check timestamps'
 except Exception as e:return k,0,str(e).replace('\n',' ')[:180]
with concurrent.futures.ThreadPoolExecutor(3) as pool,open(root/'sources_log.csv','a',newline='',encoding='utf8') as f:
 writer=csv.writer(f)
 if f.tell()==0:writer.writerow(['source','clips','status'])
 for n,record in enumerate(pool.map(run,jobs),1):
  writer.writerow(record);f.flush()
  if n%10==0 or n==1:print(time.ctime(),n,len(jobs),len(list(out.glob('*.mp4'))),round(shutil.disk_usage(root).free/2**30,2),'GiB free',flush=True)
print('Finished',len(list(out.glob('*.mp4'))))
