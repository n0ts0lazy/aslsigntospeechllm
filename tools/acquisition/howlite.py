import shutil,time,hashlib,csv,zipfile,gzip,concurrent.futures,threading
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import requests
root=DATA
d=root/'how2sign'
links=(root/'_acquisition/how_links.txt').read_text().splitlines()
files=[]
for offset,template,lengths in [
 (15,'how2sign_{}.csv',[5603209,311131,423280]),
 (18,'how2sign_realigned_{}.csv',[5607385,311419,423682]),
 (6,'{}_rgb_front_clips.zip',[33033658988,1778074855,2413152782]),
 (12,'{}_2D_keypoints.tar.gz',[22619897332,1242181909,1696569782])]:
 for j,key in enumerate(('train','val','test')):
  files.append((template.format(key),lengths[j],links[offset+j]))
lock=threading.Lock()
def guard():
 if shutil.disk_usage(root).free<34*2**30:raise RuntimeError('Storage reserve reached')
def fetch(entry):
 name,size,link=entry
 dest=d/name
 if dest.exists() and dest.stat().st_size==size:return
 tmp=d/(name+'.part')
 for attempt in range(6):
  guard()
  start=tmp.stat().st_size if tmp.exists() else 0
  if start==size:break
  try:
   with requests.get('https://drive.usercontent.google.com/download',params={'id':link.split('/')[5],'export':'download','confirm':'t'},headers={'Range':f'bytes={start}-{size-1}'},stream=True,timeout=(20,100)) as r:
    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{size-1}/{size}' or name not in r.headers.get('Content-Disposition',''):
     raise IOError((r.status_code,r.headers.get('Content-Type'),r.headers.get('Content-Range')))
    print(time.ctime(),'Receiving',name,start,flush=True)
    with tmp.open('ab') as f:
     for chunk in r.iter_content(2**20):
      guard()
      f.write(chunk)
   if tmp.stat().st_size==size:break
  except (OSError,requests.RequestException) as e:
   print(time.ctime(),name,type(e).__name__,str(e)[:110],flush=True)
   time.sleep(5*2**attempt)
 if not tmp.exists() or tmp.stat().st_size!=size:raise IOError(name)
 print(time.ctime(),'Checking',name,flush=True)
 if name.endswith('.zip'):
  with zipfile.ZipFile(tmp) as z:
   if z.testzip() is not None:raise IOError('CRC failed '+name)
 elif name.endswith('.gz'):
  with gzip.open(tmp) as g:
   while g.read(4*2**20):pass
 elif not tmp.open('rb').read(30).startswith(b'VIDEO_ID\tVIDEO_NAME'):raise ValueError(name)
 with tmp.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 tmp.rename(dest)
 with lock,(d/'checksums.sha256').open('a') as f: print(digest+'  '+name,file=f)
 print(time.ctime(),'Verified',name,flush=True)
with (d/'manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['filename','bytes','source']);w.writerows(files)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 jobs={pool.submit(fetch,x):x[0] for x in files}
 for job in concurrent.futures.as_completed(jobs):
  if job.exception():print('Failed',jobs[job],job.exception(),flush=True)
print('Finished attempts',flush=True)
