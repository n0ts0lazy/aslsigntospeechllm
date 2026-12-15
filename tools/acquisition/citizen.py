from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import time,zipfile,concurrent.futures,hashlib,shutil,urllib.request
root=DATA
d=root/'asl-citizen'
url='https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip'
total=45924134223
step=32*1024**2
tmp=d/'ASL_Citizen.zip.part'
dst=d/'ASL_Citizen.zip'
record=root/'_acquisition/citizen.blocks'
def free():return shutil.disk_usage(root).free
def check(n=0):
 if free()<32*1024**3+n:raise RuntimeError('Storage reserve reached')
def fetch(i):
 start=i*step; end=min(start+step,total)-1
 for attempt in range(5):
  check(1024**3)
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'}),timeout=90) as resp:
    if resp.status!=206 or resp.headers['Content-Range']!=f'bytes {start}-{end}/{total}':raise IOError(resp.headers)
    chunk=resp.read(step+1)
    if len(chunk)!=end-start+1:raise IOError('partial block')
   with tmp.open('r+b') as out:out.seek(start);out.write(chunk)
   return i
  except Exception as exc:print(i,str(exc)[:150],flush=True);time.sleep(3+attempt*3)
 raise IOError(i)
def main():
 if dst.exists():raise FileExistsError(dst)
 check(total)
 if not tmp.exists():
  with tmp.open('xb') as f:f.truncate(total)
  record.write_text('')
 if tmp.stat().st_size!=total:raise IOError('Size mismatch')
 done=set(map(int,record.read_text().split()))
 t=time.time(); parts=set(range((total+step-1)//step))
 with concurrent.futures.ThreadPoolExecutor(8) as pool,record.open('a') as f:
  for n,i in enumerate(pool.map(fetch,sorted(parts-done)),1):
   print(i,file=f,flush=True)
   if n%8==0 or n==1:print(time.ctime(),n+len(done),len(parts),round(n*step/(time.time()-t)/10**6,2),'MB/s',round(free()/2**30,2),'GiB free',flush=True)
 print('Testing ZIP',flush=True)
 with zipfile.ZipFile(tmp) as z:
  print(len(z.infolist()),sum(f.file_size for f in z.infolist()),flush=True)
  bad=z.testzip()
  if bad:raise RuntimeError(bad)
 with tmp.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 tmp.rename(dst)
 (d/'checksums.sha256').write_text(sha+'  '+dst.name+'\n')
 print('Complete',time.ctime(),free(),flush=True)
if __name__=='__main__':main()
