import time,hashlib,csv,shutil,concurrent.futures,os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import requests
d=(DATA / 'how2sign')
api='https://huggingface.co/api/datasets/aipieces/How2Sign?blobs=true'
info=requests.get(api,timeout=25).json()
entries={r['filename']:int(r['bytes']) for r in csv.DictReader(open(d/'manifest.csv'))}
targets={'train_rgb_front_clips.zip':'98e36aa4377dfb3b5e59de1ba5af94ade0a77e9565cacb0c7183267480b95cd3','train_2D_keypoints.tar.gz':'9dc65af07dd3dabdeb18300453c2394bbb188ea03dd73c966dc23880b8672470'}
def fetch(row):
 name=Path(row['rfilename']).name
 size=entries[name]
 assert row['size']==size and row['lfs']['sha256']==targets[name]
 url='https://huggingface.co/datasets/aipieces/How2Sign/resolve/'+info['sha']+'/'+row['rfilename']
 dest=d/name
 tmp=d/(name+'.hf.part')
 if dest.exists():return
 print('Starting',name,size,url,flush=True)
 for attempt in range(8):
  start=tmp.stat().st_size if tmp.exists() else 0
  if start==size:break
  if start>size:raise IOError(name)
  try:
   with requests.get(url,headers={'Range':f'bytes={start}-{size-1}'},stream=True,timeout=(20,90)) as r:
    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{size-1}/{size}':
     raise IOError((r.status_code,r.headers.get('Content-Range')))
    with tmp.open('ab') as f:
     for chunk in r.iter_content(2**20):
      if shutil.disk_usage(d).free<34*2**30:raise RuntimeError('Storage reserve reached')
      f.write(chunk)
      if f.tell()//2**30!=(f.tell()-len(chunk))//2**30:print(time.ctime(),name,f.tell(),flush=True)
   if tmp.stat().st_size==size:break
  except (OSError,requests.RequestException) as exc:
   print(time.ctime(),name,type(exc).__name__,str(exc)[:65],flush=True)
   time.sleep(min(90,5*2**attempt))
 if tmp.stat().st_size!=size:raise IOError(name)
 with tmp.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 if digest!=targets[name]:raise IOError('Hash mismatch '+name)
 tmp.rename(dest)
 with (d/'checksums.sha256').open('a') as f:print(digest+'  '+name,file=f)
 print('Verified',name,flush=True)
files=[r for r in info['siblings'] if r['rfilename'].startswith('original/') and Path(r['rfilename']).name in targets]
assert len(files)==2
with (d/'training_mirror.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['file','bytes','sha256','revision','mirror'])
 for r in files:w.writerow([Path(r['rfilename']).name,r['size'],r['lfs']['sha256'],info['sha'],'https://huggingface.co/datasets/aipieces/How2Sign/blob/'+info['sha']+'/'+r['rfilename']])
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(fetch,files))
print('Finished attempts',flush=True)
