from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
import csv,time,shutil,os
root=DATA
a=root/'_acquisition'
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
def write(name,rows):
 t=a/(name+'.tmp')
 with t.open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows(rows)
 try:t.replace(root/name)
 except PermissionError:print('Waiting for file to close',name,flush=True);return False
 return True
def size(p):
 try:return p.stat().st_size
 except FileNotFoundError:return 0
def tree(p):return sum(size(Path(f)/n) for f,_,files in os.walk(p) for n in files)
def status():
 now=time.strftime('%Y-%m-%d %H:%M:%S %z')
 free=round(shutil.disk_usage(root).free/2**30,2)
 cat=[r for r in read(root/'dataset_catalogue.csv') if r[0] not in ('How2Sign lightweight','OpenASL')]
 progress=[r for r in read(root/'download_progress.csv') if r[0] not in ('How2Sign lightweight','OpenASL')]
 assert len(cat)==len(progress)==7
 for r in progress[1:]:r[-2:]=[free,now]
 for r in cat[1:]:
  if r[0]=='ASL Citizen':r[7]='Verified ZIP and checksum file'
 def add(name,d,obj,vocab,scope,state,basis,cite,other,source,terms,n,total,unit):
  b=tree(d)
  cat.append([name,obj,vocab,scope,state,b,round(b/2**30,6),basis,cite,other,source,terms,str(d),now])
  progress.append([name,state,n,total,unit,round(100*n/total,2),free,now])
 h=root/'how2sign'
 files=read(h/'manifest.csv')[1:]
 total=sum(int(n) for _,n,_ in files)
 received=sum(min(int(n),max(size(h/(p+s)) for s in ('','.part','.hf.part'))) for p,n,_ in files)
 valid=sum(size(h/p)==int(n) for p,n,_ in files)
 checked=(h/'checksums.sha256').read_text().splitlines()
 hdone=valid==len(files) and len(checked)>=len(files)
 def finished(script):
  log=(a/(script+'.log')).read_text(errors='replace')
  return 'Finished attempts' in log or size(a/(script+'.err'))>0
 hs='Complete' if hdone else 'Check incomplete files' if finished('howlite') and finished('howmirror') else 'Receiving or verifying'
 add('How2Sign lightweight',h,'Benchmark continuous ASL translation and compare pose with video','Approx. 16,000 English words','Frontal RGB sentence clips and 2D keypoints. Original and realigned English labels. Pre-cut clips use original timing.',f'{hs}. {valid}/{len(files)} files validated','Archives and metadata including partial downloads. Training archives via aipieces/How2Sign mirror.','https://openaccess.thecvf.com/content/CVPR2021/html/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.html','https://huggingface.co/datasets/aipieces/How2Sign','https://how2sign.github.io/','CC BY-NC 4.0 research use. MIT weight release unresolved.',received,total,'bytes received')
 o=root/'openasl'
 transfer={r[0]:r for r in read(o/'transfer.csv')[1:] if len(r)==8}
 good=[r for r in transfer.values() if r[1]=='ok' and size(o/'videos'/(r[0]+'.mp4'))==int(r[3])]
 count=len(good)
 done=len(transfer)==2043
 state='Finished attempts' if done else 'In progress'
 if free<34 and not done:state='Check storage reserve'
 add('OpenASL',o,'Train and evaluate open-domain continuous ASL to English translation','Approx. 33,500 English words','2,043 source videos. 98,420 timed sentences and bounding boxes. Video up to 720p.',f'{state}. {len(transfer)} attempted, {count} verified, {len(transfer)-count} failed, {sum(int(r[2]) for r in good)} sentence rows linked','Metadata and source videos including partial downloads. No extracted clips.','https://arxiv.org/abs/2205.12870','','https://github.com/chevalierNoir/OpenASL','CC BY-NC-ND 4.0. Source media rights separate. MIT weight release unresolved.',count,2043,'verified video files')
 ok=write('dataset_catalogue.csv',cat)
 ok=write('download_progress.csv',progress) and ok
 print(now,free,'GiB free',valid,'How2Sign files',count,'OpenASL videos',flush=True)
 return ok and done and (hdone or hs=='Check incomplete files')
while True:
 try:
  if status():break
 except (OSError,ValueError,csv.Error) as exc:print(exc,flush=True)
 time.sleep(20)
