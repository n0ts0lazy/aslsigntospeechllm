import csv,os,time,shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
root=DATA
a=root/'_acquisition'
rows=[
('ASL Alphabet','asl-alphabet','Retain alphabet recognition and compare against V1','29 classes','87,000 training images plus supplied test stills','Existing','https://doi.org/10.34740/KAGGLE/DSV/29550','','https://www.kaggle.com/datasets/grassknoted/asl-alphabet','GPL 2.0 listed on Kaggle'),
('WLASL v0.3','wlasl','Benchmark isolated words and audit cross-dataset label conflicts','2,000 glosses','21,083 videos','Existing','https://openaccess.thecvf.com/content_WACV_2020/papers/Li_Word-level_Deep_Sign_Language_Recognition_from_Video_A_New_Large-scale_WACV_2020_paper.pdf','','https://github.com/dxli94/WLASL','C-UDA 1.0 and repository academic use statement'),
('ASL Citizen','asl-citizen','Test isolated word recognition on unseen signers in varied environments','2,731 signs','83,399 videos from 52 signers','Downloading','https://arxiv.org/abs/2304.05934','','https://www.microsoft.com/en-us/research/project/asl-citizen/','Microsoft Research License. Noncommercial research only'),
('ASL-LEX 2.0','asl-lex','Normalize sign vocabulary and link phonological properties','2,723 entries','Core metadata and field key only','Complete. Both OSF SHA-256 hashes verified','https://doi.org/10.1093/deafed/enaa038','https://doi.org/10.3758/s13428-016-0742-0','https://asl-lex.org/download.html','CC BY 4.0 for metadata. Reference videos excluded'),
('MS-ASL','ms-asl','Investigate unmatched labels for possible vocabulary expansion','105 candidate labels of 1,000','1,838 selected annotations from 765 sources','Downloading','https://arxiv.org/abs/1812.01053','','https://www.microsoft.com/en-us/research/project/ms-asl/','C-UDA 0.1 for supplied materials. Third-party video rights separate')]
def size(folder):
 return sum(f.stat().st_size for base,dirs,files in os.walk(folder) for f in (Path(base)/n for n in files) if f.is_file())
def write(name,records):
 p=root/name
 t=a/(name+'.tmp')
 with t.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(records)
 try:t.replace(p)
 except PermissionError:print('File open',p,flush=True)
def status():
 now=time.strftime('%Y-%m-%d %H:%M:%S %z')
 free=round(shutil.disk_usage(root).free/2**30,2)
 stats=[['Dataset','Status','Completed','Target','Unit','Percent','Free_GiB','Updated']]
 table=[['Dataset name','Objective to include','Vocabulary','Acquisition scope','Status','Storage bytes','Storage GiB','Storage basis','Citation link','Additional citation','Source link','Dataset terms summary','Local directory','Updated']]
 for name,sub,obj,vocab,scope,state,cite,cite2,source,terms in rows:
  d=root/sub
  count=target=1;unit='collection'
  basis='Source directory including archives, excluding V1 caches'
  if sub=='asl-citizen':
   target=45924134223
   count=min(target,len((a/'citizen.blocks').read_text().splitlines())*33554432)
   unit='bytes logged'
   if (d/'ASL_Citizen.zip').exists():state='Complete. ZIP CRC verified';count=target
   elif (a/'citizen.err').stat().st_size:state='Check transfer log'
   elif count==target:state='Checking ZIP and computing SHA-256'
   basis='Preallocated ZIP capacity. See download_progress.csv for bytes received'
  if sub=='ms-asl':
   count=sum((d/'sources'/(r['source']+'.mp4')).is_file() for r in csv.DictReader(open(d/'selected.csv',encoding='utf8')));target=1838;unit='annotations with local sources'
   src=list(csv.DictReader(open(d/'sources_log.csv',encoding='utf8')))
   n=len({x['source'] for x in src})
   state=('In progress' if n<765 else 'Finished attempts')+f'. {n}/765 sources logged and {count}/1838 annotations with local sources'
   basis='Metadata and original source files excluding V2 outputs'
  if sub=='asl-lex':count=target=2723;unit='entries'
  if sub in ('wlasl','asl-alphabet'):
   if sub not in static:static[sub]=size(d)
   b=static[sub]
  else:b=size(d)
  stats.append([name,state,count,target,unit,round(100*count/target,2),free,now])
  table.append([name,obj,vocab,scope,state,b,round(b/2**30,6),basis,cite,cite2,source,terms,str(d),now])
 write('dataset_catalogue.csv',table)
 write('download_progress.csv',stats)
 return n==765 and (root/'asl-citizen/ASL_Citizen.zip').exists()
static={}
while True:
 try:
  if status():break
 except (OSError,ValueError) as exc:print(exc,flush=True)
 time.sleep(20)
