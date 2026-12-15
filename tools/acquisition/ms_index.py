import csv, json, collections
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA
from urllib.parse import parse_qs,urlparse
root=DATA/'ms-asl'
def key(url):
 u=urlparse(url)
 return parse_qs(u.query).get('v',[u.path.strip('/') if u.hostname=='youtu.be' else url])[0]
w=collections.defaultdict(list)
for row in json.load(open(DATA/'wlasl/start_kit/WLASL_v0.3.json',encoding='utf8')):
 for clip in row['instances']:w[key(clip['url'])].append(clip['video_id'])
labels={int(r['ms_asl_id']) for r in csv.DictReader(open(root/'MS-ASL-candidates.csv',encoding='utf-8-sig'))}
rows=[]
for split in ['train','val','test']:
 for i,r in enumerate(json.load(open(root/'MS-ASL'/('MSASL_'+split+'.json'),encoding='utf8'))):
  if r['label'] not in labels:continue
  k=key(r['url'])
  rows.append(dict(id=f'{split}_{i}',source=k,gloss=r['text'],class_id=r['label'],start=r['start_time'],end=r['end_time'],signer=r['signer_id'],url=r['url'],wlasl_source_matches=' '.join(w.get(k,[]))))
print(len(rows),len(set(r['source'] for r in rows)),sum(bool(r['wlasl_source_matches']) for r in rows),collections.Counter(urlparse(r['url']).hostname for r in rows))
with open(root/'selected.csv','w',encoding='utf8',newline='') as f:
 c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
print(rows[0])
print(sum(1 for _ in csv.DictReader(open(DATA/'asl-lex/signdata.csv',encoding='latin1'))))
