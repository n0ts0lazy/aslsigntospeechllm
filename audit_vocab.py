"""Training-only Qwen3.5 BPE audit. Run from project root with the V2 interpreter."""
import collections, json, sys, unicodedata, hashlib
from pathlib import Path
from download_qwen import DEST, REV, ROOT
D=ROOT/'.cache'/'vocabulary'
D.mkdir(parents=True,exist_ok=True)

import tokenizers
from tokenizers import Tokenizer
data=Path(r'G:\sign2speech\dataset\V2.0\selection')
load=lambda f:json.loads((DEST/f).read_text(encoding='utf8'))
j=load('tokenizer.json'); c=load('tokenizer_config.json')
m=j['model']; v=m['vocab']; n=len(v); N=load('config.json')['text_config']['vocab_size']
assert set(v.values())==set(range(n))
j['added_tokens']=[dict(t,id=int(i)) for i,t in c['added_tokens_decoder'].items()]
orig=Tokenizer.from_str(json.dumps(j,ensure_ascii=False))
assert all(orig.token_to_id(t['content'])==t['id'] for t in j['added_tokens'])
parents=collections.defaultdict(list)
for pair in m['merges']:
 a,b=pair.split(' ');parents[v[a+b]].extend([v[a],v[b]])
def closure(ids):
 out=set(ids); stack=list(out)
 while stack:
  for x in parents.get(stack.pop(),()):
   if x not in out:out.add(x);stack.append(x)
 return out
def enc(tok,ls):
 return [e.ids for e in tok.encode_batch_fast(ls,add_special_tokens=False)]
groups=collections.defaultdict(list)
report=dict(revision=REV,tokenizers=tokenizers.__version__,files={},counts={},tests={})
for task in ('sentences','words','alphabet'):
 f=data/(task+'_train.jsonl')
 report['files'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 for line in f.open(encoding='utf8'):
  row=json.loads(line);groups[task+'/'+row['dataset']].append(row['text' if task=='sentences' else 'label'])
seen=set();alltexts=[];refs=[]
for k,ls in groups.items():
 seq=enc(orig,ls);ids={i for s in seq for i in s};seen.update(ids)
 report['counts'][k]=[len(ls),sum(map(len,seq)),len(ids)]
 alltexts+=ls;refs+=seq
 if k.startswith('sentences/'):report['sentence_union']=len(seen)
report['union']=len(seen); report['rows']=len(refs)
# Keep every tokenizer primitive, all reserved tail slots, and every parent of a retained BPE token.
roots=set(range(n))-set(parents)
report['primitive']=len(roots)
core=closure(seen|roots|set(range(n,N)))
report['corpus_closure']=len(core)
probes=[c['chat_template'],'<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>Translate ASL to English.<|im_end|>\n<|im_start|>assistant\n','<think>Check the name, number and negation.</think>','<tool_call>{"name":"translate"}</tool_call>','Zoë, María, D’Angelo and José paid £13.50 in 2026.','A-B-C. No, I did not say 17.']+[t['content'] for t in j['added_tokens']]
pref=enc(orig,probes);core=closure(core|{x for r in pref for x in r})
report['protected']=len(core)
def rank(i):
 s=orig.decode([i],skip_special_tokens=False)
 letters=[ch for ch in s if ch.isalpha()]
 return (-1 if s.isascii() else 2 if '\ufffd' in s else 1 if any('LATIN' not in unicodedata.name(ch,'') for ch in letters) else 0,i)
order=sorted(set(range(n))-core,key=lambda i:({-1:0,0:1,2:2,1:3}[rank(i)[0]],i))
report['original_classes']=dict(collections.Counter(rank(i)[0] for i in range(n)))
for size in (len(core),65536,98304,131072,147456):
 keep=core.copy()
 for i in order:
  if len(keep)>=size:break
  if i in keep:continue
  extra=closure([i])-keep
  if len(keep)+len(extra)<=size:keep.update(extra)
 assert len(keep)==size and closure(keep)==keep
 old=sorted(keep);remap={o:i for i,o in enumerate(old)}
 new=dict(j,model=dict(m,vocab={s:remap[i] for s,i in v.items() if i in keep},merges=[p for p in m['merges'] if v[p.replace(' ','')] in keep]),added_tokens=[dict(t,id=remap[t['id']]) for t in j['added_tokens']])
 tok=Tokenizer.from_str(json.dumps(new,ensure_ascii=False))
 mismatches=roundtrip=0
 for st in range(0,len(refs),4096):
  texts=alltexts[st:st+4096];got=enc(tok,texts)
  mismatches+=sum([old[i] for i in s]!=r for s,r in zip(got,refs[st:st+4096]))
  roundtrip+=sum(a!=unicodedata.normalize('NFC',b) for a,b in zip(tok.decode_batch(got,skip_special_tokens=False),texts))
 assert [[old[i] for i in s] for s in enc(tok,probes)]==pref
 report['tests'][size]=dict(mismatches=mismatches,nfc_decode_errors=roundtrip,probes=len(pref),saved_bytes=(N-size)*5664,iq_saved_bytes=(N-size)*5120,video_id=remap[248057])
 report['tests'][size]['script_classes']=dict(collections.Counter(rank(x)[0] for x in keep if x<n))
 print(size,report['tests'][size],flush=True)
 if size in (98304,131072,147456):
  (D/f'new_to_old_{size}.json').write_text(json.dumps(old),encoding='utf8')
 (D/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
