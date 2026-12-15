"""Build reproducible training selections from the completed V2 intake. No media writes."""
import csv
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qs,urlparse
import orjson

from storage_paths import DATA as ROOT
BASE=ROOT/'V2.0'
OUT=BASE/'selection'
WORD=('asl-citizen','wlasl','ms-asl')
SENT=('how2sign','openasl')
ALPHA='asl-alphabet'
SPLITS=('train','val','test')
RANK={'train':0,'val':1,'test':2}
SOURCES=WORD+SENT+(ALPHA,)

def read(path):
    return orjson.loads(path.read_bytes())

def dump(name,data):
    (OUT/name).write_bytes(orjson.dumps(data,option=orjson.OPT_INDENT_2|orjson.OPT_SORT_KEYS))

def write_table(name,fields,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)

def records(name):
    with (BASE/(name+'.jsonl')).open('rb') as f:
        for line in f:
            yield orjson.loads(line)

def normal(s):
    return ' '.join(unicodedata.normalize('NFC',s).casefold().replace('_',' ').split())

def family(s):
    return re.sub(r'(?<=[a-z])[0-9]+$','',re.sub(r'[^a-z0-9]','',normal(s)))

def source(name,r):
    if name=='wlasl':
        u=urlparse(r['url'])
        if u.hostname=='youtu.be':return 'yt:'+u.path.strip('/')
        if u.hostname in ('www.youtube.com','youtube.com'):
            return 'yt:'+parse_qs(u.query)['v'][0]
        return 'url:'+r['url']
    if name in ('ms-asl','openasl'):return 'yt:'+r['source']
    if name=='how2sign':return 'how:'+r['source']
    return name+':'+r['id']

def vocabulary(links,lex):
    maps={d:read(BASE/(d+'.classes.json')) for d in WORD}
    by_family=defaultdict(list)
    by_code=defaultdict(set)
    for d,labels in maps.items():
        for label in labels:
            by_family[family(label)].append((d,label))
    for label,code in links.items():by_code[code].add(label)
    identity={(d,l):d+':'+l for d,m in maps.items() for l in m}
    pairs=[]
    for key,items in sorted(by_family.items()):
        if len(items)<2:continue
        citizen=[s for d,s in items if d=='asl-citizen']
        others=[(d,s) for d,s in items if d!='asl-citizen']
        if not others:continue
        match=False
        if len(items)==2 and len(citizen)==1:
            anchor=citizen[0]
            code=links[anchor]
            entry,lemma=lex.get(code,('',''))
            # Only pool unambiguous matching gloss strings. Keep all other senses distinct.
            match=(len(by_code[code])==1 and normal(anchor)==normal(others[0][1])==normal(entry)==normal(lemma)
                   and not any(c.isdigit() for c in anchor) and len(anchor)>1)
            if match:identity[others[0]]=identity['asl-citizen',anchor]
        pairs.append([key,'provisional gloss match' if match else 'keep separate',*[ ' | '.join(s for src,s in items if src==d) for d in WORD]])
    write_table('gloss_matches.csv',['candidate','decision',*WORD],pairs)
    return identity,maps

def run():
    OUT.mkdir(exist_ok=True)
    state=read(BASE/'status.json')['jobs']
    if not all(state[d]['state']=='complete' for d in (*SOURCES,'asl-lex','pose-test','pose-train','pose-val')):
        raise RuntimeError('Wait for intake to finish')
    lex=read(BASE/'asl-lex.json')
    links={}
    for r in records('asl-citizen'):
        assert links.setdefault(r['label'],r['lex_code'])==r['lex_code']
    identity,maps=vocabulary(links,lex)
    alphabet=read(BASE/(ALPHA+'.classes.json'))
    pose={s:read(BASE/f'pose-{s}.json') for s in SPLITS}
    hashes=defaultdict(list)
    targets={}
    reasons=defaultdict(set)
    review=[]
    idx={}
    by_source=defaultdict(list)
    counts=Counter()
    for d in SOURCES:
        for line,r in enumerate(records(d),1):
            i=(d,r['id'])
            assert i not in idx
            split='val' if r['split']=='valid' else r['split']
            assert split in SPLITS
            counts[d]+=1
            src=source(d,r)
            idx[i]=(split,src,line)
            if d in WORD:
                assert maps[d][r['label']]==r['class_id']
                targets[i]=identity[d,r['label']]
            elif d==ALPHA:
                assert alphabet[r['label']]==r['class_id']
                targets[i]=r['label']
            else:targets[i]=r['text']
            if r['status']!='ok':
                reasons[i].add(r['status'] if r['status']!='review' else 'source_frame_mismatch')
            if 'sha256' not in r:continue
            hashes[r['sha256']].append(i)
            if d in SENT and not r['text'].strip():reasons[i].add('empty_text')
            if d=='openasl' and not r['tokens'].strip():reasons[i].add('empty_tokens')
            if d=='ms-asl' and abs(r['frames']-(r['span'][1]-r['span'][0])*r['fps'])>1.01:
                reasons[i].add('timing_review')
            if d=='how2sign':
                info=pose[split].get(r['id'],{})
                if info.get('preview_error'):review.append([*i,'preview_error','RGB retained'])
                if info.get('with_pose',0)!=r['frames']:
                    review.append([*i,'pose_count_mismatch','RGB only'])
                if r['frames']<4:review.append([*i,'under_four_frames','inspect motion'])
                if r['frames']==1:reasons[i].add('single_frame')
            if d=='openasl' and r.get('frames')==1:reasons[i].add('single_frame')
        assert counts[d]==state[d]['total']
    # A mislabeled copy compromises the whole hash group, even across splits.
    duplicates=[]
    for h,members in hashes.items():
        if len(members)<2:continue
        different=len({targets[i] for i in members})>1
        for i in members:
            if different:reasons[i].add('conflicting_targets')
            duplicates.append([h,*i,idx[i][0],targets[i],different])
    # Keep an evaluation source exclusively in its highest priority official split.
    for i,(split,src,line) in idx.items():
        if i[0]!=ALPHA and not reasons.get(i):by_source[src].append(i)
    overlaps=[]
    for src,members in by_source.items():
        splits=Counter(idx[i][0] for i in members)
        if len(splits)<2:continue
        winner=max(splits,key=RANK.get)
        overlaps.append([src,winner,*[splits[s] for s in SPLITS]])
        for i in members:
            if idx[i][0]!=winner:reasons[i].add('source_in_heldout_split')
    for members in hashes.values():
        if len(members)<2:continue
        candidates=[i for i in members if not reasons.get(i) and i[0]!=ALPHA]
        candidates.sort(key=lambda i:(-RANK[idx[i][0]],i))
        for i in candidates[1:]:reasons[i].add('exact_copy')
    train=Counter(targets[i] for i in idx if i[0] in WORD and idx[i][0]=='train' and not reasons.get(i))
    for i in idx:
        if i[0] in WORD and targets[i] not in train:reasons[i].add('no_training_example')
    labels=sorted(train)
    label_ids={k:i for i,k in enumerate(labels)}
    aliases=defaultdict(list)
    label_counts=defaultdict(Counter)
    for i,(s,src,line) in idx.items():
        if i[0] in WORD and not reasons.get(i):label_counts[targets[i]][s]+=1
    crosswalk=[]
    for (d,l),k in sorted(identity.items()):
        anchor=k.split(':',1)[1] if k.startswith('asl-citizen:') else None
        code=links.get(anchor,'')
        entry,lemma=lex.get(code,('',''))
        aliases[k].append(dict(dataset=d,label=l,source_id=maps[d][l]))
        crosswalk.append([d,l,maps[d][l],label_ids.get(k,''),k,code,entry,lemma])
    write_table('vocabulary.csv',['dataset','label','source_id','word_id','key','lex_code','entry','lemma'],crosswalk)
    model=[dict(id=n,key=k,display=k.split(':',1)[1],sources=aliases[k],counts=dict(label_counts[k])) for n,k in enumerate(labels)]
    write_table('class_coverage.csv',['word_id','key','train','validation','test','single_training_example','optional_sampling_weight'],
                ([n,k,*[label_counts[k][s] for s in SPLITS],train[k]==1,round(1/math.sqrt(train[k]),9)] for n,k in enumerate(labels)))
    digest=hashlib.sha256(orjson.dumps([(x['key'],x['sources']) for x in model],option=orjson.OPT_SORT_KEYS)).hexdigest()
    dump('classifier.json',dict(mapping_sha256=digest,word_classes=model,alphabet_classes=alphabet,
         source_to_word={d:{l:label_ids.get(identity[d,l]) for l in maps[d]} for d in WORD}))
    write_table('duplicates.csv',['sha256','dataset','id','split','target','conflict'],duplicates)
    write_table('source_overlap.csv',['source','reserved_for',*SPLITS],overlaps)
    write_table('review.csv',['dataset','id','flag','action'],review)
    write_table('excluded.csv',['dataset','id','split','input_line','reasons'],
                ([*i,idx[i][0],idx[i][2],' | '.join(sorted(v))] for i,v in reasons.items() if v))
    retained=defaultdict(Counter)
    from contextlib import ExitStack
    with ExitStack() as stack:
        files={}
        for d in SOURCES:
            task='words' if d in WORD else 'sentences' if d in SENT else 'alphabet'
            for line,r in enumerate(records(d),1):
                i=(d,r['id'])
                if reasons.get(i):continue
                s,src,_=idx[i]
                if d==ALPHA and s=='test':s='diagnostic'
                path=OUT/f'{task}_{s}.jsonl'
                if path not in files:files[path]=stack.enter_context(path.open('wb'))
                record=dict(dataset=d,id=r['id'],line=line,source=src,sha256=r['sha256'],path=r.get('clip',r['path']),member=r.get('member'))
                if task=='words':
                    key=targets[i]
                    record.update(word_id=label_ids[key],label=r['label'],source_id=r['class_id'],signer=r['signer'])
                    if s=='train':record['optional_sampling_weight']=round(1/math.sqrt(train[key]),9)
                elif task=='sentences':
                    record.update(text=r['text'],frames=r['frames'])
                    if d=='how2sign':
                        info=pose[s].get(r['id'],{})
                        record['pose_count_matches']=info.get('with_pose',0)==r['frames']
                else:record.update(label=r['label'],alphabet_id=r['class_id'])
                files[path].write(orjson.dumps(record)+b'\n')
                retained[d][s]+=1
    summary=dict(input_rows=dict(counts),selected={d:dict(c) for d,c in retained.items()},
        held_out={d:counts[d]-sum(retained[d].values()) for d in SOURCES},
        exclusion_flags=dict(Counter(reason for v in reasons.values() for reason in v)),
        exact_conflict_groups=len({r[0] for r in duplicates if r[-1]}),
        exact_conflict_rows=sum(r[-1] for r in duplicates),shared_sources=len(overlaps),
        provisional_merges=len(identity)-len(set(identity.values())),untrained_keys=len(set(identity.values())-set(train)),
        trainable_word_ids=len(labels),singleton_training_ids=sum(x==1 for x in train.values()),
        word_ids_without_val=sum(not label_counts[k]['val'] for k in labels),
        word_ids_without_test=sum(not label_counts[k]['test'] for k in labels),
        mapping_sha256=digest)
    dump('summary.json',summary)
    print((OUT/'summary.json').read_text())

if __name__=='__main__':run()
