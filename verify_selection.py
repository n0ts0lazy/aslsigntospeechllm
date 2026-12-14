"""Check exported training manifests independently against the intake and on-disk inventory."""
from collections import Counter,defaultdict
import csv,hashlib,zipfile
import orjson
from build_selection import ROOT,BASE,OUT,WORD,ALPHA,SOURCES,SPLITS,read,records,dump

def validate():
    summary=read(OUT/'summary.json')
    model=read(OUT/'classifier.json')
    word=model['word_classes']
    digest=hashlib.sha256(orjson.dumps([(x['key'],x['sources']) for x in word],option=orjson.OPT_SORT_KEYS)).hexdigest()
    assert digest==model['mapping_sha256']==summary['mapping_sha256']
    assert [r['id'] for r in word]==list(range(len(word)))
    assert len({r['key'] for r in word})==len(word)
    for entry in word:
        for s in entry['sources']:
            assert model['source_to_word'][s['dataset']][s['label']]==entry['id']
    pending={}
    counts=defaultdict(Counter)
    speakers=defaultdict(lambda:defaultdict(set))
    hashes=set()
    codes=set()
    source_split={}
    held=set()
    observed=defaultdict(Counter)
    with (OUT/'excluded.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            k=r['dataset'],r['id']
            assert k not in held and r['reasons']
            held.add(k)
    for manifest in sorted(OUT.glob('*.jsonl')):
        task,split=manifest.stem.split('_')
        with manifest.open('rb') as f:
            for line in f:
                row=orjson.loads(line)
                d=row['dataset']
                i=d,row['id']
                assert i not in held and i not in pending
                pending[i]=(row,split)
                counts[d][split]+=1
                if split!='diagnostic':
                    assert row['sha256'] not in hashes, i
                    hashes.add(row['sha256'])
                    assert source_split.setdefault(row['source'],split)==split, i
                else:assert d==ALPHA
                if task=='words':
                    assert d in WORD
                    n=row['word_id']
                    assert model['source_to_word'][d][row['label']]==n
                    assert dict(dataset=d,label=row['label'],source_id=row['source_id']) in word[n]['sources']
                    speakers[d][row['signer']].add(split)
                    if split=='train':
                        codes.add(n)
                        assert 0<row['optional_sampling_weight']<=1
                    else:assert 'optional_sampling_weight' not in row
                    observed[n][split]+=1
                elif task=='alphabet':
                    assert model['alphabet_classes'][row['label']]==row['alphabet_id']
                else:
                    assert task=='sentences' and row['text'].strip()
    assert codes==set(range(len(word)))
    assert all(observed[r['id']]==Counter(r['counts']) for r in word)
    overlap={k:sum(len(s)>1 for s in groups.values()) for k,groups in speakers.items()}
    assert not overlap['asl-citizen'] and not overlap['ms-asl']
    assert dict(counts)==summary['selected']
    zips={}
    folders={}
    total=0
    for d in SOURCES:
        for num,r in enumerate(records(d),1):
            total+=1
            i=d,r['id']
            if i in held:
                held.remove(i)
                continue
            row,split=pending.pop(i)
            assert row['line']==num and r['sha256']==row['sha256'] and r['status']=='ok'
            assert split=={'valid':'val'}.get(r['split'],r['split']) or (d==ALPHA and split=='diagnostic' and r['split']=='test')
            assert row['path']==r.get('clip',r['path']) and row['member']==r.get('member')
            if d in WORD:assert row['label']==r['label'] and row['source_id']==r['class_id']
            if 'text' in row:assert r['text']==row['text']
            p=ROOT/row['path']
            if row['member']:
                if p not in zips:
                    with zipfile.ZipFile(p) as z:
                        zips[p]={m.filename for m in z.infolist() if m.file_size>0}
                assert row['member'] in zips[p]
            else:
                if p.parent not in folders:folders[p.parent]={x.name for x in p.parent.iterdir() if x.is_file()}
                assert p.name in folders[p.parent]
    assert not held and not pending
    sizes={split:sum(c[split] for c in counts.values()) for split in (*SPLITS,'diagnostic')}
    result=dict(verified_media_rows=total,active_and_diagnostic=sum(sizes.values()),by_split=sizes,
                excluded=total-sum(sizes.values()),cross_split_exact_hashes=0,shared_sources_across_active_splits=0,
                missing_selected_paths=0,trainable_word_ids=len(word),shared_signer_ids_within_source=overlap,
                mapping_sha256=digest)
    dump('verified.json',result)
    print(result)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run checks without -O')
    validate()
