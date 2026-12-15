"""Source-specific V2 ingest. Run once per immutable dataset snapshot, or resume after interruption."""
from pathlib import Path
import csv, io, time, hashlib, zipfile, tarfile, shutil, threading, traceback, bisect
from collections import defaultdict, Counter, deque
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from isal import igzip_threaded
from capacity import Controller
from clips import make_clip,video
import av, orjson, PIL.Image

from storage_paths import DATA as ROOT
OUT = ROOT / 'V2.0'
SPLITS = ('train','val','test')
stats = {}
lock = threading.Lock()

controller=None
video_slots=threading.BoundedSemaphore(3)

def progress(name, **info):
    if controller:
        info.update(controller.snapshot())
    with lock:
        stats[name] = info
        free = shutil.disk_usage(ROOT).free
        temp = OUT/'status.tmp'
        temp.write_bytes(orjson.dumps(dict(updated=time.ctime(), free_GiB=round(free/2**30,2), jobs=stats), option=orjson.OPT_INDENT_2))
        for attempt in range(40):
            try:
                temp.replace(OUT/'status.json')
                break
            except PermissionError:
                time.sleep(.05)
        else:
            print('Status file locked, continuing processing',flush=True)
        if free < 34*2**30:
            raise RuntimeError('Low disk space')

def rows(path, sep=',', encoding='utf-8-sig'):
    with path.open(encoding=encoding,newline='') as f:
        yield from csv.DictReader(f,delimiter=sep,quoting=csv.QUOTE_NONE if sep=='\t' else csv.QUOTE_MINIMAL)

def seconds(s):
    h,m,t = s.split(':')
    return int(h)*3600+int(m)*60+float(t)

def inventory(name, archives):
    base = ROOT/name
    if name=='asl-alphabet':
        for split in ('test','train'):
            for p in sorted((base/('asl_alphabet_'+split)).rglob('*.jpg')):
                label = p.parent.name if split=='train' else p.stem.split('_')[0]
                yield p,None,[dict(id=p.name,split=split,label=label.lower() if len(label)>1 else label.upper())]
    elif name=='wlasl':
        for label_id,word in enumerate(orjson.loads((base/'start_kit/WLASL_v0.3.json').read_bytes())):
            for r in word['instances']:
                key=r['video_id']
                yield base/'start_kit/videos'/(key+'.mp4'),None,[dict(id=key,split=r['split'],label=word['gloss'],signer=r['signer_id'],original_box=r['bbox'],class_id=label_id,source_fps=r['fps'],frame_start=r['frame_start'],frame_end=r['frame_end'],url=r['url'])]
    elif name=='ms-asl':
        ref=base/'MS-ASL'
        splits={k:orjson.loads((ref/f'MSASL_{k}.json').read_bytes()) for k in SPLITS}
        classes=orjson.loads((ref/'MSASL_classes.json').read_bytes())
        synonyms=orjson.loads((ref/'MSASL_synonym.json').read_bytes())
        for r in rows(base/'selected.csv'):
            key=r['id']
            split,i=key.split('_')
            a=splits[split][int(i)]
            if a['url']!=r['url'] or classes[a['label']]!=a['text'] or a['label']!=int(r['class_id']):
                raise ValueError('MS-ASL annotation mismatch')
            y,x,Y,X=a['box']
            yield base/'sources'/(r['source']+'.mp4'),None,[dict(id=key,split=split,label=a['text'],class_id=a['label'],signer=a['signer_id'],source=r['source'],span=[a['start_time'],a['end_time']],box_xyxy=[x,y,X,Y],synonyms=[g for g in synonyms if a['text'] in g],wlasl_overlap=r['wlasl_source_matches'])]
    elif name=='openasl':
        boxes=orjson.loads((base/'bbox-v1.0.json').read_bytes())
        table=list(rows(base/'openasl-v1.0.tsv','\t'))
        splits=defaultdict(set)
        for r in table:
            splits[r['yid']].add(r['split'])
        for i,r in enumerate(table):
            key=r['yid']
            yield base/'videos'/(key+'.mp4'),None,[dict(id=f'{i:06d}',vid=r['vid'],row=i,split=r['split'],source=key,text=r['raw-text'],tokens=r['tokenized-text'],gloss=r['gloss'],span=[seconds(r['start']),seconds(r['end'])],box_xyxy=boxes[r['vid']],shared_source=len(splits[key])>1)]
    else:
        citizen=name=='asl-citizen'
        for p in sorted(base.glob('*.zip')):
            z=archives[p]=zipfile.ZipFile(p)
            mapping={}
            if citizen:
                for split in SPLITS:
                    with z.open('ASL_Citizen/splits/'+split+'.csv') as f:
                        for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                            key=r['Video file']
                            mapping['ASL_Citizen/videos/'+key]=dict(id=key,split=split,label=r['Gloss'].strip(),signer=r['Participant ID'],lex_code=r['ASL-LEX Code'])
            else:
                split=p.name.split('_')[0]
                for r in rows(base/('how2sign_'+split+'.csv'),'\t'):
                    key=r['SENTENCE_NAME']
                    mapping['raw_videos/'+key+'.mp4']=dict(id=key,split=split,text=r['SENTENCE'],source=r['VIDEO_ID'],original_span=[float(r['START']),float(r['END'])])
            for member in z.namelist():
                if member in mapping:
                    yield p,member,[mapping.pop(member)]
            for member,r in mapping.items():
                yield p,member,[r]

def decode(src,gpu=False):
    if gpu and (not controller or controller.metrics.get('vram_free') is None or controller.metrics['vram_free']>=1.5) and video_slots.acquire(False):
        try:
            return read_frames(src,True)
        except (av.error.FFmpegError,RuntimeError,ValueError,IndexError):
            pass
        finally:
            video_slots.release()
    return read_frames(src,False)

def read_frames(src,gpu):
    times=[]
    with video(src,gpu) as container:
        v=container.streams.video[0]
        v.codec_context.thread_count=1
        v.codec_context.options={'err_detect':'explode'}
        step=1/float(v.average_rate or 25)
        for frame in container.decode(v):
            if frame.is_corrupt or frame.time is None:
                raise ValueError('corrupt or missing timestamp')
            if times and frame.time<times[-1]:
                raise ValueError('non-monotonic timestamps')
            times.append(frame.time)
            if frame.duration:
                step=float(frame.duration*frame.time_base)
        if not times or (v.frames and len(times)!=v.frames):
            raise ValueError(f'decoded {len(times)} frames, container reports {v.frames}')
        length=times[-1]-times[0]+step
        if v.duration and float(v.duration*v.time_base)-length>max(.25,3*step):
            raise ValueError('short decode')
        return dict(decoder='nvdec' if v.codec_context.is_hwaccel else 'cpu',fps=float(v.average_rate or 0),width=v.codec_context.width,height=v.codec_context.height,frames=len(times),seconds=round(length,6),first_pts=times[0]),times

def inspect(job,archives):
    p,member,items=job
    data=dict(path=p.relative_to(ROOT).as_posix(),member=member)
    try:
        if 'span' in items[0]:
            r=items[0]
            target,meta=make_clip(p,r,OUT/p.parent.parent.name)
            with target.open('rb') as f:
                data['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            r.update(data,**meta,clip=target.relative_to(ROOT).as_posix(),status='ok')
            return items
        if member:
            z=archives[p]
            if member not in z.NameToInfo:
                raise FileNotFoundError(member)
            blob=z.read(member)
            src=io.BytesIO(blob)
            data['sha256']=hashlib.sha256(blob).hexdigest()
        else:
            with p.open('rb') as f:
                data['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            src=str(p)
        if p.suffix=='.jpg':
            with PIL.Image.open(src) as im:
                im.load()
                data.update(width=im.width,height=im.height,mode=im.mode)
        else:
            meta,times=decode(src,gpu=bool(member))
            data.update(meta)
        for r in items:
            flags=[]
            if 'lex_code' in r:
                n=data['frames']
                stride=3 if n>=160 else 2 if n>=96 else 1
                start=min(max(0,(n-64*stride)//2),{1:64,2:96,3:160}[stride])
                r['i3d_indices']=list(range(start,min(start+64*stride,n),stride))
                r['pad_at_load']=64-len(r['i3d_indices'])
            if 'frame_end' in r and r['frame_end']>1 and ('youtube' in r['url'] or 'youtu.be' in r['url']):
                if data['frames']!=r['frame_end']-r['frame_start']+1 or abs(data['fps']-25)>.001:
                    flags.append('check_source_frame_range')
            r.update(data,status='review' if flags else 'ok',flags=flags)
    except RuntimeError as e:
        if 'Low disk space' in str(e): raise
        for r in items:
            r.update(data,status='decode_error',error=str(e)[:240])
    except Exception as e:
        for r in items:
            r.update(data,status='missing' if isinstance(e,FileNotFoundError) else 'decode_error',error=str(e)[:240])
    return items

def manifest(name,n):
    if name in ('openasl','ms-asl'): (OUT/name).mkdir(exist_ok=True)
    archives={}
    jobs=list(inventory(name,archives))
    total=sum(len(j[2]) for j in jobs)
    labels=sorted({r['label'] for _,_,items in jobs for r in items if r['split']=='train' and 'label' in r})
    if labels:
        classes={s:i for i,s in enumerate(labels)}
        if name in ('ms-asl','wlasl'):
            classes={r['label']:r['class_id'] for _,_,items in jobs for r in items}
        if len(set(classes.values()))!=len(classes): raise ValueError('label collision')
        (OUT/(name+'.classes.json')).write_bytes(orjson.dumps(classes))
        for _,_,items in jobs:
            for r in items:
                r['class_id']=classes[r['label']]
    counts=Counter()
    devices=Counter()
    hashes={}
    duplicates=[]
    def record(r):
        counts[r['status']]+=1
        if 'decoder' in r: devices[r['decoder']]+=1
        if 'sha256' in r and 'span' not in r:
            pair=(r['split'],r.get('label',r.get('text')),r['id'])
            old=hashes.setdefault(r['sha256'],pair)
            if old!=pair:
                duplicates.append(dict(first=old,other=pair,cross_split=old[0]!=pair[0],different_target=old[1]!=pair[1]))
    with (OUT/(name+'.jsonl')).open('a+b') as f:
        f.seek(0)
        expected=(r for _,_,items in jobs for r in items)
        for line in f:
            if not line.endswith(b'\n'):
                f.truncate(f.tell()-len(line))
                break
            saved=orjson.loads(line)
            target=next(expected)
            if any(saved.get(k)!=target.get(k) for k in ('id','row','split','label','text')):
                raise ValueError('Manifest order or labels changed. Resume aborted.')
            record(saved)
        def report(state):
            f.flush()
            progress(name,state=state,total=total,processed=counts.total(),duplicates=len(duplicates),**devices,**counts)
        report('running')
        last=time.monotonic()
        pending=deque()
        def consume():
            nonlocal last
            for r in pending.popleft().result():
                f.write(orjson.dumps(r)+b'\n')
                record(r)
            if time.monotonic()-last>5:
                report('running')
                last=time.monotonic()
        skip=counts.total()
        executor=ThreadPoolExecutor
        with executor(n) as pool:
            for p,m,items in jobs:
                if skip:
                    k=min(skip,len(items))
                    skip-=k
                    items=items[k:]
                    if not items:
                        continue
                pending.append(pool.submit(controller.call,inspect,(p,m,items),archives))
                while len(pending)>=3*controller.limit:
                    consume()
            while pending:
                consume()
        for z in archives.values():
            z.close()
        (OUT/(name+'.duplicates.json')).write_bytes(orjson.dumps(duplicates))
        assert counts.total()==total
        report('complete')

def lex():
    paths=[ROOT/'asl-lex'/n for n in ('signdata.csv','signdataKEY.csv')]
    expected=['080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3','b7ff6dc0459d671f496c64784ad7ab777d0d7ca00764ecf29033f1e4651b83a6']
    for p,h in zip(paths,expected):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(p.name+' checksum mismatch')
    entries=list(rows(paths[0],encoding='latin1'))
    lookup={r['Code']:[r['EntryID'],r['LemmaID']] for r in entries}
    assert len(lookup)==len(entries) and '' not in lookup
    (OUT/'asl-lex.json').write_bytes(orjson.dumps(lookup))
    progress('asl-lex',state='complete',codes=len(lookup),entries=len(set(r[0] for r in lookup.values())))

def validate_pose_batch(batch):
    counts=Counter()
    for key,blob in batch:
        try:
            people=orjson.loads(blob)['people']
            if not isinstance(people,list) or any(not p['pose_keypoints_2d'] or len(p['pose_keypoints_2d'])%3 for p in people):
                raise ValueError()
            kind='with_pose' if people else 'no_people'
        except (ValueError,KeyError,TypeError):
            kind='invalid_json_or_pose'
        counts[key,kind]+=1
    return counts

def pose(requested,n):
    for path in sorted((ROOT/'how2sign').glob('*.tar.gz')):
        split=path.name.split('_')[0]
        name='pose-'+split
        if name!=requested: continue
        dest=OUT/(name+'.json')
        if dest.exists():
            progress(name,state='previously indexed')
            continue
        groups=defaultdict(Counter)
        totals=Counter()
        last=0
        pending=deque()
        def collect():
            key,future=pending.popleft()
            try:
                meta,_=future.result()
                groups[key]['preview_frames']=meta['frames']
                kind='preview'
            except Exception:
                kind='preview_error'
            totals[kind]+=1
            groups[key][kind]+=1
        batches=deque()
        batch=[]
        def receive():
            for (key,kind),count in batches.popleft().result().items():
                groups[key][kind]+=count
                totals[kind]+=count
        def submit():
            batches.append(parsers.submit(validate_pose_batch,batch))
            while len(batches)>=min(8,controller.limit):
                receive()
        with (ThreadPoolExecutor(n) as pool, ProcessPoolExecutor(max_workers=min(4,n)) as parsers,
              igzip_threaded.open(str(path),'rb',threads=1) as reader,
              tarfile.open(fileobj=reader,mode='r|',bufsize=16384,stream=True) as tar):
            for m in tar:
                if not m.isfile():
                    continue
                if m.name.endswith('.json'):
                    key=m.name.split('/')[-2]
                    batch.append((key,tar.extractfile(m).read()))
                    if len(batch)>=256:
                        submit()
                        batch=[]
                    kind=None
                elif m.name.endswith('.mp4'):
                    key=Path(m.name).stem
                    pending.append((key,pool.submit(controller.call,decode,io.BytesIO(tar.extractfile(m).read()),True)))
                    while len(pending)>=2*controller.limit:
                        collect()
                    kind=None
                else:
                    continue
                if time.monotonic()-last>5:
                    progress(name,state='running',groups=len(groups),parser_batches=len(batches),**totals)
                    last=time.monotonic()
            if batch: submit()
            while batches: receive()
            while pending: collect()
            # Consume the gzip footer so CRC failures are surfaced.
            while reader.read(1024*1024): pass
        temp=dest.with_suffix('.tmp')
        temp.write_bytes(orjson.dumps(dict(groups)))
        temp.replace(dest)
        progress(name,state='complete',groups=len(groups),**totals)

def run(name):
    controller.start(name)
    try:
        progress(name,state='starting')
        if name=='asl-lex':
            lex()
        elif name.startswith('pose-'):
            pose(name,controller.maximum)
        else:
            manifest(name,controller.maximum)
    except Exception as e:
        traceback.print_exc()
        progress(name,state='failed',error=str(e))
        if 'Low disk space' in str(e):
            raise
    finally:
        controller.finish()

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    state=OUT/'status.json'
    if not state.exists(): (OUT/'started.txt').write_text(str(time.time()))
    plan=['asl-lex','wlasl','asl-alphabet','ms-asl','asl-citizen','how2sign',
          'pose-test','pose-val','pose-train','openasl']
    old=orjson.loads(state.read_bytes())['jobs'] if state.exists() else {}
    controller=Controller()
    for name in plan:
        pose_job=name.startswith('pose-')
        result=OUT/(name+('.json' if pose_job or name=='asl-lex' else '.duplicates.json'))
        if result.exists() and (pose_job or (old.get(name,{}).get('state')=='complete' and
                (name=='asl-lex' or (OUT/(name+'.jsonl')).exists()))):
            print('Skipping completed',name)
            stats[name]=old.get(name,{}).copy()
            stats[name]['state']='complete'
            continue
        print(time.ctime(),'Starting',name,flush=True)
        run(name)
        print(time.ctime(),name,stats[name]['state'],flush=True)
    if any(v.get('state')=='failed' for v in stats.values()):
        raise SystemExit(1)
