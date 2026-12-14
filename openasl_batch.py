"""Run the OpenASL stage alone, after the How2Sign indexes have been committed."""
import multiprocessing as mp
import shutil
import fast_clips
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
import sqlite3
import time
import traceback

import orjson
import prepare as prep
from capacity import Controller

OUT=prep.OUT
NAME='openasl'
GROUPS=4

def worker(inbox,answers,rows):
    # Outstanding jobs are controlled globally. Threads are created on demand.
    prep.make_clip=fast_clips.make_clip
    def lane(job):
        try:
            data=prep.inspect(job,{})[0]
            data['intermediate_preset']='ultrafast'
            answers.put((job[2][0]['row'],orjson.dumps(data),None))
        except BaseException:
            answers.put((job[2][0]['row'],None,traceback.format_exc()))
    with ThreadPoolExecutor(max_workers=rows) as pool:
        while True:
            try:
                job=inbox.get(timeout=2)
            except Empty:
                if not mp.parent_process().is_alive():
                    return
                continue
            if job is None:
                return
            pool.submit(lane,job)

def next_limit(limit,m,completed):
    pressure=(m['ram_free']<6 or m['disk_ms']>30 or
              (m['vram_free'] is not None and m['vram_free']<2))
    if pressure:
        return max(1,int(limit*.75))
    if m['cpu_pct']>=99 and limit>32:
        return max(32,limit-2)
    if completed and m['cpu_pct']<94 and m['ram_free']>8 and m['disk_ms']<15:
        return limit+max(2,limit//8)
    return limit

def load_checkpoints():
    state=orjson.loads((OUT/'status.json').read_bytes())['jobs']
    for name in ('asl-lex','wlasl','asl-alphabet','ms-asl','asl-citizen','how2sign',
                 'pose-test','pose-val','pose-train'):
        item=state[name].copy()
        if name.startswith('pose-'):
            groups=orjson.loads((OUT/(name+'.json')).read_bytes())
            totals=Counter()
            for row in groups.values():
                totals.update({k:v for k,v in row.items() if k!='preview_frames'})
            item.update(totals,groups=len(groups),state='complete',busy=0,parser_batches=0)
        if item['state']!='complete':
            raise RuntimeError('Previous stage unfinished: '+name)
        prep.stats[name]=item

def run():
    load_checkpoints()
    (OUT/NAME).mkdir(exist_ok=True)
    jobs=list(prep.inventory(NAME,{}))
    db=sqlite3.connect(OUT/'openasl-progress.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS result (id INTEGER PRIMARY KEY, data BLOB NOT NULL)')
    completed=set()
    counts=Counter()
    decoders=Counter()
    output_bytes=0
    work_done=0.
    sizes={r['source']:int(r['width'])*int(r['height']) for r in prep.rows(prep.ROOT/'openasl/transfer.csv') if r['status']=='ok'}
    def work(r):
        pixels=sizes.get(r['source'],0)
        return .3+.7*pixels*max(0,r['span'][1]-r['span'][0])/2192279 if pixels else 0
    total_work=sum(work(items[0]) for _,_,items in jobs)
    rendered_seconds=0.
    existing={p.stem for p in (prep.ROOT/'openasl/videos').glob('*.mp4')}
    seconds=sum(max(0,r['span'][1]-r['span'][0]) for _,_,items in jobs for r in items if r['source'] in existing)
    def record(i,r):
        nonlocal output_bytes,rendered_seconds,work_done
        work_done+=work(r)
        if r.get('clip'):
            output_bytes+=r['output_bytes']
            rendered_seconds+=r['span'][1]-r['span'][0]
        counts[r['status']]+=1
        if 'decoder' in r:
            decoders[r['decoder']]+=1
        completed.add(i)
    for i,raw in db.execute('SELECT id,data FROM result'):
        r=orjson.loads(raw)
        if r.get('intermediate_preset')!='ultrafast':
            raise ValueError('Cannot mix intermediate encoder settings')
        if r['vid']!=jobs[i][2][0]['vid'] or r['row']!=i:
            raise ValueError('Annotation snapshot changed')
        if r.get('clip') and not (prep.ROOT/r['clip']).is_file():
            continue
        record(i,r)
    c=Controller()
    c.limit=32
    c.name=NAME
    c.metrics=c.sample()
    c.begin=time.time()
    prep.controller=c
    inbox=mp.Queue()
    answers=mp.Queue()
    procs=[mp.Process(target=worker,args=(inbox,answers,len(jobs))) for _ in range(GROUPS)]
    started=len(completed)
    prior_work=work_done
    print(time.ctime(),'OpenASL start',len(jobs),'rows',started,'saved',GROUPS,'processes',c.limit,'initial slots',flush=True)
    for p in procs:
        p.start()
    pending=set()
    previous=started
    last=time.monotonic()
    committed=0
    def report(state):
        nonlocal previous,last
        if state=='running' and time.monotonic()-last>=5:
            target=next_limit(c.limit,c.metrics,len(completed)-previous)
            if target!=c.limit:
                print(time.ctime(),c.limit,'->',target,c.metrics,flush=True)
                c.limit=target
        previous=len(completed)
        last=time.monotonic()
        c.active=len(pending)
        db.commit()
        projected=output_bytes*seconds/rendered_seconds if rendered_seconds>0 else 0
        free=shutil.disk_usage(OUT).free
        prep.progress(NAME,state=state,total=len(jobs),processed=len(completed),ordered=committed,
                      work_done=work_done,total_work=total_work,prior_work=prior_work,intermediate_preset='ultrafast',
                      resumed=started,worker_groups=GROUPS,output_gib=round(output_bytes/2**30,3),
                      projected_gib=round(projected/2**30,2),
                      free_after_gib=round((free-projected+output_bytes)/2**30,2),**counts,**decoders)
    def flush_ordered(f):
        nonlocal committed
        end=committed
        while end in completed:
            end+=1
        if end>committed:
            for row, in db.execute('SELECT data FROM result WHERE id>=? AND id<? ORDER BY id',(committed,end)):
                f.write(row+b'\n')
            committed=end
            f.flush()
    try:
        if (OUT/'openasl.jsonl').exists() and not completed and (OUT/'openasl.jsonl').stat().st_size:
            raise ValueError('Unrecognized prior OpenASL output')
        with (OUT/'openasl.jsonl').open('wb') as f:
            flush_ordered(f)
            report('running')
            index=0
            space_ok=True
            while len(completed)<len(jobs):
                if not space_ok and not pending:
                    raise RuntimeError('Paused for storage. Resume with openasl_batch.py after freeing space.')
                while space_ok and len(pending)<c.limit and index<len(jobs):
                    if index not in completed:
                        inbox.put(jobs[index])
                        pending.add(index)
                    index+=1
                try:
                    i,raw,error=answers.get(timeout=1)
                except Empty:
                    if any(p.exitcode is not None for p in procs):
                        raise RuntimeError('OpenASL worker exited')
                else:
                    pending.remove(i)
                    if error:
                        raise RuntimeError(error)
                    r=orjson.loads(raw)
                    db.execute('INSERT OR REPLACE INTO result VALUES(?,?)',(i,raw))
                    record(i,r)
                    if r['status']=='decode_error':
                        print('Review',r['id'],r.get('error'),flush=True)
                    if len(completed)%32==0:
                        db.commit()
                if time.monotonic()-last>=5:
                    c.metrics=c.sample()
                    space_ok=shutil.disk_usage(OUT).free>40*2**30
                    flush_ordered(f)
                    report('running')
            flush_ordered(f)
            assert committed==len(jobs)
            report('complete')
            print(time.ctime(),'OpenASL complete',counts,flush=True)
    except BaseException as e:
        db.commit()
        prep.progress(NAME,state='failed',error=str(e)[:300],processed=len(completed),total=len(jobs))
        raise
    finally:
        db.close()
        for _ in procs:
            inbox.put(None)
        for p in procs:
            p.join(timeout=30)
            if p.is_alive(): p.terminate()

if __name__=='__main__':
    run()
