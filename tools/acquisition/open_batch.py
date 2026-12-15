"""Download OpenASL from its manifest. Start from the dataset folder."""
import argparse
import collections
import concurrent.futures as cf
import csv
import itertools
import math
import msvcrt
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA

import yt_dlp

root = DATA
dataset = root / 'openasl'
videos = dataset / 'videos'
ledger = dataset / 'transfer.csv'
reserve = 34 * 2**30
mutex = threading.Lock()
probe_slots = threading.Semaphore(6)
stop = threading.Event()
fields = ['source','status','sentences','bytes','width','height','seconds','error']
with (dataset / 'openasl-v1.0.tsv').open(encoding='utf8') as f:
    ids = collections.Counter(r['yid'] for r in csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
if len(ids) != 2043 or not all(re.fullmatch(r'[A-Za-z0-9_-]{11}', k) for k in ids):
    raise ValueError('Unexpected OpenASL manifest')

def log(*args):
    with mutex:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), *args, flush=True)

def guard():
    if stop.is_set() or shutil.disk_usage(root).free < reserve:
        stop.set()
        raise RuntimeError('Low disk space. Stopped OpenASL.')

def verify(file):
    with probe_slots:
        raw = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,duration','-of','csv=p=0',str(file)],
            stderr=subprocess.PIPE, timeout=40, text=True)
    width,height,seconds = raw.strip().split(',')
    if min(int(width),int(height)) < 1 or not math.isfinite(float(seconds)) or float(seconds) <= 0:
        raise ValueError('Invalid video stream')
    return width,height,seconds

def prepare():
    if videos.resolve() != videos or not videos.is_dir():
        raise RuntimeError('Unexpected video folder')
    partials = []
    for p in videos.iterdir():
        match = re.fullmatch(r'([A-Za-z0-9_-]{11})\.mp4\.(?:part(?:-Frag\d+(?:\.part)?)?|ytdl)', p.name)
        if match and match[1] in ids and p.is_file() and not p.is_symlink() and p.resolve().parent == videos:
            partials.append(p)
    reclaimed = sum(p.stat().st_size for p in partials)
    for p in partials:
        p.unlink()
    log('Discarded',len(partials),'partial files and state files; bytes',reclaimed)
    old = {}
    if ledger.exists():
        with ledger.open(encoding='utf8',newline='') as f:
            old = {r['source']:r for r in csv.DictReader(f)}
    def inspect(k):
        dest = videos / (k+'.mp4')
        if not dest.is_file():
            return None
        prev = old.get(k,{})
        size = dest.stat().st_size
        try:
            if prev.get('status')=='ok' and int(prev['bytes'])!=size:
                raise ValueError('Size does not match successful transfer')
            meta = verify(dest)
            return [k,'ok',ids[k],size,*meta,'']
        except Exception as exc:
            # Preserve suspect completed files outside videos for later inspection.
            q = dataset / 'review'
            q.mkdir(exist_ok=True)
            dest.rename(q/(k+'-'+str(time.time_ns())+'.mp4'))
            log('Requeue', k, str(exc)[:120])
            return None
    with cf.ThreadPoolExecutor(6) as pool:
        valid = [r for r in pool.map(inspect,ids) if r]
    done = {r[0] for r in valid}
    temp = ledger.with_suffix('.csv.new')
    with temp.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(valid)
        w.writerows([k,'failed',ids[k],0,'','','','Missing or invalid. Retrying']
                    for k,r in old.items() if k in ids and k not in done and r.get('status')=='ok')
    temp.replace(ledger)
    log('Verified and skipped',len(done),'remaining',len(ids)-len(done))
    return done

def acquire(k):
    dest = videos / (k+'.mp4')
    def check(_):
        guard()
    options = dict(format='bv[ext=mp4][height<=720][vcodec^=avc1]/bv[ext=mp4][height<=720]/b[ext=mp4][height<=720]',
        outtmpl=str(dest),retries=2,extractor_retries=1,fragment_retries=2,
        quiet=True,no_warnings=True,noprogress=True,noplaylist=True,socket_timeout=30,
        js_runtimes={'node':{}},progress_hooks=[check],continuedl=True,overwrites=False)
    guard()
    try:
        if not dest.exists():
            with yt_dlp.YoutubeDL(options) as y:
                y.download(['https://www.youtube.com/watch?v='+k])
        return [k,'ok',ids[k],dest.stat().st_size,*verify(dest),'']
    except Exception as exc:
        return [k,'failed',ids[k],0,'','','',str(exc).replace('\n',' ')[:240]]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=80)
    parser.add_argument('--batch',type=int,default=240)
    args=parser.parse_args()
    if not 1<=args.workers<=args.batch:parser.error('Require 1 <= workers <= batch')
    guard()
    done=prepare()
    pending=iter(k for k in ids if k not in done)
    good=len(done)
    failed=0
    jobs={}
    with ledger.open('a',newline='',encoding='utf8') as f, cf.ThreadPoolExecutor(args.workers) as pool:
        writer=csv.writer(f)
        def enqueue():
            keys=list(itertools.islice(pending,args.batch))
            if keys:
                log('Queueing',len(keys),'sources with',args.workers,'parallel workers')
                for k in keys:jobs[pool.submit(acquire,k)]=k
        enqueue()
        tick=time.monotonic()
        try:
            while jobs:
                guard()
                finished,_=cf.wait(jobs,timeout=3,return_when=cf.FIRST_COMPLETED)
                for task in finished:
                    jobs.pop(task)
                    row=task.result()
                    writer.writerow(row)
                    f.flush()
                    if row[1]=='ok':good+=1
                    else:failed+=1
                    log(row[0],row[1],good,'verified',failed,'failed')
                if time.monotonic()-tick>=10:
                    log(sum(j.running() for j in jobs),'running',len(jobs),'outstanding',round(shutil.disk_usage(root).free/2**30,2),'GiB free')
                    tick=time.monotonic()
                if len(jobs)<args.workers:enqueue()
        finally:
            for task in jobs:task.cancel()
    log('Finished attempts',good,'verified',failed,'failed')

if __name__=='__main__':
    with (dataset/'download.lock').open('a+b') as lockfile:
        lockfile.seek(0)
        msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
        main()
