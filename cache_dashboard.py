"""An in-place view of the cache supervisor. Attaching never restarts the worker."""
import argparse
from bisect import bisect_right
from collections import deque
import csv
import datetime as dt
import itertools
import os
import shutil
import subprocess
import sys
import time

import orjson
import psutil
import pynvml as nv
from filelock import FileLock, Timeout

from control import COMMANDS, Journal, ROOT, RUN
from cache_schedule import ORDER
from storage_paths import FEATURES, SELECTION

FOLDER = RUN / 'cache'
LABELS = {'how2sign':'How2Sign', 'openasl':'OpenASL', 'asl-citizen':'ASL Citizen',
          'wlasl':'WLASL', 'ms-asl':'MS-ASL', 'asl-alphabet':'ASL Alphabet'}
GIB = 2**30
ESC = '\033['


def selection():
    result = []
    for task in ('sentences', 'words', 'alphabet'):
        with (SELECTION / (task + '_train.jsonl')).open('rb') as f:
            names = (orjson.loads(line)['dataset'] for line in f)
            result.extend((name, sum(1 for _ in rows)) for name, rows in itertools.groupby(names))
    return sorted(result, key=lambda pair: ORDER.index(pair[0]))


def latest(filename='dashboard.csv'):
    # Follow the append-only file. Do not hold progress.json open when Windows
    # needs to atomically replace it.
    path = FOLDER / filename
    try:
        with path.open('rb') as f:
            header = f.readline().decode('utf8').strip().split(',')
            f.seek(max(f.tell(), f.seek(0, 2) - 2048))
            lines = f.read().split(b'\n')[:-1]
        for line in reversed(lines):
            fields = next(csv.reader([line.decode('utf8')]))
            if len(fields) == len(header) and (filename!='dashboard.csv' or fields[2].isdigit()):
                return dict(zip(header, fields))
    except (OSError, UnicodeError, csv.Error):
        pass
    return {}


def active():
    try:
        with FileLock(str(FOLDER) + '.lock', timeout=0):
            return False
    except Timeout:
        return True


def dispatch(journal, text):
    name = text.strip().lower().lstrip('/')
    if name == 'status':
        return 'Live status refreshed'
    if name not in COMMANDS | {'cache'}:
        return 'Unknown command. Use the controls below.'
    if active():
        if name == 'cache':
            return 'Attached to the running supervisor'
        journal.send(name)
        return 'Sent /' + name
    if name not in ('cache', 'resume', 'retry'):
        return 'No active supervisor. Use /resume to continue.'
    with (FOLDER/'console.log').open('ab') as log:
        subprocess.Popen([sys.executable, '-B', '-u', '-X', 'utf8', 'control.py', name],
                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return 'Starting cache supervisor'


def clock(seconds):
    m,s = divmod(max(0,round(seconds)),60)
    return f'{m//60:02}:{m%60:02}:{s:02}'


def dataset_seconds(records, starts):
    """Accumulate active seconds by scheduled dataset, excluding pauses."""
    durations = {}
    previous = 0
    session = None
    for r in records:
        if not r.get('elapsed') or not r.get('dataset') or not r.get('time'):
            continue
        if r.get('completed') == '0':
            durations.clear()
            previous = 0
            continue
        try:
            h, m, s = map(int, r['elapsed'].split(':'))
        except ValueError:
            continue
        seconds = h*3600 + m*60 + s
        current = bisect_right(starts, r['time'])
        if current != session or seconds < previous:
            previous = 0
        name = r['dataset']
        durations[name] = durations.get(name, 0) + seconds - previous
        session, previous = current, seconds
    return durations


def read_durations(journal):
    starts = [stamp[:19].replace('T',' ') for stamp, in journal.db.execute(
        "SELECT stamp FROM log WHERE event='running' ORDER BY stamp")]
    with (FOLDER/'dashboard.csv').open(newline='', encoding='utf8') as src:
        return dataset_seconds(csv.DictReader(src), starts)


def usage_text(used, total, width):
    if used is None:
        return '—'
    if total is None:
        return f'{used/2**20:.1f} MiB' if used<GIB else f'{used/GIB:.2f} GiB'
    text=f'{used/GIB:.1f}/{total/GIB:.1f} GiB'
    return text if len(text)<=width else f'{used/GIB:.1f} GiB'


def table(groups, state, row, telemetry, width, height, command='', note=''):
    w = min(width-1, 100)
    total = sum(n for _,n in groups)
    done = int(row.get('completed',0))
    elapsed = row.get('elapsed','--:--:--')
    rate = float(row.get('rows_s',0))
    eta = row.get('eta','--:--:--') if state == 'running' else '--:--:--'
    live = state == 'running' and rate > 0
    line = '─' * w
    color = '92' if state in ('running','complete') else '93'
    def paint(s, code=''):
        s = s[:w]
        return f'{ESC}{code}m{s}{ESC}0m' if code else s
    title = '  SIGN2SPEECH   /   V2   •   BF16 FEATURE CACHE'
    now = dt.datetime.now().strftime('%H:%M:%S')
    barlen = max(5, w-13)
    pos = int(barlen*min(1,done/max(total,1)))
    head = [paint(f'{title:<48}  {state.upper():<12}  {now}', '1;'+color),
            paint(f'  {"━"*pos}{"─"*(barlen-pos)}   {done/total:6.2%}', '96'),
            paint(f'  {done:7,} / {total:7,} | {rate:6.2f} clips/s | Overall ETA {eta} | {elapsed}', '1')]
    # Shared column stops for datasets, devices and disk. Reserve 14 cells
    # for the left margin and four dividers, even at 100% or six-digit counts.
    extra=max(0,w-68)
    mem_width=10+min(7,extra)
    last_width=8+min(13,max(0,extra-7))
    other=max(0,extra-20)
    name_width=12+other//3
    detail_width=17+other-other//3
    def cells(name,detail,percent,value,last):
        return (f'  {name:<{name_width}} | {detail:<{detail_width}} | {percent:>7} | '
                f'{value:>{mem_width}} | {last:>{last_width}}')
    eta_label='Dataset time' if last_width>=12 else 'ETA/time'
    rows = [paint(line,'90'),paint(cells('Dataset','Committed / total','Done','State',eta_label),'1;96'),
            paint(line,'90')]
    current=next((name for name,count in groups if int(row.get(name,0))<count),None)
    for name,count in groups:
        n = int(row.get(name,0))
        here = name==current
        phase = 'done' if n==count else state if here else 'queued'
        timing = '—'
        if n==count and name in row.get('durations',{}):
            timing=clock(row['durations'][name])
            if last_width>=21:
                timing='Completed in '+timing
            else:
                phase='Completed in' if mem_width>=12 else 'Done in'
        elif live and here:
            timing=('ETA ' if last_width>=12 else '')+clock((count-n)/rate)
        rows.append(paint(cells(LABELS.get(name,name),f'{n:7,} / {count:7,}',f'{n/count:.2%}',phase,timing),
                          '1;96' if here else '92' if n==count else '37'))
    rows.append(paint(line,'90'))
    cpu,nvd,amd = (int(row.get(k,0)) for k in ('cpu','nvdec','radeon'))
    def device(name,role,key,clips):
        load,used,total=telemetry[key]
        pct='—' if load is None else f'{load:.0f}%'
        return paint(cells(name,role,pct,usage_text(used,total,mem_width),clips))
    running=state in ('running','waiting')
    slots=f"{row.get('workers','–')}/{row.get('ceiling','–')}" if running else '—'
    writer=row.get('writer',{}) if running else {}
    queue=f"{writer['pending']}/{writer['depth']}" if writer else '—'
    memory=usage_text(float(writer['buffer_mib'])*2**20,None,mem_width) if writer else '—'
    threads=f"{writer['active']}/{writer['workers']}" if writer else '—'
    backlog=f"Queue {int(writer['queued']):2d} Ready {int(writer['ready']):2d}" if writer else 'Flush + verify'
    pools=[paint(cells('Worker pool','Assignment','Slots','Buffer RAM','Buffered'),'1;96'),
           paint(cells('CPU loaders','Clip decoding',slots,'—','—')),
           paint(cells(f'{FEATURES.drive} writers',backlog,threads,memory,queue)),
           paint(line,'90')]
    usage = [paint(cells('Device','Assignment','5s load','Used / total' if mem_width>=16 else 'Used','Decoded'),'1;96'),
             device('CPU','Software decode','cpu',f'{cpu:,}'),
             device('NVIDIA RTX','NVDEC + BF16 ×4','rtx',f'{nvd:,}'),
             device('Radeon','D3D11VA','amd',f'{amd:,}'),
             device(f'{FEATURES.drive} drive','Cache · 32/shard','disk','—'),
             paint(line,'90')]
    footer = [paint('  /pause   /release   /resume   /retry   /stop   /status   /detach','96'),
              paint('  '+note,'93'),paint('  > '+command+'▌','1')]
    result = head+rows+pools+usage+footer
    if height <= len(result):
        result = head+rows[1:2]+rows[3:-1]+pools[:-1]+usage[:-1]+footer
    if height <= len(result) or width < 70:
        result = [paint(f'{state.upper()} | {done:,}/{total:,} | ETA {eta}'),
                  paint(f"{row.get('dataset','')} | {rate:.2f}/s | {FEATURES.drive} {telemetry['disk'][1]/GIB:.1f} GiB used"),
                  paint(f"CPU loaders {slots} | Writers {threads} | Buffered {queue}"),
                  *[paint(f"{name}  {n:,}") for name,n in (('CPU',cpu),('NVDEC',nvd),('Radeon',amd))],
                  paint('Widen terminal for full table'),*footer]
    return result[:max(1,height-1)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--once', action='store_true')
    args=parser.parse_args()
    journal=Journal(FOLDER)
    groups=selection()
    note=dispatch(journal,'cache') if args.start else 'Attached   •   /detach closes this view only'
    cmd=''
    gpu=None
    try:
        nv.nvmlInit()
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
    except nv.NVMLError:
        pass
    amd=None
    if os.name=='nt':
        try:
            from dashboard_radeon import Radeon
            amd=Radeon()
        except (OSError,AttributeError):
            pass
    loads={key:deque() for key in ('cpu','rtx','amd')}
    def average(key,value):
        samples=loads[key]
        now=time.monotonic()
        if value is not None:
            samples.append((now,value))
        while samples and samples[0][0]<=now-5:
            samples.popleft()
        return sum(n for _,n in samples)/len(samples) if samples else None
    psutil.cpu_percent()
    once=args.once or not sys.stdout.isatty()
    if not once:
        import msvcrt
        import ctypes
        kernel=ctypes.windll.kernel32
        kernel.GetStdHandle.restype=ctypes.c_void_p
        out=ctypes.c_void_p(kernel.GetStdHandle(-11))
        mode=ctypes.c_uint()
        if kernel.GetConsoleMode(out,ctypes.byref(mode)):
            kernel.SetConsoleMode(out,mode.value|4)
        sys.stdout.write(ESC+'?1049h'+ESC+'?25l'+ESC+'2J')
    try:
        last_scan=last_load=0
        finished=()
        durations={}
        rtx_load=None
        if once:
            if amd: amd.sample()
            time.sleep(.2)
        changed=True
        while True:
            if not once:
                while msvcrt.kbhit():
                    key=msvcrt.getwch()
                    if key in ('\x00','\xe0'):
                        msvcrt.getwch()
                        continue
                    if key=='\r':
                        if cmd.strip().lower().lstrip('/')=='detach':
                            return
                        if cmd.strip() and cmd.strip().lower().lstrip('/')!='cache':
                            note=dispatch(journal,cmd)
                        cmd=''
                        last_scan=0
                    elif key=='\b':
                        cmd=cmd[:-1]
                    elif key=='\x1b':
                        cmd=''
                    elif key.isprintable() and len(cmd)<32:
                        cmd+=key
                    changed=True
            if time.monotonic()-last_load>=.2:
                last_load=time.monotonic()
                cpu_load=average('cpu',psutil.cpu_percent())
                if gpu is not None:
                    try:
                        rtx_load=average('rtx',nv.nvmlDeviceGetUtilizationRates(gpu).gpu)
                    except nv.NVMLError:
                        rtx_load=None
            if time.monotonic()-last_scan>=1:
                event=journal.db.execute("SELECT event,stamp FROM log WHERE event!='request' ORDER BY id DESC LIMIT 1").fetchone()
                state=event[0] if event else 'idle'
                if state in ('running','paused') and not active():
                    state='offline'
                row=latest()
                completed=tuple(k for k,n in groups if int(row.get(k,0))==n)
                if completed!=finished:
                    durations=read_durations(journal) if completed else {}
                    finished=completed
                row['durations']=durations
                writer=latest('writer_pool.csv')
                if writer and event and float(writer['time'])>=dt.datetime.fromisoformat(event[1]).timestamp():
                    row['writer']=writer
                if 'time' in row and state=='running':
                    age=(dt.datetime.now()-dt.datetime.fromisoformat(row['time'])).total_seconds()
                    if age>60:
                        state='waiting'
                if state=='running' and note in ('Starting cache supervisor','Attached   •   /detach closes this view only'):
                    note='Overall ETA uses the recent clip rate across all remaining datasets.'
                rtx_used=rtx_total=None
                if gpu is not None:
                    try:
                        memory=nv.nvmlDeviceGetMemoryInfo(gpu,version=nv.nvmlMemory_v2)
                        rtx_used,rtx_total=memory.used,memory.total
                    except nv.NVMLError:
                        pass
                amd_load,amd_used=amd.sample() if amd else (None,None)
                ram=psutil.virtual_memory()
                drive=shutil.disk_usage(FEATURES.anchor)
                info={'cpu':(cpu_load,ram.total-ram.available,ram.total),
                      'rtx':(rtx_load,rtx_used,rtx_total),
                      'amd':(average('amd',amd_load),amd_used,None),
                      'disk':(None,drive.used,drive.total)}
                last_scan=time.monotonic()
                changed=True
            if changed:
                w,h=shutil.get_terminal_size((100,28))
                lines=table(groups,state,row,info,w,h,cmd,note)
                if once:
                    print('\n'.join(lines))
                    return
                sys.stdout.write(ESC+'H'+(ESC+'K\r\n').join(lines)+ESC+'J')
                sys.stdout.flush()
                changed=False
            time.sleep(.05)
    except KeyboardInterrupt:
        pass
    finally:
        if not once:
            sys.stdout.write(ESC+'?25h'+ESC+'?1049l')
            sys.stdout.flush()
        journal.db.close()
        if amd: amd.close()
        if gpu is not None: nv.nvmlShutdown()


if __name__=='__main__':
    main()
