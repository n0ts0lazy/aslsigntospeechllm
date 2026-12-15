"""Live progress for V2 source preprocessing. Read-only."""
import time, sys, os, json
from pathlib import Path
from storage_paths import PREPARED as out
names={'asl-lex':'ASL-LEX','wlasl':'WLASL','asl-alphabet':'Alphabet','ms-asl':'MS-ASL','asl-citizen':'ASL Citizen','how2sign':'How2Sign RGB','openasl':'OpenASL'}
start=float((out/'started.txt').read_text())
def eta(seconds):
    if seconds<60: return '<1m'
    return f'{int(seconds//3600)}h{int(seconds%3600//60):02}m' if seconds>=3600 else f'{int(seconds//60)}m'

# Estimates for this snapshot. Preview counts and JSON frame totals come from
# the validated RGB index. Archive ordering differs across the three splits.
pose_sizes={'test':(2343,381412),'val':(1739,275233),'train':(31047,5053093)}
def clock(seconds):
    s=max(0,int(seconds))
    return f'{s//3600:02}:{s//60%60:02}:{s%60:02}'

def work_index():
    import csv
    def seconds(ts):
        h,m,s=ts.split(':')
        return int(h)*3600+int(m)*60+float(s)
    base=out.parent/'openasl'
    with (base/'transfer.csv').open(encoding='utf-8-sig') as f:
        area={r['source']:int(r['width'])*int(r['height']) for r in csv.DictReader(f) if r['status']=='ok'}
    # MS-ASL averaged 2.19 million pixel-seconds per successful clip.
    # Allow a fixed cost per clip plus duration/resolution-dependent work.
    weights=[0.]
    with (base/'openasl-v1.0.tsv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
            pixels=area.get(r['yid'],0)
            span=max(0,seconds(r['end'])-seconds(r['start']))
            weights.append(weights[-1]+(.3+.7*pixels*span/2192279 if pixels else 0))
    return weights
weights=work_index()

def forecast(jobs,now,updated):
    estimates={}
    val=jobs.get('pose-val',{})
    train=jobs.get('pose-train',{})
    # Calibrate the two archive components separately since train starts with JSON.
    seconds_per_frame=1/30000
    seconds_per_preview=1/42
    if val.get('started') and train.get('started'):
        seconds_per_preview=max(.005,(train['started']-val['started']-275233*seconds_per_frame)/1739)
    for k,(clips,frames) in pose_sizes.items():
        j=jobs.get('pose-'+k,{})
        if j.get('state')=='complete':
            estimates[k]=0
            continue
        count=sum(j.get(field,0) for field in ('with_pose','no_people','invalid_json_or_pose'))
        previews=j.get('preview',0)+j.get('preview_error',0)
        elapsed=max(0,updated-j.get('started',updated))
        cost=previews*seconds_per_preview+count*seconds_per_frame
        correction=(elapsed+60)/(cost+60) if cost else 1.
        todo=max(0,clips-previews)*seconds_per_preview+max(0,frames-count)*seconds_per_frame
        estimates[k]=max(1,todo*correction-max(0,now-updated))
    j=jobs.get('openasl',{})
    n=min(j.get('processed',0),len(weights)-1)
    rate=(jobs['asl-citizen']['started']-jobs['ms-asl']['started'])/1400
    elapsed=max(0,updated-j.get('started',updated))
    resume=j.get('resumed',0)
    measured=weights[n]-weights[resume]
    blend=min(1,(n-resume)/450,elapsed/180)
    if measured>0:
        rate=rate*(1-blend)+blend*elapsed/measured
    remaining=max(0,(weights[-1]-weights[n])*rate-max(0,now-updated))
    if 'work_done' in j:
        actual=j['work_done']-j['prior_work']
        if actual>0:
            remaining=max(0,(j['total_work']-j['work_done'])*elapsed/actual-max(0,now-updated))
            blend=min(1,elapsed/240,actual/1200)
    estimates['openasl']=0 if j.get('state')=='complete' else remaining
    return estimates, .4-.2*blend

def display():
    s=json.loads((out/'status.json').read_bytes())
    jobs=s['jobs']
    active=next(((k,v) for k,v in jobs.items() if v.get('state') in ('running','starting')),None)
    lines=['SIGN2SPEECH V2  |  SOURCE PREPARATION  |  '+time.strftime('%H:%M:%S')+f"  |  {out.drive} {s['free_GiB']:.1f} GiB free",
           'Updated '+s['updated']+'  |  Live timer  |  NVIDIA NVDEC + CPU','']
    now=time.time()
    updated=(out/'status.json').stat().st_mtime
    current=jobs.get('openasl',{})
    calibrating=(current.get('state')=='running' and 'work_done' in current and (now-current['started']<60 or current['processed']-current['resumed']<100))
    if 'pose-test' in jobs and 'asl-citizen' in jobs:
        estimates,margin=forecast(jobs,now,updated)
        pose=sum(estimates[k] for k in pose_sizes)
        left=pose+estimates['openasl']
        if any(j.get('state')=='failed' for j in jobs.values()) or (now-updated>150 and active):
            lines.append('ETA paused | check stage logs')
        elif calibrating:
            lines.append(f'Run {clock(now-start)} | Measuring new OpenASL throughput...')
        elif left>0:
            lo,hi=[time.strftime('%d %b %H:%M',time.localtime(now+left*f)) for f in (1-margin,1+margin)]
            lines.extend([f"Run {clock(now-start)} | How2Sign {eta(pose) if pose else 'done'} | OpenASL ~{eta(estimates['openasl'])}",
                          f"Queue left ~{eta(left)} | Rough finish {lo} to {hi} IST"])
        else:
            lines.append('Queue complete | Runtime '+clock(updated-start))
    if active:
        key,a=active
        if 'pose-test' in jobs and 'asl-citizen' in jobs:
            stage=estimates.get(key.removeprefix('pose-'))
            if stage is not None and not calibrating:
                lines.append(f"Stage {key} | elapsed {clock(now-a['started'])} | left ~{clock(stage)}")
        width=a['workers']
        busy=a['busy']
        text=f"{key} | workers {busy}/{width} busy | CPU {a['cpu_pct']:.0f}% | free RAM {a['ram_free']} GiB"
        if key.startswith('pose-') and a.get('parser_batches'):
            text=f"{key} | JSON batches {a['parser_batches']} | CPU {a['cpu_pct']:.0f}% | free RAM {a['ram_free']} GiB"
        elif key.startswith('pose-') and not busy:
            text=f"{key} | streaming archive | CPU {a['cpu_pct']:.0f}% | free RAM {a['ram_free']} GiB"
        lines.extend([text,f"NVDEC {a['nvdec_pct']}% | free VRAM {a['vram_free']} GiB | {out.drive} {a['disk_ms']} ms / IO",''])
    j=jobs.get('openasl',{})
    if 'output_gib' in j:
        observed=j['processed']-j.get('resumed',0)
        speed=observed/max(1,updated-j['started'])
        if j.get('ok',0)>=100:
            lines.append(f"OpenASL {speed:.2f} rows/s | written {j['output_gib']:.2f} GiB | projected {j['projected_gib']:.1f} GiB")
            lines.append(f"{out.drive} projected free {j['free_after_gib']:.1f} GiB | {j['worker_groups']} processes | {j['ordered']:,} in order")
            if j['free_after_gib']<40:
                lines.append('STORAGE ALERT | projected free space below 40 GiB')
        else:
            lines.append(f"OpenASL {speed:.2f} rows/s | written {j['output_gib']:.3f} GiB | estimating storage")
    def row(*values):
        return '|'.join(str(v).ljust(w) if i==0 else str(v).rjust(w) for i,(v,w) in enumerate(zip(values,[12,11,6,5,5,4,5,5,6])))
    header=row('Dataset','Rows','Done','OK','Check','Miss','Err','GPU','Left')
    lines+=[header,'-'*len(header)]
    for key,name in names.items():
        j=jobs.get(key,{})
        state=j.get('state','queued')
        if state in ('failed','starting') or not j:
            lines.append(f"{name:12} | {state} | {j.get('error','')[:44]}")
            continue
        n=j.get('processed',j.get('codes',0))
        total=j.get('total',n)
        elapsed=time.time()-j.get('started',start)
        left='done' if state=='complete' else eta(elapsed*(total-n)/n) if n and elapsed>=20 else '...'
        if key=='openasl' and state=='running' and 'pose-test' in jobs:
            left='...' if calibrating else eta(estimates['openasl'])
        lines.append(row(name,f'{n}/{total}',f'{n/total:.1%}',j.get('ok',j.get('codes',0)),j.get('review',0),j.get('missing',0),j.get('decode_error',0),j.get('nvdec',0),left))
    lines+=['','How2Sign 2D  | State      | Previews | Pose frames | No people | Errors']
    for k in ['test','val','train']:
        j=jobs.get('pose-'+k,{})
        lines.append(f"{k:12} | {j.get('state','queued'):10} | {j.get('preview',0):8,} | {j.get('with_pose',0):11,} | {j.get('no_people',0):9,} | {j.get('invalid_json_or_pose',0)+j.get('preview_error',0):6,}")
    lines+=['GPU = hardware decodes | Left = estimate | Closing leaves jobs running']
    if time.time()-(out/'status.json').stat().st_mtime>150:
        lines.append('No recent updates. Check run.err and workers if incomplete.')
    return '\n'.join(lines)
if __name__=='__main__':
    if '--once' in sys.argv:
        print(display())
    else:
        os.system('')
        while True:
            try:
                lines=display().splitlines()
                print('\033[H'+'\033[K\n'.join(lines)+'\033[J',end='',flush=True)
            except (OSError,ValueError):
                pass
            time.sleep(1)
