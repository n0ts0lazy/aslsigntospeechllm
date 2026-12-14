"""Synthetic integration check with isolated inputs, including resume and missing media."""
import os, tempfile, subprocess, hashlib, json
from pathlib import Path
import openasl_batch as batch
import prepare
# Spawned workers inherit the temporary project root through this test entry point.
def configure(path):
    prepare.ROOT=Path(path)
    prepare.OUT=batch.OUT=prepare.ROOT/'V2.0'

if __name__=='__mp_main__':
    configure(os.environ['S2S_TEST_FIXTURE'])

def check():
    with tempfile.TemporaryDirectory() as folder:
        os.environ['S2S_TEST_FIXTURE']=folder
        configure(folder)
        source=prepare.ROOT/'openasl'
        videos=source/'videos'
        videos.mkdir(parents=True)
        (source/'transfer.csv').write_text('source,width,height,status\nexample,480,270,ok\n')
        dest=batch.OUT
        dest.mkdir()
        names=['asl-lex','wlasl','asl-alphabet','ms-asl','asl-citizen','how2sign','pose-test','pose-val','pose-train']
        (dest/'status.json').write_text(json.dumps({'jobs':{k:{'state':'complete'} for k in names}}))
        for name in names[-3:]:
            (dest/(name+'.json')).write_text('{"one":{"preview":1,"with_pose":10}}')
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-f','lavfi','-i','testsrc2=size=480x270:rate=30','-t','2','-c:v','libx264','-threads','2',str(videos/'example.mp4')],check=True)
        boxes={}
        with (source/'openasl-v1.0.tsv').open('w') as f:
            print('vid','yid','start','end','raw-text','tokenized-text','gloss','split',sep='\t',file=f)
            for i in range(16):
                name='sample'+str(i)
                boxes[name]=[-.1,0,.9,1.1]
                print(name,'example' if i!=8 else 'missing','00:00:00.000','00:00:01.000','Hello','hello','','test',sep='\t',file=f)
        (source/'bbox-v1.0.json').write_text(json.dumps(boxes))
        batch.run()
        index=dest/'openasl.jsonl'
        rows=[json.loads(line) for line in index.read_bytes().splitlines()]
        assert [r['row'] for r in rows]==list(range(16))
        assert rows[8]['status']=='missing'
        clips=list((dest/'openasl').glob('*.mp4'))
        assert len(clips)==15
        for row in rows:
            if row['row']==8: continue
            assert row['status']=='ok' and row['frames']==30 and row['fps']==25
            assert row['sha256']==hashlib.sha256((prepare.ROOT/row['clip']).read_bytes()).hexdigest()
        unchanged={p:p.stat().st_mtime_ns for p in clips}
        data=index.read_bytes()
        batch.run()
        assert index.read_bytes()==data and all(p.stat().st_mtime_ns==t for p,t in unchanged.items())
        print('Ordered manifest, checksums, missing entry and restart passed.')

if __name__=='__main__':
    check()
