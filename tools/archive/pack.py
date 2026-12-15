"""Local single tar.zst, SHA-256 inventory and readback. Never remove source files here."""
import os, sys, hashlib, json, stat, time, tarfile, shutil, io, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import zstandard as zstd

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from storage_paths import DATA as ROOT
DIR=ROOT/'archives'
NAMES=['asl-lex','asl-citizen','how2sign','ms-asl','openasl','wlasl','asl-alphabet']
BASE='asl-originals-20261215'
BLOCK=4*1024**2

def check(ok,why):
    if not ok: raise RuntimeError(str(why))

def inventory():
    def walk(p):
        with os.scandir(p) as it:
            entries=sorted(it,key=lambda x:x.name)
        for e in entries:
            st=e.stat(follow_symlinks=False)
            check(not st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,e.path)
            name=Path(e.path).relative_to(ROOT).as_posix()
            if e.is_dir():
                yield [name,-1,st.st_mtime_ns]
                yield from walk(e.path)
            else:
                check(e.is_file(),e.path)
                yield [name,st.st_size,st.st_mtime_ns]
    rows=[]
    for name in NAMES:
        p=ROOT/name
        check(p.resolve(strict=True)==p and not p.is_junction(),p)
        rows.append([name,-1,p.stat().st_mtime_ns])
        rows.extend(walk(p))
    return rows

def write_json(p,data):
    temp=p.with_suffix(p.suffix+'.tmp')
    with temp.open('w',encoding='utf8') as out:
        json.dump(data,out,ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(p)

class Progress:
    def __init__(self,phase,amount):
        self.phase=phase; self.amount=amount; self.done=0; self.files=0
        self.begin=time.monotonic();self.last=0
    def tick(self,name,n=0,force=False):
        self.done+=n
        t=time.monotonic()
        if not force and t-self.last<10:return
        self.last=t
        rate=self.done/max(.01,t-self.begin)
        info=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),phase=self.phase,current=name,
            files=self.files,bytes=self.done,total=self.amount,percent=round(self.done/self.amount*100,3),
            MB_s=round(rate/1e6,2),phase_hours_left=round((self.amount-self.done)/rate/3600,3) if rate else None)
        print(json.dumps(info),flush=True)
        write_json(DIR/(BASE+'.progress.json'),info)
        check(shutil.disk_usage(DIR).free>30*1024**3,'Low space')

class HashSink:
    def __init__(self,stream):
        self.stream=stream;self.digest=hashlib.sha256()
    def write(self,b):
        self.digest.update(b)
        return self.stream.write(b)
    def flush(self):self.stream.flush()
    def read(self,n=-1):
        b=self.stream.read(n);self.digest.update(b);return b

def prefetch(row):
    name,size,_=row
    if 0<=size<=1024**2:return (ROOT/name).read_bytes()
    return None

def build(rows,total):
    p=DIR/(BASE+'.tar.zst.part')
    check(not p.exists(),p)
    check(shutil.disk_usage(DIR).free>total*1.03+30*1024**3,'Not enough free space')
    write_json(DIR/(BASE+'.source.json'),rows)
    progress=Progress('archive',total)
    with p.open('xb',buffering=8*1024**2) as raw:
        sink=HashSink(raw)
        compressor=zstd.ZstdCompressor(level=3,threads=4,write_checksum=True)
        with compressor.stream_writer(sink,closefd=False,write_size=1024**2) as z, ThreadPoolExecutor(8) as pool:
            for start in range(0,len(rows),128):
                group=rows[start:start+128]
                for row,small in zip(group,pool.map(prefetch,group)):
                    name,size,mtime=row
                    info=tarfile.TarInfo(name)
                    info.mtime=mtime//10**9
                    info.size=max(size,0)
                    if size<0:info.type=tarfile.DIRTYPE;info.mode=0o755
                    z.write(info.tobuf(format=tarfile.USTAR_FORMAT))
                    if size<0:continue
                    digest=hashlib.sha256()
                    with io.BytesIO(small) if small is not None else (ROOT/name).open('rb',buffering=0) as src:
                        remain=size
                        while remain:
                            buf=src.read(min(remain,BLOCK))
                            check(buf,name)
                            digest.update(buf);z.write(buf)
                            remain-=len(buf);progress.tick(name,len(buf))
                        check(not src.read(1),name)
                    z.write(bytes(-size%512))
                    row.append(digest.hexdigest());progress.files+=1
            z.write(bytes(10240))
        raw.flush();os.fsync(raw.fileno())
    progress.tick('done',force=True)
    meta=dict(rows=rows,sha256=sink.digest.hexdigest(),size=p.stat().st_size)
    write_json(DIR/(BASE+'.inventory.json'),meta)
    return meta

def verify(meta,total):
    rows=meta['rows']
    p=DIR/(BASE+'.tar.zst.part')
    check(p.stat().st_size==meta['size'],'Unexpected compressed length')
    progress=Progress('verify',total)
    with p.open('rb',buffering=8*1024**2) as src:
        stream=HashSink(src)
        with zstd.ZstdDecompressor().stream_reader(stream,read_across_frames=True,closefd=False,read_size=1024**2) as z:
            with io.BufferedReader(z,buffer_size=1024**2) as buf:
                for row in rows:
                    header=buf.read(512)
                    ent=tarfile.TarInfo.frombuf(header,'utf-8','strict')
                    name,size=row[:2]
                    check(ent.name.rstrip('/')==name and ent.size==max(size,0),name)
                    if size<0:
                        check(ent.isdir(),name)
                        continue
                    check(ent.isreg(),name)
                    digest=hashlib.sha256()
                    remain=size
                    while remain:
                        b=buf.read(min(BLOCK,remain))
                        check(b,name);digest.update(b);remain-=len(b);progress.tick(name,len(b))
                    check(buf.read(-size%512)==bytes(-size%512),name)
                    check(digest.hexdigest()==row[3],name)
                    progress.files+=1
                check(buf.read(10241)==bytes(10240),'Invalid end of tar')
        check(stream.digest.hexdigest()==meta['sha256'],'Compressed archive checksum mismatch')
    check(inventory()==[row[:3] for row in rows],'Source changed during job')
    final=DIR/(BASE+'.tar.zst')
    p.rename(final)
    result=dict(archive=str(final),sha256=meta['sha256'],archive_bytes=meta['size'],source_bytes=total,
        verified_files=progress.files,roots=NAMES,method='all source SHA256 vs decompressed entries and full archive SHA256')
    write_json(DIR/(BASE+'.verified.json'),result)
    progress.tick('verified',force=True)
    print(result,flush=True)

if __name__=='__main__':
    check(DIR.resolve(strict=True)==DIR and not DIR.is_junction(),DIR)
    check(not (DIR/(BASE+'.tar.zst')).exists(),'Archive already exists')
    rows=inventory()
    total=sum(max(0,r[1]) for r in rows)
    print('Input files',sum(r[1]>=0 for r in rows),'bytes',total,flush=True)
    if '--verify' in sys.argv:
        meta=json.loads((DIR/(BASE+'.inventory.json')).read_text(encoding='utf8'))
    else:meta=build(rows,total)
    verify(meta,total)
