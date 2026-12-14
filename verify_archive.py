"""Read the full zstd tar, verify safe entries and compare the seven source inventories."""
import hashlib, json, os, sys, tarfile, time
from pathlib import Path
import psutil, zstandard

SOURCES=('asl-alphabet','asl-citizen','asl-lex','how2sign','ms-asl','openasl','wlasl')

def main(archive):
    root=archive.parent.parent.resolve()
    files=0
    size=0
    names=set()
    with archive.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z:
        with tarfile.open(fileobj=z,mode='r|',bufsize=2**20) as t:
            for entry in t:
                p=Path(entry.name)
                if p.is_absolute() or p.parts[0] not in SOURCES or '..' in p.parts:
                    raise ValueError(entry.name)
                if entry.isdir(): continue
                if not entry.isfile(): raise ValueError(entry.name)
                if (root/p).stat().st_size!=entry.size: raise ValueError(entry.name)
                names.add(p)
                files+=1
                size+=entry.size
        while z.read(2**20): pass
    expected={p.relative_to(root) for folder in SOURCES for p in (root/folder).rglob('*') if p.is_file()}
    if expected!=names or len(names)!=files: raise RuntimeError('Inventory mismatch')
    with archive.open('rb') as stream: sha=hashlib.file_digest(stream,'sha256').hexdigest()
    result=dict(files=files,source_bytes=size,archive_bytes=archive.stat().st_size,sha256=sha)
    archive.with_suffix('.verified.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        pid=int(sys.argv[2])
        while psutil.pid_exists(pid) and not path.exists(): time.sleep(15)
        for _ in range(30):
            if path.exists(): break
            time.sleep(1)
    main(path)
