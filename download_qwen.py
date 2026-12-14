"""Download the pinned original Qwen checkpoint, verify content and resume partial transfers."""
import concurrent.futures as cf, hashlib, json, subprocess, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REV = '68c46c4b3498877f3ef123c856ecfde50c39f404'
REPO = 'Qwen/Qwen3.5-9B-Base'
DEST = ROOT/'models'/'original'/REPO.split('/')[1]

def download(item):
    name=item['rfilename']
    assert Path(name).name==name and name not in ('.','..')
    target=DEST/name
    tmp=target.with_suffix(target.suffix+'.part')
    def valid(path):
        if not path.exists() or path.stat().st_size!=item['size']: return False
        if 'lfs' in item:
            with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()==item['lfs']['sha256']
        return hashlib.sha1(b'blob '+str(item['size']).encode()+b'\0'+path.read_bytes()).hexdigest()==item['blobId']
    if valid(target): return
    for attempt in range(5):
        if tmp.exists() and tmp.stat().st_size>=item['size']:
            if valid(tmp): break
            tmp.unlink()
        subprocess.run(['curl.exe','-fsSL','--connect-timeout','25','--speed-time','90','--speed-limit','1024','-C','-','-o',str(tmp),f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'])
        if valid(tmp): break
        time.sleep(2**attempt)
    else: raise IOError(name)
    tmp.replace(target)
    print('verified',name,flush=True)

if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r: meta=json.load(r)
    assert meta['sha']==REV
    files=sorted(meta['siblings'],key=lambda x:-x['size'])
    with cf.ThreadPoolExecutor(6) as pool: list(pool.map(download,files))
    (DEST.parent/'verified.json').write_text(json.dumps(dict(revision=REV,files=files),indent=2))
    print('Complete',sum(x['size'] for x in files))
