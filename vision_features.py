"""Build frozen Qwen vision features only. No language weights, optimizer or training."""
from pathlib import Path
import os, sys, io, hashlib, json, shutil, time, threading, zipfile, itertools
from concurrent.futures import ThreadPoolExecutor
from control import ROOT, RUN, parent_guard
from download_qwen import DEST, REV
parent_guard()
os.environ.setdefault('HF_HOME',str(ROOT/'.cache'/'huggingface'))
os.environ.setdefault('TORCH_HOME',str(ROOT/'.cache'/'torch'))
import av, cv2, numpy as np, psutil, torch
from av.codec.hwaccel import HWAccel
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from PIL import Image

from storage_paths import DATA, SELECTION, FEATURES as OUT, cache_free
ARCHIVES={}
ARCHIVE_LOCK=threading.Lock()
cv2.setNumThreads(1)
torch.set_num_threads(3)
SIZE=224
BLOCK=32

def guard():
    free,total=torch.cuda.mem_get_info()
    if free<2.2*2**30 or psutil.virtual_memory().available<20*2**30:
        raise RuntimeError('Insufficient free memory for user reserve. Resume when idle.')
    if cache_free() < 60*2**30: raise RuntimeError(f'Disk reserve reached on {OUT.drive}')

def load_vision():
    assert json.loads((DEST.parent/'verified.json').read_text())['revision']==REV
    cfg=Qwen3_5VisionConfig(**json.loads((DEST/'config.json').read_text())['vision_config'])
    cfg._attn_implementation='sdpa'
    # Rotary buffers are non-persistent and need real initial values.
    model=Qwen3_5VisionModel(cfg)
    mapping=json.loads((DEST/'model.safetensors.index.json').read_text())['weight_map']
    state={}
    for file in set(v for k,v in mapping.items() if k.startswith('model.visual.')):
        with safe_open(DEST/file,framework='pt') as f:
            for key in f.keys():
                if key.startswith('model.visual.'): state[key[13:]]=f.get_tensor(key)
    model.load_state_dict(state,strict=True,assign=True)
    return model.eval().requires_grad_(False).to('cuda',dtype=torch.bfloat16)

def fit(rgb):
    h,w=rgb.shape[:2]; scale=SIZE/max(h,w)
    h,w=max(1,round(h*scale)),max(1,round(w*scale))
    y,x=(SIZE-h)//2,(SIZE-w)//2
    result=np.full((SIZE,SIZE,3),127,np.uint8)
    result[y:y+h,x:x+w]=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    return result

def decode(item,device='cpu'):
    task,row=item
    p=DATA/row['path']
    if row.get('member'):
        # Share the read-only central directory. ZipFile opens a separate
        # ZipExtFile and decompressor for each member read.
        with ARCHIVE_LOCK:
            if p not in ARCHIVES: ARCHIVES[p]=zipfile.ZipFile(p)
            archive=ARCHIVES[p]
        raw=archive.read(row['member'])
    else: raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['sha256']: raise ValueError('Changed source '+str(row['id']))
    if task=='alphabet':
        with Image.open(io.BytesIO(raw)) as im:
            rgb=fit(np.asarray(im.convert('RGB')))
        return np.stack([rgb,rgb]),[0],[0.0]
    hw=None
    if device in ('radeon','nvdec'):
        # Only use the verified 8-bit planar H.264 source profile. Other codecs
        # and ambiguous frame counts go straight back to software decoding.
        with av.open(io.BytesIO(raw)) as src:
            vs=src.streams.video[0]
            expected=row.get('frames') or vs.frames
            if not expected or vs.codec_context.name!='h264' or vs.codec_context.pix_fmt!='yuv420p':
                raise ValueError('Software-only source profile')
        hw=(HWAccel('d3d11va',options={'vendor_id':'0x1002'},allow_software_fallback=False)
            if device=='radeon' else HWAccel('cuda',device='0',allow_software_fallback=False))
    elif device!='cpu':
        raise ValueError(device)
    with av.open(io.BytesIO(raw),hwaccel=hw) as stream:
        video=stream.streams.video[0]
        video.codec_context.thread_count=1
        if hw and (not video.codec_context.is_hwaccel or video.codec_context.name!='h264'):
            raise RuntimeError('Ineligible hardware codec')
        # Keep the whole timeline. Select nearest decoded timestamps including endpoints.
        frames=list(stream.decode(video))
        if not frames: raise ValueError(row['id'])
        if hw and (len(frames)!=expected or any(f.format.name!='nv12' or f.is_corrupt for f in frames)):
            raise RuntimeError('Unexpected hardware frames')
        times=np.array([f.time if f.time is not None else i/float(video.average_rate or 25)
                        for i,f in enumerate(frames)])
        times-=times[0]
        if not np.isfinite(times).all() or np.any(np.diff(times)<0): raise ValueError(row['id'])
        count=min(32 if task=='sentences' else 16,max(2,len(frames)//2*2))
        positions=np.linspace(0,times[-1],count)
        ids=[int(abs(times-p).argmin()) for p in positions]
        # Preserve the software path's planar YUV to RGB conversion and rounding.
        selected=[frames[i].reformat(format='yuv420p') if hw else frames[i] for i in ids]
        images=[fit(f.to_ndarray(format='rgb24')) for f in selected]
        return np.stack(images),ids,times[ids].tolist()

def rows(task):
    with (SELECTION/(task+'_train.jsonl')).open(encoding='utf8') as f:
        for line in f: yield task,json.loads(line)

def signature():
    h=hashlib.sha256(REV.encode())
    h.update(Path(__file__).read_bytes())
    h.update(Path(__file__).with_name('cache_attention.py').read_bytes())
    for path in sorted(SELECTION.glob('*_train.jsonl')): h.update(path.read_bytes())
    return h.hexdigest()

def encode(model,processor,decoded,*,gpu_processor=False):
    videos=[torch.from_numpy(d[0]).permute(0,3,1,2) for d in decoded]
    inputs=processor(videos=videos,do_sample_frames=False,do_resize=False,
                     cap_pixels_per_frame=False,return_tensors='pt',device='cuda' if gpu_processor else None)
    grid=inputs.video_grid_thw
    if not (grid[:,1:]==14).all(): raise ValueError('Unexpected patch grid')
    values=inputs.pixel_values_videos.to('cuda',dtype=torch.bfloat16)
    output=model(values,grid_thw=grid.cuda()).pooler_output
    assert output.shape==(sum(len(v)//2*49 for v in videos),4096)
    if output.dtype!=torch.bfloat16: raise TypeError('Expected BF16 features')
    if not torch.isfinite(output).all(): raise ValueError('Nonfinite features')
    return output.cpu(),grid.tolist()

def publish(folder,items,results,model,processor,probe=False,*,batch_size=4,
            gpu_processor=False,writer=None):
    tensors={};metadata=[]
    for start in range(0,len(items),batch_size):
        group=results[start:start+batch_size]
        features,grids=encode(model,processor,group,gpu_processor=gpu_processor)
        if probe:
            ref,_=encode(model,processor,group[:1])
            score=torch.nn.functional.cosine_similarity(features[:len(ref)].float(),ref.float()).mean().item()
            print('Batch vs single cosine',score)
            assert score>.995
        off=0
        for offset,(_,ids,ts) in enumerate(group):
            task,r=items[start+offset]; grid=grids[offset]
            n=int(np.prod(grid))//4
            tensors[str(start+offset)]=features[off:off+n].clone()
            metadata.append([task,r['dataset'],r['id'],r['sha256'],grid,ids,ts])
            off+=n
        guard()
    if writer:
        return writer.submit(commit,folder,tensors,metadata)
    commit(folder,tensors,metadata)

def commit(folder,tensors,metadata):
    if cache_free()<60*2**30+sum(t.nbytes for t in tensors.values())+2**20:
        raise OSError('Disk reserve reached')
    tmp=folder.with_suffix('.partial')
    save_file(tensors,str(tmp),metadata={'rows':json.dumps(metadata),'revision':REV})
    with tmp.open('r+b') as stream: os.fsync(stream.fileno())
    with safe_open(tmp,framework='pt') as f:
        if len(f.keys())!=len(metadata) or not torch.equal(f.get_tensor('0'),tensors['0']):
            raise IOError('Incomplete cache write')
    os.replace(tmp,folder)

@torch.inference_mode()
def main(probe):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    guard()
    torch.cuda.set_per_process_memory_fraction(min(.35,(torch.cuda.mem_get_info()[0]-2.3*2**30)/torch.cuda.mem_get_info()[1]))
    model=load_vision()
    processor=Qwen3VLVideoProcessor.from_pretrained(DEST,local_files_only=True)
    directory=OUT/signature()
    directory.mkdir(exist_ok=True,parents=True)
    status=RUN/'cache'/'progress.json'
    status.parent.mkdir(parents=True,exist_ok=True)
    tasks=['sentences','words','alphabet']
    if probe:
        items=[]
        for task in tasks:
            seen=set()
            for pair in rows(task):
                name=pair[1]['dataset']
                if name not in seen: items.append(pair);seen.add(name)
        publish(directory/'probe.safetensors',items,list(map(decode,items)),model,processor,True)
        print('Verified',len(items),'datasets | GPU max allocated MiB',torch.cuda.max_memory_allocated()/2**20)
        return
    done=fresh=0; begin=time.monotonic()
    total=sum(sum(1 for _ in rows(t)) for t in tasks)
    with ThreadPoolExecutor(3) as pool:
        for task in tasks:
            for index,items in enumerate(itertools.batched(rows(task),BLOCK)):
                target=directory/f'{task}-{index:06}.safetensors'
                if target.exists():
                    with safe_open(target,framework='pt') as f:
                        assert [x[3] for x in json.loads(f.metadata()['rows'])]==[i[1]['sha256'] for i in items]
                else:
                    guard()
                    publish(target,items,list(pool.map(decode,items)),model,processor)
                    fresh+=len(items)
                done+=len(items)
                rate=fresh/max(time.monotonic()-begin,.01)
                if fresh:
                    data=dict(task=task,completed=done,total=total,rows_s=round(rate,2),
                        eta_hours=round((total-done)/rate/3600,2),free_GiB=round(cache_free()/2**30,1))
                    tmp=status.with_suffix('.tmp')
                    tmp.write_text(json.dumps(data))
                    os.replace(tmp,status)
                    if index%5==0 or done==total: print(' | '.join(f'{k} {v}' for k,v in data.items()),flush=True)

if __name__=='__main__': main('--probe' in sys.argv)
