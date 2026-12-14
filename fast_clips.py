"""Source-shaped clips, retaining original source identifiers in the manifest."""
import io, subprocess, tempfile, shutil
from pathlib import Path
from fractions import Fraction
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter
import av
from av.codec.hwaccel import HWAccel

cv2.setNumThreads(1)

def square(box,w,h):
    x0,y0,x1,y1=[int(t*u) for t,u in zip(box,(w,h,w,h))]
    extra=((y1-y0)-(x1-x0))/2
    if extra>0:
        x0,x1=x0-extra,x1+extra
    else:
        y0,y1=y0+extra,y1-extra
    rect=tuple(map(int,(x0,y0,x1,y1)))
    if rect[0]>=rect[2] or rect[1]>=rect[3]:
        raise ValueError('invalid source box')
    return rect

def roi(img,rect):
    x,y,x1,y1=rect
    h,w=img.shape[:2]
    l,t=max(0,-x),max(0,-y)
    padded=cv2.copyMakeBorder(img,t,max(0,y1-h+1),l,max(0,x1-w+1),cv2.BORDER_CONSTANT,value=(0,0,0))
    return cv2.resize(padded[y+t:y1+t,x+l:x1+l],(224,224),interpolation=cv2.INTER_LINEAR)

def cropper(rect,w,h):
    """Allocate the black margins once. Only the live overlap changes per frame."""
    x,y,X,Y=rect
    l,t,r,b=max(0,x),max(0,y),min(w,X),min(h,Y)
    if l>=r or t>=b:
        raise ValueError('signer box outside video')
    padded=None
    if (l,t,r,b)!=rect:
        padded=np.zeros((Y-y,X-x,3),np.uint8)
    resized=np.empty((224,224,3),np.uint8)
    def render(image):
        pixels=image[t:b,l:r]
        if padded is not None:
            padded[t-y:b-y,l-x:r-x]=pixels
            pixels=padded
        return cv2.resize(pixels,(224,224),dst=resized,interpolation=cv2.INTER_LINEAR)
    return render

def video(src,gpu):
    if hasattr(src,'seek'):
        src.seek(0)
    options={'hwaccel':HWAccel('cuda',allow_software_fallback=False)} if gpu else {}
    return av.open(src,**options)

def encode_cut(cut,tmp,r,gpu):
    with video(cut,gpu) as inp, av.open(str(tmp),'w') as out:
        v=inp.streams.video[0]
        v.codec_context.thread_count=1
        rate=Fraction(25) if 'vid' in r else v.average_rate
        stream=out.add_stream('libx264',rate=rate)
        stream.width=stream.height=224
        stream.pix_fmt='yuv420p'
        stream.codec_context.thread_count=1
        stream.options={'crf':'20'}
        n=0
        converter=VideoReformatter()
        for f in inp.decode(v):
            if f.is_corrupt: raise ValueError('corrupt frame')
            if n==0:
                w,h=f.width,f.height
                rect=square(r['box_xyxy'],w,h)
                render=cropper(rect,w,h)
            elif (w,h)!=(f.width,f.height):
                raise ValueError('source resolution changed')
            im=render(converter.reformat(f,format='bgr24').to_ndarray())
            frame=av.VideoFrame.from_ndarray(im,format='bgr24')
            frame.pts=n
            frame.time_base=1/rate
            out.mux(stream.encode(frame))
            n+=1
        if not n: raise ValueError('no frames in annotated interval')
        out.mux(stream.encode())
        return dict(square_pixels=rect,decoder='nvdec' if v.codec_context.is_hwaccel else 'cpu',input_frames=n)

def make_clip(p,r,folder):
    if not p.is_file(): raise FileNotFoundError(p)
    if shutil.disk_usage(folder).free<36*2**30:
        raise RuntimeError('Low disk space')
    a,b=r['span']
    if b<=a: raise ValueError('empty source interval')
    target=folder/(r['id']+'.mp4')
    with tempfile.TemporaryDirectory(dir=folder) as td:
        # The source cut is encoded once and consumed in memory.
        tmp=Path(td)/'out.mp4'
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-ss',str(a),'-to',str(b),
             '-threads','1','-i',str(p),'-an','-c:v','libx264','-crf','20','-preset','ultrafast','-threads','1',
             '-movflags','+frag_keyframe+empty_moov','-f','mp4','pipe:1']
        result=subprocess.run(cmd,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors='replace')[-240:])
        cut=io.BytesIO(result.stdout)
        del result
        try:
            meta=encode_cut(cut,tmp,r,True)
        except (av.error.FFmpegError,RuntimeError,ValueError,IndexError):
            meta=encode_cut(cut,tmp,r,False)
        cut.close()
        with av.open(str(tmp)) as check:
            v=check.streams.video[0]
            v.codec_context.thread_count=1
            n=0
            for f in check.decode(v):
                if f.is_corrupt or (f.width,f.height)!=(224,224):
                    raise ValueError('invalid rendered frame')
                n+=1
            if n!=meta['input_frames'] or ('vid' in r and v.average_rate!=25):
                raise ValueError('output frame count/rate mismatch')
            meta.update(output_bytes=tmp.stat().st_size,frames=n,fps=float(v.average_rate),width=224,height=224)
        tmp.replace(target)
    return target,meta
