from pathlib import Path
import av,cv2,tempfile,subprocess,orjson,random,time,numpy as np
import clips,fast_clips
def test():
    from storage_paths import DATA as d
    boxes=list(orjson.loads((d/'openasl/bbox-v1.0.json').read_bytes()).values())
    img=np.random.default_rng(101).integers(0,256,(480,640,3),dtype='uint8')
    for box in random.Random(104).sample(boxes,500):
        r=clips.square(box,640,480)
        f=fast_clips.cropper(r,640,480)
        for a in [img,img[::-1]]:
            assert np.array_equal(f(a),clips.roi(a,r))
    print('500 crop pairs identical')
    with tempfile.TemporaryDirectory(dir=d/'V2.0') as work:
        folder=Path(work)
        p=folder/'fixture.mp4'
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-f','lavfi','-i','testsrc2=size=1280x720:rate=30000/1001','-t','4','-c:v','libx264','-threads','3',str(p)],check=True)
        for i,(a,b,box) in enumerate([(.14,2.932,[-.12,-.16,.72,1.09]),(0,.61,[.25,.21,.67,.70]),(2,3.98,[.3,.21,1.03,1.15])]):
            r=dict(id=str(i),vid='sample',span=[a,b],box_xyxy=box)
            previous=previous_box=None
            for module in [clips,fast_clips]:
                t=time.perf_counter()
                path,meta=module.make_clip(p,r,folder)
                elapsed=time.perf_counter()-t
                with av.open(str(path)) as output:
                    sequence=np.stack([frame.to_ndarray(format='gray') for frame in output.decode(video=0)])
                    assert output.streams.video[0].average_rate==25 and sequence.shape[1:]==(224,224)
                print(i,module.__name__,len(sequence),meta['decoder'],round(elapsed,3),flush=True)
                if previous is not None:
                    assert sequence.shape==previous.shape and previous_box==meta['square_pixels']
                    print('Mean absolute luma difference',round(float(np.abs(previous.astype('int16')-sequence).mean()),3))
                previous_box=meta['square_pixels']
                previous=sequence
    print('All crop coordinates, dimensions, frame rates and frame counts matched')
if __name__=='__main__':test()
