"""Overlap transfers and compute for frozen four-clip batches without regrouping."""
from collections import deque

import torch
import vision_features as vf


class Capture:
    """Return the unmodified publisher's payload without touching the cache."""
    def submit(self, _, __, tensors, metadata):
        return tensors, metadata


def identical(left, right):
    a, m = left
    b, n = right
    return (m == n and a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype == torch.bfloat16 and
        torch.equal(a[k].view(torch.int16), b[k].view(torch.int16)) for k in a))


class StreamEncoder:
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.upload = torch.cuda.Stream()
        self.download = torch.cuda.Stream()
        self.verified = {}

    def enqueue(self, group):
        # Pack uint8 host data in the original memory layout before H2D.
        lengths = [len(d[0]) for d in group]
        host = torch.empty((sum(lengths), vf.SIZE, vf.SIZE, 3), dtype=torch.uint8,
                           pin_memory=True)
        for dest, (pixels, _, _) in zip(host.split(lengths), group):
            dest.copy_(torch.from_numpy(pixels))
        with torch.cuda.stream(self.upload):
            device = host.to('cuda', non_blocking=True)
            videos = [x.permute(0, 3, 1, 2) for x in device.split(lengths)]
            inputs = self.processor(videos=videos, do_sample_frames=False, do_resize=False,
                                    cap_pixels_per_frame=False, return_tensors='pt', device='cuda')
            grid = inputs.video_grid_thw
            if grid.tolist() != [[n//2, 14, 14] for n in lengths]:
                raise ValueError('Unexpected processor grid')
            values = inputs.pixel_values_videos.to(dtype=torch.bfloat16)
            grids = grid.to('cuda', non_blocking=True)
        compute = torch.cuda.current_stream()
        compute.wait_stream(self.upload)
        values.record_stream(compute)
        grids.record_stream(compute)
        out = self.model(values, grid_thw=grids).pooler_output
        if out.dtype != torch.bfloat16 or out.shape != (sum(lengths)//2*49, 4096):
            raise ValueError('Unexpected output type or shape')
        valid = torch.isfinite(out).all()
        self.download.wait_stream(compute)
        with torch.cuda.stream(self.download):
            cpu = torch.empty_like(out, device='cpu', pin_memory=True)
            cpu.copy_(out, non_blocking=True)
            out.record_stream(self.download)
            ready = self.download.record_event()
        return ready, host, cpu, valid, grid.tolist()

    @staticmethod
    def collect(job):
        ready, host, cpu, valid, grids = job
        ready.synchronize()
        if not valid.item():
            raise ValueError('Nonfinite features')
        return cpu, grids

    def encode(self, items, results):
        tensors, metadata = {}, []
        queue = deque()
        def finish():
            start, group, job = queue.popleft()
            features, grids = self.collect(job)
            offset = 0
            for j, ((_, indices, times), grid) in enumerate(zip(group, grids)):
                task, row = items[start+j]
                size = grid[0] * 49
                tensors[str(start+j)] = features[offset:offset+size].clone()
                metadata.append([task, row['dataset'], row['id'], row['sha256'], grid, indices, times])
                offset += size
        for start in range(0, len(items), 4):
            group = results[start:start+4]
            queue.append((start, group, self.enqueue(group)))
            if len(queue) >= 2:
                finish()
            vf.guard()
        while queue:
            finish()
        return tensors, metadata

    def publish(self, target, items, results, writer):
        labels = {r['dataset'] for _, r in items}
        label = items[0][1]['dataset']
        if (len(labels) != 1 or label not in ('asl-citizen', 'how2sign', 'openasl')
                or self.verified.get(label) is False):
            return vf.publish(target, items, results, self.model, self.processor,
                              gpu_processor=True, writer=writer)
        if label not in self.verified:
            # Read each decode future only once. The two paths see identical pixels.
            decoded = results[:]
            reference = vf.publish(None, items, decoded, self.model, self.processor,
                                   gpu_processor=True, writer=Capture())
            candidate = self.encode(items, decoded)
            self.verified[label] = identical(reference, candidate)
            if self.verified[label]:
                print(f'{label} | CUDA streams | {len(items)} clips bit-exact with metadata', flush=True)
                tensors, metadata = candidate
            else:
                print(f'{label} | CUDA streams mismatch | using original encoder', flush=True)
                tensors, metadata = reference
        else:
            tensors, metadata = self.encode(items, results)
        return writer.submit(vf.commit, target, tensors, metadata)
