"""Queue CPU loads and one stream per video decoder without changing shard order."""
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import vision_features as vf

# The two hardware decoders have been checked against software on these profiles.
# The file-level 8-bit H.264 check is in vision_features.decode.
PROFILES = {'how2sign', 'openasl', 'ms-asl', 'asl-citizen'}
DEVICES = ('nvdec', 'radeon')


class DecodePools:
    def __init__(self, workers, gate, devices=DEVICES):
        self.gate = gate
        self.workers = workers
        self.devices = devices
        self.stack = ExitStack()
        self.lock = threading.Lock()
        self.pending = Counter()
        self.seconds = {}
        self.checked = Counter()
        self.disabled = set()
        self.shard_seconds = {}
        self.fallbacks = Counter()

    def __enter__(self):
        self.pools = {d: self.stack.enter_context(ThreadPoolExecutor(
            self.workers if d == 'cpu' else 1, thread_name_prefix=d))
            for d in ('cpu', *self.devices)}
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def plan(self, items):
        # Weight the next shard by measured service time. Use 55% of each
        # decoder's observed capacity so one slow stream cannot block the RTX.
        name = items[0][1]['dataset']
        if name not in PROFILES:
            return {}
        candidates = [i for i, (_, r) in enumerate(items)
                      if r['dataset'] == name and r.get('frames', 100) >= 48]
        slots = []
        with self.lock:
            for d in self.devices:
                key = name, d
                if key in self.disabled:
                    continue
                initial = (1.45 if d == 'nvdec' else 1.6) if name == 'how2sign' else 0.6
                cost = self.seconds.get(key, initial)
                interval = self.shard_seconds.get(name, 1.9 if name in ('how2sign','openasl') else 1.)
                share = max(1, int(0.55 * interval / max(0.05, cost)))
                # Feed future shards ahead of the encoder without growing a backlog.
                count = max(0, min(share, 2 * share - self.pending[d]))
                slots.extend((i, d) for i in range(count))
        if not candidates or not slots:
            return {}
        n = min(len(slots), len(candidates))
        # Spread work evenly, keeping the first CPU batch immediately available.
        return {candidates[((i+1)*len(candidates)-1)//n]: sorted(slots)[i][1] for i in range(n)}

    def submit(self, items):
        routes = self.plan(items)
        jobs = []
        for i, item in enumerate(items):
            d = routes.get(i, 'cpu')
            if d != 'cpu':
                with self.lock:
                    self.pending[d] += 1
            jobs.append((d, self.pools[d].submit(self.gate.decode, item, d, self)))
        return jobs

    def read(self, item, d):
        if d == 'cpu':
            return vf.decode(item), d
        key = item[1]['dataset'], d
        try:
            if key not in self.disabled:
                start = time.monotonic()
                try:
                    decoded = vf.decode(item, d)
                except (vf.av.error.FFmpegError, ValueError, RuntimeError, OSError) as exc:
                    if str(exc) != 'Software-only source profile':
                        self.fallbacks[key] += 1
                        if self.fallbacks[key] >= 3:
                            self.disable(key, str(exc))
                else:
                    elapsed = time.monotonic() - start
                    with self.lock:
                        self.seconds[key] = 0.75 * self.seconds.get(key, elapsed) + 0.25 * elapsed
                    if self.checked[key] % 128 == 0:
                        ref = vf.decode(item)
                        if decoded[1:] != ref[1:] or not vf.np.array_equal(decoded[0], ref[0]):
                            self.disable(key, 'timestamp or pixel mismatch')
                            return ref, 'cpu'
                    self.checked[key] += 1
                    return decoded, d
            return vf.decode(item), 'cpu'
        finally:
            with self.lock:
                self.pending[d] -= 1

    def disable(self, key, reason):
        with self.lock:
            self.disabled.add(key)
        print(f'CPU fallback | {key[0]} | {key[1]} | {reason}', flush=True)

    def feedback(self, dataset, seconds):
        previous = self.shard_seconds.get(dataset, seconds)
        self.shard_seconds[dataset] = 0.8 * previous + 0.2 * seconds


class OrderedBatch:
    def __init__(self, pool, items):
        self.pool = pool
        self.futures = pool.submit(items)
        self.counts = Counter()
        self.wait = Counter()

    def __getitem__(self, sl):
        results = []
        for route, future in self.futures[sl]:
            start = time.monotonic()
            decoded, device = future.result()
            self.wait[route] += time.monotonic() - start
            self.counts[device] += 1
            results.append(decoded)
        self.pool.gate.check_gpu()
        return results
