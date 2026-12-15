"""Parallel file writes with a bounded queue and ordered publication."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import threading
import time

MAX_WRITE_DEPTH = 64


class BufferedWriter:
    def __init__(self, prepare, record, path, depth=MAX_WRITE_DEPTH, workers=10, *, free_bytes=None):
        if not 1 <= depth <= MAX_WRITE_DEPTH or not 1 <= workers <= 10:
            raise ValueError(f'Expected 1–{MAX_WRITE_DEPTH} buffer slots and 1–10 writers')
        self.prepare, self.record = prepare, record
        self.depth, self.workers = depth, workers
        self.free_bytes = free_bytes
        self.path = path
        self.pending = deque()
        self.lock = threading.Lock()
        self.count = self.buffered = self.written = 0
        self.active = self.queued = 0
        self.last_seconds = 0.
        self.failed = threading.Event()
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix='cache-writer')
        self.publisher = ThreadPoolExecutor(1, thread_name_prefix='cache-publish')

    def __enter__(self):
        self._log('ready')
        return self

    def _log(self, event):
        # A separate append-only file keeps the old dashboard CSV readable.
        with self.path.open('a', newline='') as f:
            output = csv.writer(f)
            if not f.tell():
                output.writerow(('time','pid','event','pending','depth','buffer_mib',
                                 'written','last_write_s','active','workers','queued','ready'))
            output.writerow((round(time.time(),3),os.getpid(),event,self.count,self.depth,
                             round(self.buffered/2**20,2),self.written,round(self.last_seconds,4),
                             self.active,self.workers,self.queued,self.count-self.active-self.queued))

    def _write(self, target, tensors, metadata, size):
        if self.failed.is_set():
            return
        with self.lock:
            self.queued -= 1
            self.active += 1
            self._log('writing')
        try:
            start = time.monotonic()
            staged = target.with_suffix('.ready')
            self.prepare(staged, tensors, metadata)
            duration = time.monotonic() - start
        finally:
            with self.lock:
                self.active -= 1
                self.buffered -= size
        with self.lock:
            self.last_seconds = duration
            self._log('verified')
        return staged

    def _publish(self, future, target, work):
        # Only this thread can create final filenames or advance progress.
        # A later write may already be verified, but it cannot skip a failed one.
        if self.failed.is_set():
            return
        try:
            staged = future.result()
            os.replace(staged, target)
            with self.lock:
                self.count -= 1
                self.written += 1
                self._log('committed')
            self.record(*work)
        except BaseException:
            self.failed.set()
            raise

    def drain(self):
        while self.pending:
            self.pending.popleft().result()

    def before_encode(self, low_memory):
        # Backpressure at the depth limit. Under RAM pressure drain before encoding.
        while self.pending and (self.pending[0].done() or len(self.pending) >= self.depth):
            self.pending.popleft().result()
        if self.pending and (self.failed.is_set() or low_memory()):
            self.drain()

    def submit(self, target, tensors, metadata, work):
        if self.failed.is_set():
            self.drain()
            raise RuntimeError('Writer failed')
        if len(self.pending) >= self.depth:
            raise RuntimeError('Write buffer full')
        size = sum(t.nbytes for t in tensors.values())
        with self.lock:
            # Allow for all unflushed payloads and up to 1 MiB of headers per file.
            if self.free_bytes is not None:
                needed = self.buffered + size + (self.queued+self.active+1)*2**20
                if self.free_bytes() < 60*2**30 + needed:
                    raise OSError('Disk reserve reached')
            self.count += 1
            self.queued += 1
            self.buffered += size
            self._log('submitted')
        future = self.executor.submit(self._write, target, tensors, metadata, size)
        self.pending.append(self.publisher.submit(self._publish, future, target, work))

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.drain()
        finally:
            self.publisher.shutdown(wait=True, cancel_futures=True)
            self.executor.shutdown(wait=True, cancel_futures=True)
