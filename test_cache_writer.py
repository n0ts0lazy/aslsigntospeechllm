"""Exercise write ordering and pressure without touching the feature drive."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest

from cache_writer import BufferedWriter


class WriterTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / 'test.csv'
        self.committed = []
        self.release = Event()

    def submit(self, writer, index):
        target = self.log.parent / f'{index}.safetensors'
        writer.submit(target, {'0': memoryview(b'abc')}, [], (index,))

    def test_bound_and_order(self):
        workers = Barrier(11, timeout=5)
        def commit(target, tensors, metadata):
            if int(target.stem) < 10:
                workers.wait()
            if not self.release.wait(5):
                raise TimeoutError()
            target.write_bytes(tensors['0'])
        with BufferedWriter(commit, self.committed.append, self.log) as writer:
            self.assertEqual(writer.depth, 64)
            for i in range(64):
                writer.before_encode(lambda: False)
                self.submit(writer, i)
            workers.wait()
            self.assertEqual((writer.active, writer.queued), (10, 54))
            self.assertEqual((writer.count, writer.buffered), (64, 192))
            self.assertEqual(self.committed, [])
            with self.assertRaises(RuntimeError):
                self.submit(writer, 64)
            self.release.set()
            writer.before_encode(lambda: False)
            self.submit(writer, 64)
            writer.before_encode(lambda: True)
            self.assertEqual(self.committed, list(range(65)))
            self.assertEqual((writer.count, writer.buffered), (0, 0))
        self.assertEqual(len(list(self.log.parent.glob('*.safetensors'))), 65)
        self.assertFalse(list(self.log.parent.glob('*.ready')))
        with self.log.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(max(int(r['pending']) for r in rows), 64)
        self.assertEqual(rows[-1]['written'], '65')
        for r in rows:
            self.assertEqual(int(r['pending']), sum(int(r[k]) for k in ('active','queued','ready')))

    def test_depth_limits(self):
        for depth in (0, 65):
            with self.assertRaises(ValueError):
                BufferedWriter(None, None, self.log, depth=depth)
        with BufferedWriter(None, None, self.log, depth=24) as writer:
            self.assertEqual(writer.depth, 24)

    def test_failure_prevents_later_publication(self):
        finished = Event()
        def commit(target, tensors, metadata):
            if not self.release.wait(3):
                raise TimeoutError()
            if target.stem == '1':
                self.assertTrue(finished.wait(3))
                raise OSError('simulated write failure')
            target.write_bytes(tensors['0'])
            if target.stem == '4':
                finished.set()
        with self.assertRaisesRegex(OSError, 'simulated'):
            with BufferedWriter(commit, self.committed.append, self.log) as writer:
                for i in range(5):
                    self.submit(writer, i)
                self.release.set()
        self.assertTrue((self.log.parent / '4.ready').exists())
        self.assertEqual(list(self.log.parent.glob('*.safetensors')), [self.log.parent / '0.safetensors'])
        self.assertEqual(self.committed, [0])

    def test_disk_reserve_includes_inflight_data(self):
        def commit(target, tensors, metadata):
            if not self.release.wait(3):
                raise TimeoutError()
            target.write_bytes(tensors['0'])
        with BufferedWriter(commit, self.committed.append, self.log,
                            free_bytes=lambda: 60*2**30 + 2**20 + 100) as writer:
            self.submit(writer, 0)
            with self.assertRaisesRegex(OSError, 'reserve'):
                self.submit(writer, 1)
            self.release.set()
        self.assertEqual(self.committed, [0])


if __name__ == '__main__':
    unittest.main()
