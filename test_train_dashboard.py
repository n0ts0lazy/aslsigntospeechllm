"""CPU-only checks using isolated synthetic training telemetry."""
import csv
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from filelock import FileLock
from train_dashboard import Journal, Telemetry, dispatch, snapshot, state, table, watch


class TestDashboard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def rows(self, name):
        with (self.folder / (name + '.csv')).open(newline='', encoding='utf8') as f:
            return list(csv.DictReader(f))

    def test_append_and_bars(self):
        log = Telemetry(self.folder)
        log.record('training', epoch=1, done=12, total=12, loss=1, lr=.0001, step=3)
        log.record('validation', epoch=1, done=2, total=4, loss=.54, chrf=70,
                   bleu=55, clips_s=2, tokens_s=40, eta_s=61, cpu_pct=12, gpu_pct=94,
                   ram_gib=25, vram_gib=9, peak_vram_gib=10)
        data = snapshot(self.folder)
        lines = table(data, 'running')
        self.assertTrue(all(len(line) == 80 for line in lines))
        for value in ('Training', 'Validation', '100.0%', '50.0%', '00:01:01', '70.00',
                      '55.00', '94.0%', '25.00', '40.0', '0.0001'):
            self.assertIn(value, '\n'.join(lines))
        log.checkpoint(1, 'a,b', 70)
        self.assertEqual(self.rows('checkpoints')[0]['path'], 'a,b')
        log.record('training', epoch=1, attempt=2, done=1, total=12)
        self.assertNotIn('validation', snapshot(self.folder)['phases'])
        Telemetry(self.folder).record('training', epoch=2, done=0, total=12)
        for name, count in [('training', 3), ('validation', 1), ('hardware', 4), ('throughput', 4)]:
            self.assertEqual(len(self.rows(name)), count)
        self.assertEqual(self.rows('throughput')[1]['tokens_s'], '40')

    def test_idle_and_invalid(self):
        with redirect_stdout(io.StringIO()) as result:
            watch(self.folder, once=True)
        self.assertIn('waiting for trainer', result.getvalue())
        self.assertFalse(list(self.folder.iterdir()))
        log = Telemetry(self.folder)
        with self.assertRaises(ValueError):
            log.record('training', epoch=1, done=2, total=1)
        with self.assertRaises(ValueError):
            log.record('validation', epoch=1, done=1, total=2, loss=float('nan'))
        self.assertFalse(list(self.folder.iterdir()))
        (self.folder / 'progress.json').write_text('{')
        self.assertEqual(snapshot(self.folder), {})

    def test_commands_only_when_attached(self):
        journal = Journal(self.folder)
        self.addCleanup(journal.db.close)
        journal.record('running')
        self.assertIn('offline', dispatch(self.folder, '/pause'))
        self.assertIsNone(journal.pop())
        with FileLock(str(self.folder) + '.lock'):
            for cmd in ('pause', 'release', 'resume', 'retry', 'stop'):
                dispatch(self.folder, '/' + cmd)
                self.assertEqual(journal.pop(), cmd)
            dispatch(self.folder, '/status')
            self.assertIsNone(journal.pop())
        self.assertEqual(state(self.folder), 'running')


if __name__ == '__main__':
    unittest.main()
