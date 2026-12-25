"""Synthetic tests with no training loop, model or GPU allocation."""
import subprocess, sys, tempfile, unittest
from epochs import EpochStore

class Recovery(unittest.TestCase):
    def test_hard_exit_during_write_and_after_rename(self):
        with tempfile.TemporaryDirectory() as d:
            s = EpochStore(d, 'fixture')
            try:
                s.run_one(lambda p:None, lambda n:None, lambda n:dict(val_loss=.4, chrf=40),
                          lambda f:f.write(b'validated first epoch'))
                code = """
import os, sys
from epochs import EpochStore
s = EpochStore(sys.argv[1], 'fixture')
stage = sys.argv[2]
def die(): os._exit(42)
def save(f):
    f.write(b'interrupted')
    f.flush()
    if stage == 'write': die()
if stage == 'rename':
    s.db.create_function('die',0,die)
    s.db.execute('CREATE TEMP TRIGGER interrupted BEFORE INSERT ON epochs BEGIN SELECT die(); END')
with s.epoch() as (n, previous, commit):
    assert n == 2 and previous.read_bytes() == b'validated first epoch'
    if stage == 'validation': die()
    commit(save,dict(val_loss=.2,chrf=50))
    die()
"""
                for stage in ('validation', 'write', 'rename', 'committed'):
                    p = subprocess.run([sys.executable,'-B','-X','utf8','-c',code,d,stage],timeout=20)
                    self.assertEqual(p.returncode,42)
                    self.assertEqual(s.latest()[0],2 if stage == 'committed' else 1)
                self.assertEqual(s.db.execute("SELECT count(*) FROM log WHERE event='epoch_discarded'").fetchone()[0],3)
                self.assertEqual(len(list(s.folder.glob('epoch-*.bundle'))),2)
                self.assertFalse(list(s.folder.glob('*.incomplete')))
                self.assertEqual(s.db.execute('PRAGMA integrity_check').fetchone()[0],'ok')
            finally:
                s.db.close()

    def test_epoch(self):
        with tempfile.TemporaryDirectory() as d:
            s=EpochStore(d,'fixture')
            def good(n): return dict(val_loss=.2,chrf=50)
            def fail(n): raise RuntimeError('interrupted validation')
            save=lambda f:f.write(b'valid')
            s.run_one(lambda p:None,lambda n:None,good,save)
            with self.assertRaises(RuntimeError):
                s.run_one(lambda p:None,lambda n:None,fail,save)
            self.assertEqual(s.latest()[0],1)
            code="from epochs import EpochStore;import os,sys;s=EpochStore(sys.argv[1],'fixture');s.run_one(lambda p:None,lambda n:None,lambda n:dict(val_loss=.1,chrf=60),lambda f:os._exit(42))"
            self.assertEqual(subprocess.run([sys.executable,'-c',code,d]).returncode,42)
            self.assertEqual(s.latest()[0],1)
            s.run_one(lambda p:self.assertEqual(p.read_bytes(),b'valid'),lambda n:self.assertEqual(n,2),good,save)
            self.assertEqual(s.latest()[0],2)
            s.latest()[1].write_bytes(b'corrupt')
            self.assertEqual(s.latest()[0],1)
            s.db.close()
