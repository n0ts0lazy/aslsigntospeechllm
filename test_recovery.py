"""Synthetic tests with no training loop, model or GPU allocation."""
import pathlib, subprocess, sys, tempfile, time, unittest
from control import Journal, supervise
from epochs import EpochStore

class Recovery(unittest.TestCase):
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

    def test_commands(self):
        with tempfile.TemporaryDirectory() as d:
            j=Journal(d)
            code="from control import supervise; import sys,pathlib;supervise(pathlib.Path(sys.argv[1]),[sys.executable,'-c','import time; time.sleep(30)'],False)"
            p=subprocess.Popen([sys.executable,'-c',code,d])
            try:
                def wait(event,count=1):
                    for i in range(100):
                        if j.db.execute('select count(*) from log where event=?',(event,)).fetchone()[0]>=count:return
                        time.sleep(.1)
                    self.fail(event)
                wait('running')
                j.send('/pause');wait('paused')
                j.send('resume');wait('running',2)
                j.send('retry');wait('running',3)
                j.send('release');wait('paused',2)
                j.send('stop');self.assertEqual(p.wait(10),0)
                self.assertIn('stopped',(pathlib.Path(d)/'interrupts.csv').read_text())
            finally:
                if p.poll() is None: p.kill();p.wait()
                j.db.close()
if __name__=='__main__': unittest.main()
