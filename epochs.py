"""Crash consistency for a future trainer. An epoch becomes visible only AFTER validation."""
from pathlib import Path
from contextlib import contextmanager
from filelock import FileLock
import hashlib, json, math, os, sqlite3, uuid
from control import Journal, now

def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()

class EpochStore:
    def __init__(self,folder,signature):
        self.folder=Path(folder).resolve()
        self.journal=Journal(self.folder)
        self.db=self.journal.db
        self.signature=signature
        self.db.execute("""CREATE TABLE IF NOT EXISTS epochs(
          epoch INTEGER PRIMARY KEY, signature TEXT, filename TEXT, sha256 TEXT, metrics TEXT)""")
        self.lock=FileLock(self.folder/'epoch.lock',timeout=0)

    def latest(self):
        for n,sig,name,sha,metrics in self.db.execute('SELECT * FROM epochs ORDER BY epoch DESC'):
            if sig!=self.signature: raise ValueError('Run signature changed. Use a separate run.')
            path=self.folder/name
            if path.is_file() and digest(path)==sha: return n,path,json.loads(metrics)
            self.journal.record('corrupt',name)
        return 0,None,{}

    @contextmanager
    def epoch(self):
        """Yields next index, last valid bundle, and commit callback for one worker."""
        with self.lock:
            last,previous,_=self.latest()
            n=last+1
            # A killed writer can leave a partial or unreferenced bundle. Never load it.
            for partial in self.folder.glob('epoch-*.incomplete'):
                partial.unlink()
            self.journal.record('epoch_started',n)
            committed=False
            def commit(save,metrics):
                nonlocal committed
                if committed: raise RuntimeError('Already committed')
                if not all(math.isfinite(metrics[k]) for k in ('val_loss','chrf')):
                    raise ValueError('Invalid validation')
                encoded=json.dumps(metrics,allow_nan=False)
                path=self.folder/f'epoch-{n}-{uuid.uuid4().hex}.bundle'
                temp=path.with_suffix('.incomplete')
                with temp.open('xb') as out:
                    save(out)
                    if out.tell()==0: raise ValueError('Empty checkpoint')
                    out.flush()
                    os.fsync(out.fileno())
                sha=digest(temp)
                os.replace(temp,path)
                with self.db:
                    self.db.execute('DELETE FROM epochs WHERE epoch>=?',(n,))
                    self.db.execute('INSERT INTO epochs VALUES(?,?,?,?,?)',
                                    (n,self.signature,path.name,sha,encoded))
                    self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',
                                    (now(),'epoch_validated',str(n)))
                committed=True
                self.journal.export()
                # Keep best, latest and its predecessor for integrity fallback.
                rows=self.db.execute('SELECT epoch,filename,metrics FROM epochs').fetchall()
                best=max(rows,key=lambda row:json.loads(row[2])['chrf'])[1]
                keep={name for i,name,_ in rows if i>=n-1 or name==best}
                for old in self.folder.glob('epoch-*.bundle'):
                    if old.name not in keep: old.unlink()
            try:
                yield n,previous,commit
            finally:
                if not committed: self.journal.record('epoch_discarded',n)

    def run_one(self,restore,train,validate,save):
        """Caller supplies trusted serialization and all model/optimizer/RNG operations."""
        with self.epoch() as (n,previous,commit):
            restore(previous)
            train(n)
            metrics=validate(n)
            commit(save,metrics)
            return metrics
