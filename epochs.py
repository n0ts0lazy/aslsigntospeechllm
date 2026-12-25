"""Crash consistency for the trainer. An epoch becomes visible only after validation."""
from pathlib import Path
from contextlib import contextmanager
from filelock import FileLock
import hashlib, json, math, os, re, uuid
from control import Journal, now

def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def publish(temp, path):
    """Finish the same-directory rename before the database can refer to the file."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        move = ctypes.WinDLL('kernel32', use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        if not move(str(temp), str(path), 0x8):  # MOVEFILE_WRITE_THROUGH
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def owned_files(folder, suffix):
    for path in folder.glob(f'epoch-*.{suffix}'):
        if re.fullmatch(r'epoch-[0-9]+-[0-9a-f]{32}', path.stem):
            yield path


class EpochStore:
    def __init__(self,folder,signature,*,parent=None):
        self.folder=Path(folder).resolve()
        self.journal=Journal(self.folder)
        self.db=self.journal.db
        self.signature=signature
        self.parent=parent
        self.db.execute("""CREATE TABLE IF NOT EXISTS epochs(
          epoch INTEGER PRIMARY KEY, signature TEXT, filename TEXT, sha256 TEXT, metrics TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS inflight(
          slot INTEGER PRIMARY KEY CHECK(slot=1), epoch INTEGER, signature TEXT)""")
        self.lock=FileLock(self.folder/'epoch.lock',timeout=0)

    def latest(self):
        if self.parent:
            boundary=self.parent['epoch']
            source=self.db.execute('SELECT signature,sha256 FROM epochs WHERE epoch=?',(boundary,)).fetchone()
            if source!=(self.parent['signature'],self.parent['sha256']):
                raise ValueError('Continuation checkpoint not found in the original journal')
        for n,sig,name,sha,metrics in self.db.execute('SELECT * FROM epochs ORDER BY epoch DESC'):
            if self.parent and n<boundary:
                raise ValueError('Cannot recover below the continuation checkpoint')
            expected=self.parent['signature'] if self.parent and n==boundary else self.signature
            if sig!=expected: raise ValueError('Run signature changed. Use a separate run.')
            path=self.folder/name
            if path.is_file() and digest(path)==sha:
                scores=json.loads(metrics)
                if all(math.isfinite(scores[k]) for k in ('val_loss','chrf')):
                    return n,path,scores
            self.journal.record('corrupt',name)
        return 0,None,{}

    def _discard_pending(self,reason):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            pending=self.db.execute('SELECT epoch,signature FROM inflight').fetchone()
            if pending:
                n,sig=pending
                # A stopped attempt can predate an authenticated continuation.
                inherited=(self.parent and sig==self.parent['signature']
                           and n==self.parent['epoch']+1)
                if sig!=self.signature and not inherited:
                    raise ValueError('Interrupted run has a different signature. Use a separate run.')
                self.db.execute('DELETE FROM inflight')
                self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',
                                (now(),'epoch_discarded',f'{n} | {reason}'))
        if pending: self.journal.export()

    @contextmanager
    def epoch(self):
        """Yields next index, last valid bundle, and commit callback for one worker."""
        with self.lock:
            last,previous,_=self.latest()
            n=last+1
            self._discard_pending('worker interrupted before validation commit')
            # A killed writer can leave a partial or unreferenced bundle. Never load it.
            for partial in owned_files(self.folder,'incomplete'):
                partial.unlink()
            registered={r[0] for r in self.db.execute('SELECT filename FROM epochs')}
            for orphan in owned_files(self.folder,'bundle'):
                if orphan.name not in registered:
                    orphan.unlink()
            with self.db:
                self.db.execute('INSERT INTO inflight VALUES(1,?,?)',(n,self.signature))
                self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',
                                (now(),'epoch_started',str(n)))
            self.journal.export()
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
                publish(temp,path)
                with self.db:
                    self.db.execute('DELETE FROM epochs WHERE epoch>=?',(n,))
                    self.db.execute('INSERT INTO epochs VALUES(?,?,?,?,?)',
                                    (n,self.signature,path.name,sha,encoded))
                    self.db.execute('DELETE FROM inflight')
                    self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',
                                    (now(),'epoch_validated',str(n)))
                committed=True
                self.journal.export()
                # Keep best, latest and its predecessor for integrity fallback.
                rows=self.db.execute('SELECT epoch,filename,metrics FROM epochs').fetchall()
                best=max(rows,key=lambda row:json.loads(row[2])['chrf'])[1]
                keep={name for i,name,_ in rows if i>=n-1 or name==best}
                if self.parent:
                    keep.update(name for i,name,_ in rows if i==self.parent['epoch'])
                for old in owned_files(self.folder,'bundle'):
                    if old.name not in keep: old.unlink()
            try:
                yield n,previous,commit
            finally:
                if not committed:
                    self._discard_pending('attempt failed before commit')

    def run_one(self,restore,train,validate,save):
        """Caller supplies trusted serialization and all model/optimizer/RNG operations."""
        with self.epoch() as (n,previous,commit):
            restore(previous)
            train(n)
            metrics=validate(n)
            commit(save,metrics)
            return metrics
