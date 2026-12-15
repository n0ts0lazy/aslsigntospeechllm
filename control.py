"""Durable local command queue and CSV journal shared by the supervisor and CLI."""
import csv, datetime, json, os, sqlite3, subprocess, sys, threading, time
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
COMMANDS = {'pause','release','resume','stop','retry','status'}

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

class Journal:
    def __init__(self, folder):
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.folder/'control.sqlite',timeout=20)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, stamp TEXT, event TEXT, detail TEXT);
            CREATE TABLE IF NOT EXISTS queue(id INTEGER PRIMARY KEY, command TEXT);
        """)
    def record(self,event,detail=''):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',(now(),event,str(detail)))
        self.export()
    def export(self):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            temp=self.folder/f'events-{os.getpid()}.tmp'
            with temp.open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f)
                w.writerow(['id','timestamp','event','detail'])
                w.writerows(self.db.execute('SELECT * FROM log ORDER BY id'))
            try: os.replace(temp,self.folder/'interrupts.csv')
            except PermissionError: print('CSV is open. SQLite log retained for next export.')
    def send(self,cmd):
        cmd=cmd.strip().lower().lstrip('/')
        if cmd not in COMMANDS: raise ValueError('Use pause, release, resume, stop, retry or status')
        if cmd=='status':
            event=self.db.execute('SELECT stamp,event,detail FROM log ORDER BY id DESC LIMIT 1').fetchone()
            print(' | '.join(event) if event else 'No run',flush=True)
            if (self.folder/'progress.json').exists():
                state=json.loads((self.folder/'progress.json').read_text())
                if 'eta' in state and 'nvdec' in state:
                    print(f"Last snapshot | {state['dataset']} | {state['completed']:,}/{state['total']:,}"
                          f" | {state['rows_s']}/s | ETA {state['eta']} | CPU {state['cpu']}"
                          f" NVDEC {state['nvdec']} Radeon {state['radeon']} | G {state['free_GiB']} GiB free",
                          flush=True)
                else: print(state,flush=True)
            self.export()
            return
        with self.db:
            self.db.execute('INSERT INTO queue(command) VALUES(?)',(cmd,))
            self.db.execute('INSERT INTO log(stamp,event,detail) VALUES(?,?,?)',(now(),'request',cmd))
        self.export()
    def pop(self):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row=self.db.execute('SELECT id,command FROM queue ORDER BY id LIMIT 1').fetchone()
            if row: self.db.execute('DELETE FROM queue WHERE id=?',(row[0],))
        return row[1] if row else None

def release(worker):
    if worker is None or worker.poll() is not None: return
    try:
        parent=psutil.Process(worker.pid)
        children=parent.children(recursive=True)
        parent.terminate()
        for child in children:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        _,alive=psutil.wait_procs([parent,*children],timeout=5)
        for p in alive: p.kill()
    except psutil.NoSuchProcess: pass
    worker.wait()

def supervise(folder,argv,interactive=True):
    from filelock import FileLock
    with FileLock(str(folder)+'.lock',timeout=0):
        j=Journal(folder)
        last=j.db.execute("SELECT event FROM log WHERE event!='request' ORDER BY id DESC LIMIT 1").fetchone()
        if last and last[0]=='running': j.record('interrupted','unclean exit, restore last committed unit')
        if interactive and sys.stdin.isatty():
            def read_commands():
                terminal=Journal(folder)
                for line in sys.stdin:
                    try: terminal.send(line)
                    except ValueError as e: print(e)
            threading.Thread(target=read_commands,daemon=True).start()
        worker=None
        launch=True
        try:
            while True:
                cmd=j.pop()
                if cmd in ('pause','release','stop','retry'):
                    release(worker)
                    worker=None
                    launch=cmd=='retry'
                    j.record('stopped' if cmd=='stop' else 'retrying' if launch else 'paused',cmd)
                    print(now(),cmd,'| worker resources released',flush=True)
                    if cmd=='stop': return
                if cmd=='resume' and worker is None: launch=True
                if launch:
                    worker=subprocess.Popen(argv,cwd=ROOT,stdin=subprocess.DEVNULL,
                        env={**os.environ,'S2S_PARENT':str(os.getpid())})
                    launch=False
                    j.record('running',worker.pid)
                    print('Worker',worker.pid,'| Type /pause, /release, /resume, /retry, /stop or /status and press Enter',flush=True)
                if worker is not None and worker.poll() is not None:
                    code=worker.returncode
                    worker=None
                    j.record('failed' if code else 'complete',code)
                    if code: raise SystemExit(code)
                    return
                time.sleep(.35)
        except KeyboardInterrupt:
            release(worker)
            j.record('stopped','Ctrl+C')
        finally:
            release(worker)
            j.db.close()

def parent_guard():
    """Do not leave an orphan GPU worker if the supervising terminal disappears."""
    if 'S2S_PARENT' not in os.environ: return
    p=psutil.Process(int(os.environ['S2S_PARENT']))
    def watch():
        while p.is_running(): time.sleep(1)
        os._exit(75)
    threading.Thread(target=watch,daemon=True).start()

def main(args):
    task=args[0].lower().lstrip('/') if args else 'status'
    job=args[1] if len(args)>1 else 'cache'
    if job not in ('cache','train'): raise SystemExit('Unknown job')
    folder=RUN/job
    j=Journal(folder)
    if task in ('resume','retry') and job=='cache':
        from filelock import FileLock, Timeout
        try:
            with FileLock(str(folder)+'.lock',timeout=0):
                j.record('restart_requested',task)
                task='cache'
        except Timeout:
            pass
    if task in COMMANDS:
        j.send(task)
        return
    if task!='cache' or job!='cache': raise SystemExit('Only cache can be launched. Training is disabled.')
    j.db.close()
    supervise(folder,[sys.executable,'-B','-u','-X','utf8','feature_cache.py'])

if __name__=='__main__': main(sys.argv[1:])
