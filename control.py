"""Durable epoch log and shared run paths."""
import csv, datetime, os, sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
MEMORY_EXIT = 76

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
