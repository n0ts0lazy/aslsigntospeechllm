"""Training telemetry. One writer per worker attempt, any number of viewers.

Call record with phase-local counts and current rates in clips/s and target
tokens/s. Memory values are system-wide GiB unless explicitly marked peak.
Call checkpoint only after the epoch store commits. Logs are observational,
never a source of recovery state.
"""
import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

from filelock import FileLock, Timeout
from control import COMMANDS, Journal, RUN, now

PHASES = ('training', 'validation')
COMMON = 'timestamp attempt epoch phase step done total'.split()
QUALITY = 'loss lr chrf bleu'.split()
SPEED = 'clips_s tokens_s eta_s'.split()
HARDWARE = 'cpu_pct gpu_pct ram_gib vram_gib peak_vram_gib free_ram_gib free_vram_gib'.split()


class Telemetry:
    def __init__(self, run_dir):
        self.folder = Path(run_dir)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.phases = {}
        self.unit = None

    def _append(self, name, columns, row):
        with (self.folder / (name + '.csv')).open('a', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, columns, extrasaction='ignore')
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def record(self, phase, *, epoch, done, total, attempt=1, **metrics):
        if phase not in PHASES or not 0 <= done <= total or total <= 0:
            raise ValueError('Expected training or validation and valid phase counts')
        unknown = metrics.keys() - set(QUALITY + HARDWARE + SPEED + ['step'])
        if unknown:
            raise ValueError(f'Unknown telemetry fields {unknown}')
        row = dict(timestamp=now(), attempt=attempt, epoch=epoch, phase=phase,
                   done=done, total=total, **metrics)
        if self.unit != (epoch, attempt):
            self.unit = epoch, attempt
            self.phases.clear()
        payload = json.dumps(dict(row, phases={**self.phases, phase: row}), allow_nan=False)
        for name, fields in ((phase, QUALITY), ('hardware', HARDWARE), ('throughput', SPEED)):
            self._append(name, COMMON + fields, row)
        self.phases[phase] = row
        temp = self.folder / 'progress.json.tmp'
        temp.write_text(payload, encoding='utf8')
        # A concurrent Windows status reader may briefly block replacement.
        for retry in range(5):
            try:
                temp.replace(self.folder / 'progress.json')
                break
            except PermissionError:
                if retry == 4:
                    raise
                time.sleep(.02)

    def checkpoint(self, epoch, path, score=None):
        row = dict(timestamp=now(), epoch=epoch, path=str(path), score=score)
        self._append('checkpoints', list(row), row)


def snapshot(folder):
    try:
        data = json.loads((folder / 'progress.json').read_text(encoding='utf8'))
        if isinstance(data, dict) and data.get('phase') in PHASES:
            return data
    except (OSError, ValueError):
        pass
    return {}


def state(folder):
    event = 'idle'
    try:
        with (folder / 'interrupts.csv').open(encoding='utf8', newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('event') and row['event'] != 'request':
                    event = row['event']
    except (OSError, ValueError, csv.Error):
        pass
    return event


def number(value, fmt='.2f'):
    if isinstance(value, (float, int)) and math.isfinite(value):
        return format(value, fmt)
    return '--'


def duration(seconds):
    if number(seconds) == '--' or seconds < 0:
        return '--'
    hours, rem = divmod(round(seconds), 3600)
    return f'{hours:02}:{rem // 60:02}:{rem % 60:02}'


def table(data, event, width=80):
    width = max(1, min(width, 106))
    lines = [f"Sign2Speech  |  {event}  |  Epoch {data.get('epoch', '-')}  "
             f"Attempt {data.get('attempt', '-')}  Step {data.get('step', '-')}",
             f"Last sample  {data.get('timestamp', 'waiting for trainer')}"]
    phases = data.get('phases') or {data.get('phase'): data}
    for phase in PHASES:
        row = phases.get(phase, {}) if isinstance(phases, dict) else {}
        done, total = row.get('done'), row.get('total')
        valid = isinstance(total, int) and isinstance(done, int) and total > 0 and 0 <= done <= total
        fraction = done / total if valid else 0
        counts = f'{done:,}/{total:,}' if valid else '--'
        size = max(4, width - 47)
        filled = int(fraction * size)
        bar = '#' * filled + '.' * (size - filled)
        mark = '>' if phase == data.get('phase') else ' '
        lines.extend(['-' * width,
                      f'{mark} {phase.title():11} [{bar}] {fraction:6.1%}  {counts}',
                      f"  ETA {duration(row.get('eta_s'))}   Loss {number(row.get('loss'))}   "
                      f"Clips/s {number(row.get('clips_s'))}   Tokens/s {number(row.get('tokens_s'), '.1f')}"])
    train = phases.get('training', {}) if isinstance(phases, dict) else {}
    val = phases.get('validation', {}) if isinstance(phases, dict) else {}
    lines.extend(['-' * width,
                  f"LR {number(train.get('lr'), '.3g')}   chrF {number(val.get('chrf'))}   BLEU {number(val.get('bleu'))}",
                  f"CPU {number(data.get('cpu_pct'), '.1f')}%   GPU {number(data.get('gpu_pct'), '.1f')}%   "
                  f"Peak VRAM {number(data.get('peak_vram_gib'))} GiB"])
    for kind in ('ram', 'vram'):
        lines.append(f"{kind.upper():4}  {number(data.get(kind + '_gib'))} GiB used   "
                     f"{number(data.get('free_' + kind + '_gib'))} GiB free")
    return [line[:width].ljust(width) for line in lines]


def dispatch(folder, command):
    cmd = command.strip().lower().lstrip('/')
    if cmd not in COMMANDS:
        return 'Unknown command'
    if not (folder / 'control.sqlite').exists():
        return 'Supervisor offline'
    try:
        with FileLock(str(folder) + '.lock', timeout=0):
            return 'Supervisor offline'
    except Timeout:
        journal = Journal(folder)
        try:
            with redirect_stdout(io.StringIO()) as output:
                journal.send(cmd)
            return output.getvalue().splitlines()[0] if output.getvalue() else f'Queued /{cmd}'
        finally:
            journal.db.close()


def watch(run_dir, *, once=False):
    folder = Path(run_dir)
    if once or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print('\n'.join(table(snapshot(folder), state(folder))))
        return
    import msvcrt
    os.system('')  # Enable Windows ANSI terminal sequences.
    command = note = ''
    refresh = 0
    sys.stdout.write('\033[?1049h\033[?25l')
    try:
        while True:
            if time.monotonic() >= refresh:
                data, event = snapshot(folder), state(folder)
                refresh = time.monotonic() + 1
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ('\x00', '\xe0'):
                    msvcrt.getwch()
                elif key == '\r':
                    if command.lower().lstrip('/') == 'detach':
                        return
                    note = dispatch(folder, command)
                    command = ''
                    refresh = 0
                elif key == '\b':
                    command = command[:-1]
                elif key.isprintable() and len(command) < 32:
                    command += key
            w, h = shutil.get_terminal_size()
            width = max(1, w - 1)
            lines = table(data, event, width)[:max(0, h - 4)]
            lines += ['/pause /release /resume /retry /stop /status /detach', note, '> ' + command]
            sys.stdout.write('\033[H' + '\033[K\r\n'.join(line[:width] for line in lines) + '\033[J')
            sys.stdout.flush()
            time.sleep(.1)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write('\033[?25h\033[?1049l')
        sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN / 'train')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    watch(args.run_dir, once=args.once)
