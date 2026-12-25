"""Training telemetry. One writer per worker attempt, any number of viewers.

Call record with phase-local counts and current rates in clips/s and target
tokens/s. Memory values are system-wide GiB unless explicitly marked peak.
Call checkpoint only after the epoch store commits. Logs are observational,
never a source of recovery state.
"""
import csv
import json
import os
from pathlib import Path
import time

from control import now

PHASES = ('training', 'validation')
COMMON = 'timestamp attempt epoch phase step done total'.split()
QUALITY = 'loss lr chrf bleu how2sign openasl scored'.split()
SPEED = 'clips_s tokens_s eta_s'.split()
HARDWARE = 'cpu_pct gpu_pct ram_gib vram_gib peak_vram_gib free_ram_gib free_vram_gib'.split()


class Telemetry:
    def __init__(self, run_dir):
        self.folder = Path(run_dir)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.phases = {}
        self.unit = None
        self.context = {}

    def _append(self, name, columns, row):
        with (self.folder / (name + '.csv')).open('a', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, columns, extrasaction='ignore')
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def loader_wait(self, epoch, attempt, step, clips, wait_s, update_s):
        row = dict(timestamp=now(), epoch=epoch, attempt=attempt, step=step, clips=clips,
                   window_wait_ms=round(wait_s * 1000, 3), update_ms=round(update_s * 1000, 3))
        self._append('loader', list(row), row)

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
        payload = json.dumps(dict(row, phases={**self.phases, phase: row}, context=self.context), allow_nan=False)
        for name, fields in ((phase, QUALITY), ('hardware', HARDWARE), ('throughput', SPEED)):
            self._append(name, COMMON + fields, row)
        self.phases[phase] = row
        self._publish(payload)

    def _publish(self, payload):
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

    def summary(self, epoch, scores):
        row = dict(timestamp=now(), epoch=epoch, step=scores['step'],
                   train_loss=scores['train_loss'], val_loss=scores['val_loss'],
                   chrf=scores['chrf'], bleu=scores['bleu'], best=scores['best'], stale=scores['stale'],
                   how2sign=scores['domains']['how2sign']['chrf'], openasl=scores['domains']['openasl']['chrf'],
                   train_seconds=scores['train_seconds'], val_seconds=scores['val_seconds'],
                   capped=scores['hit_generation_limit'])
        self._append('epochs', list(row), row)
        if 'patience' in self.context and 'validation' in self.phases:
            self.context.update(previous=scores['chrf'], best=scores['best'], stale=scores['stale'],
                                committed=epoch)
            payload = dict(self.phases['validation'], phases=self.phases, context=self.context)
            self._publish(json.dumps(payload, allow_nan=False))


def snapshot(folder):
    try:
        data = json.loads((folder / 'progress.json').read_text(encoding='utf8'))
        if isinstance(data, dict) and data.get('phase') in PHASES:
            return data
    except (OSError, ValueError):
        pass
    return {}
