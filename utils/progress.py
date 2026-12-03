"""Parent-owned progress bars and small, throttled worker notifications."""
from contextlib import contextmanager
from contextvars import ContextVar
from queue import Empty
from io import TextIOBase
import time
from datetime import timedelta
from math import ceil
from rich.text import Text

from rich.console import Console
from rich.progress import (Progress, TextColumn, BarColumn, MofNCompleteColumn,
                           TimeElapsedColumn, TimeRemainingColumn)

_reporter = ContextVar('training_progress', default=None)


class WorkerOutput(TextIOBase):
    """Send worker logs and warnings to the terminal-owning parent."""
    def __init__(self, send):
        self.send = send
        self.pending = ''

    def write(self, text):
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            self.send(('log', line))
        return len(text)

    def flush(self):
        if self.pending:
            self.send(('log', self.pending))
            self.pending = ''


class Reporter:
    def __init__(self, send, batch, interval=.5):
        self.send, self.batch, self.interval = send, batch, interval
        self.last = 0.
        self.active = ()
        self.phase = None

    def update(self, seeds, step, total, detail='', phase='training'):
        seeds = tuple(int(s) for s in seeds)
        now = time.monotonic()
        if seeds == self.active and phase == self.phase and step not in (0, total) and now - self.last < self.interval:
            return
        self.last, self.active = now, seeds
        self.phase = phase
        self.send(('update', self.batch, seeds, int(step), int(total), detail, phase))

    def finish(self, seeds):
        self.send(('finish', self.batch, tuple(int(s) for s in seeds)))
        self.active = ()


@contextmanager
def reporting(send, batch):
    token = _reporter.set(Reporter(send, batch))
    try:
        yield
    finally:
        _reporter.reset(token)


def update(seeds, step, total, detail='', phase='training'):
    reporter = _reporter.get()
    if reporter is not None:
        reporter.update(seeds, step, total, detail, phase)


def finish(seeds):
    reporter = _reporter.get()
    if reporter is not None:
        reporter.finish(seeds)


class RemainingTime(TimeRemainingColumn):
    """Overall ETA uses total observed work, avoiding bursts of completed seeds."""
    def render(self, task):
        if not task.fields.get('aggregate', False):
            return super().render(task)
        work = task.fields.get('work', 0.)
        if task.finished:
            return Text('0:00:00')
        if work <= 0 or task.elapsed is None:
            return Text('-:--:--')
        seconds = ceil(task.elapsed * max(0., task.total-work) / work)
        return Text(str(timedelta(seconds=seconds)))


class RunProgress:
    """Only the parent renders. Completed seed rows disappear immediately."""
    def __init__(self, label, total, console=None):
        self.console = console or Console(stderr=True)
        self.enabled = self.console.is_terminal
        self.bars = Progress(TextColumn('{task.description}'), BarColumn(bar_width=12),
                             MofNCompleteColumn(), TextColumn('{task.fields[detail]}'),
                             TimeElapsedColumn(), RemainingTime(),
                             console=self.console, disable=not self.enabled,
                             refresh_per_second=4)
        self.overall = self.bars.add_task(f'{label} seeds', total=total, detail='completed', aggregate=True, work=0.)
        self.active = {}
        self.completed = set()
        self.fractions = {}
        self.rows_per_batch = 8  # larger batches get a single row

    def __enter__(self):
        self.bars.start()
        return self

    def handle(self, event):
        if event[0] == 'log':
            self.console.print(event[1], markup=False, highlight=False)
            return
        kind, batch, seeds, *values = event
        # Large GPU batches advance together: one row per batch instead of one per seed.
        grouped = len(seeds) > self.rows_per_batch
        for seed in seeds:
            key = (batch, seed)
            row = (batch, None) if grouped else key
            if kind == 'finish':
                if key in self.completed:
                    continue
                self.completed.add(key)
                self.fractions.pop(key, None)
                task = self.active.pop(row, None)
                if task is not None:
                    self.bars.remove_task(task)
                self.bars.advance(self.overall)
            elif key not in self.completed:
                step, total, detail, phase = values
                self.fractions[key] = min(1., max(0., step / total)) if total else 0.
                if row not in self.active:
                    label = f'B{batch + 1} {len(seeds)} seeds' if grouped else f'B{batch + 1} s{seed}'
                    self.active[row] = self.bars.add_task(label, total=total, detail='')
                detail = detail.replace('iteration ', 'it ').replace('episode ', 'ep ').replace('updates ', 'upd ')
                phase = {'training': '', 'evaluating': 'eval',
                         'initial evaluation': 'eval', 'initializing / evaluation': 'init/eval'}.get(phase, phase)
                self.bars.update(self.active[row], total=total, completed=step,
                                 detail=f'{detail} {phase}'.strip())

        self.bars.update(self.overall, work=len(self.completed) + sum(self.fractions.values()))

    def drain(self, queue):
        if queue is not None:
            while True:
                try:
                    self.handle(queue.get_nowait())
                except Empty:
                    break

    def complete_batch(self, batch, seeds):
        self.handle(('finish', batch, seeds))

    def __exit__(self, exc_type, exc, tb):
        for task in self.active.values():
            self.bars.remove_task(task)
        self.active.clear()
        if exc_type is not None:
            self.bars.update(self.overall, detail='interrupted; incomplete')
        self.bars.stop()
