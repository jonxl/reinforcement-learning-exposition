"""Parent-owned progress bars and small, throttled worker notifications."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from io import TextIOBase
from math import ceil
from queue import Empty
from threading import RLock
import time

from rich.console import Console, Group
from rich.live import Live
from rich.progress import Progress, TextColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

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
        cached = task.fields.get('cached', 0.)
        work = task.fields.get('work', 0.) - cached
        if task.finished:
            return Text('0:00:00')
        if work <= 0 or task.elapsed is None:
            return Text('-:--:--')
        seconds = ceil(task.elapsed * max(0., task.total-cached-work) / work)
        return Text(str(timedelta(seconds=seconds)))


class RunProgress:
    """Only the parent renders. Completed seed rows disappear immediately."""
    def __init__(self, label, total, console=None):
        self.label, self.total = label, total
        self.cached = 0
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

    def restore_batch(self, batch, seeds):
        before = len(self.completed)
        self.complete_batch(batch, seeds)
        self.cached += len(self.completed) - before
        self.bars.update(self.overall, cached=self.cached)

    def complete_batch(self, batch, seeds):
        self.handle(('finish', batch, seeds))

    def __exit__(self, exc_type, exc, tb):
        for task in self.active.values():
            self.bars.remove_task(task)
        self.active.clear()
        if exc_type is not None:
            self.bars.update(self.overall, detail='interrupted; incomplete')
        self.bars.stop()


class ComparisonProgress:
    """One table for all problems; saved counts advance only after disk writes."""
    def __init__(self, jobs, workers_per_gpu=2, cpu_workers=4, console=None):
        self.console = console or Console(stderr=True)
        self.lock = RLock()
        self.rows = {}
        self.running = {}
        self.waiting_reasons = {}
        self.resource_lines = []
        self.workers_per_gpu, self.cpu_workers = workers_per_gpu, cpu_workers
        self.interrupted = False
        self.live = None
        for job in jobs:
            problem = job['out_dir'].parent.name
            algo = job['algo_name']
            self.rows[f'{problem}: {algo}'] = dict(problem=problem, algo=algo,
                total=job['n_seeds'], saved=0, checked=False)

    def restored(self, label, count):
        with self.lock:
            row = self.rows[label]
            row.update(saved=count, checked=True)

    def resource_status(self, lines):
        with self.lock:
            self.resource_lines = list(lines)

    def waiting(self, label, reason):
        with self.lock:
            self.waiting_reasons[label] = reason

    def started(self, token, activity):
        with self.lock:
            self.waiting_reasons.pop(activity[0],None)
            self.running[token] = (*activity, time.monotonic())

    def finished(self, token):
        with self.lock:
            self.running.pop(token, None)

    snapshot = False  # inspect: counts read from disk by another process; nothing here runs or queues

    def render(self):
        with self.lock:
            algorithms = list(dict.fromkeys(row['algo'] for row in self.rows.values()))
            problems = list(dict.fromkeys(row['problem'] for row in self.rows.values()))
            structured = [algo for algo in algorithms if algo.endswith('-lg')]
            algorithms = [algo for algo in algorithms if algo not in structured]
            title = 'Comparison paused — completed batches are saved' if self.interrupted else 'Comparison progress'
            caption = ('Saved/total per algorithm, read from disk. Batches still training are not counted '
                       'until they finish; see the run\'s log for live status.' if self.snapshot else
                       f'Saved/total per algorithm. Running N = N active seeds, not yet saved. '
                       f'Maxima: {self.workers_per_gpu} GPU batches/device; {self.cpu_workers} CPU batches. '
                       f'RAM/GPU wait = insufficient memory after reserves.')
            table = Table(title='Saved seeds' if self.snapshot else title, caption=caption)
            table.add_column('Problem', no_wrap=True)
            names = {'monte_carlo':'MC', 'td-mpc2-lg':'MPC2-LG', 'td-mpc2-nn':'MPC2-NN'}
            for algo in algorithms:
                table.add_column(names.get(algo,algo.upper()), justify='center')
            for problem in problems:
                cells = []
                for algo in algorithms:
                    label = f'{problem}: {algo}'
                    row = self.rows.get(label)
                    if row is None:
                        cells.append(Text('—',style='dim'))
                        continue
                    active = [a for a in self.running.values() if a[0] == label]
                    if not row['checked']:
                        detail, style = 'checking', 'dim'
                    elif row['saved'] == row['total']:
                        detail, style = 'done', 'green'
                    elif self.snapshot:
                        detail, style = ('partly saved', '#7aa2c8') if row['saved'] else ('not started', '#8b949e')
                    elif self.interrupted:
                        detail, style = 'paused', 'yellow'
                    elif active:
                        count = sum(a[1] for a in active)
                        detail, style = f'running {count}', '#7aa2c8'
                    else:
                        reason = self.waiting_reasons.get(label)
                        detail = {'waiting for RAM':'RAM wait', 'waiting for GPU memory':'GPU wait',
                                  'waiting for memory information':'memory check'}.get(reason.split(':', 1)[0] if reason else None,'queued')
                        style = '#8b949e'
                    count = f"{row['saved']}/{row['total']}" if row['checked'] else '—'
                    separator = '\n' if detail.startswith('running ') else ' '
                    cells.append(Text(f'{count}{separator}{detail}', style=style))
                table.add_row(problem, *cells)
            notes = []
            for row in self.rows.values():
                if row['algo'] in structured:
                    label = f"{row['problem']}: {row['algo']}"
                    active = sum(a[1] for a in self.running.values() if a[0] == label)
                    state = ('checking' if not row['checked'] else 'saved' if row['saved'] == row['total']
                             else ('partly saved' if row['saved'] else 'not started') if self.snapshot
                             else 'paused' if self.interrupted else f'running {active}' if active else 'queued')
                    notes.append(f"{row['algo']} {row['saved']}/{row['total']} {state}")
            return Group(Text('LQR structured: ' + '; '.join(notes)) if notes else Text(''), table,
                         Text('\n'.join(self.resource_lines), style='#8b949e'),
                         Text('\n'.join(dict.fromkeys(self.waiting_reasons.values())), style='#8b949e'))

    def __enter__(self):
        if self.console.is_terminal:
            self.live = Live(get_renderable=self.render, console=self.console, refresh_per_second=2, vertical_overflow='visible')
            self.live.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.interrupted = kind is not None
        if self.live is not None:
            self.live.stop()
        else:
            self.console.print(self.render())
