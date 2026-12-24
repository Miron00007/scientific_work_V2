"""Общий экран прогресса для ноутбука и терминала. Полный журнал сохраняется на диске."""
from contextlib import contextmanager
from datetime import datetime
from html import escape
from math import isfinite
import shutil
import sys
from threading import Event, Thread
from time import monotonic

from tqdm.std import tqdm as text_bar

_active = None
PHASE_COLORS = {'data': '#5277a4', 'train': '#48775f', 'validation': '#985c68'}


def phase_color(label):
    """Выбирает цвет текущего этапа."""
    label = label.casefold()
    if any(word in label for word in ('валидац', 'проверка', 'тест', 'val ·')):
        return PHASE_COLORS['validation']
    if any(word in label for word in ('обучение', 'эпоха')):
        return PHASE_COLORS['train']
    return PHASE_COLORS['data']


def duration(seconds):
    """Форматирует длительность этапа."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:d}:{minutes:02d}:{seconds:02d}'


def in_kernel():
    """Определяет запуск в ядре Jupyter."""
    try:
        from IPython import get_ipython
        return getattr(get_ipython(), 'kernel', None) is not None
    except ImportError:
        return False


def net(e):
    """Форматирует чистый результат исполнения."""
    value = e['per_trade']
    return f'{value:+.3%}' if e['trades'] and value is not None and isfinite(value) else '—'


class Dashboard:
    """Показывает ход обучения и результаты по горизонтам."""
    def __init__(self, horizons, location=''):
        """Задаёт параметры и начальное состояние."""
        self.horizons = tuple(horizons)
        self.location = str(location)
        self.heading = 'Подготовка'
        self.task = ''
        self.fraction = None
        self.caption = 'Ожидание первой оценки'
        self.control = ''
        self.values = []
        self.comparisons = {}
        self.start = monotonic()
        self.updated = 0.
        self.handle = None
        self.lines = 0
        self.kernel = in_kernel()
        self.tty = sys.stdout.isatty() and not self.kernel

    def status(self, label):
        """Обновляет сообщение о текущем этапе."""
        self.heading = label
        self.progress('', None, force=True)

    def progress(self, label, fraction, force=False):
        """Обновляет индикатор выполнения этапа."""
        self.task, self.fraction = label, fraction
        if force or monotonic() - self.updated >= .45:
            self.render()

    def result(self, label, result, remember=False, refresh=True):
        """Отображает результат этапа на панели."""
        self.caption = label
        self.values = [(net(e), str(e['trades'])) for e in result['econ']]
        ref = result.get('direction_control', {}).get('score')
        self.control = (f"Сторона из val на тех же входах {ref:+.3%} · "
                        f"добавка модели {(result['score'] - ref)*100:+.3f} п.п."
                        if ref is not None else '')
        if remember:
            self.comparisons[label] = [f'{value} ({trades})' for value, trades in self.values]
        if refresh:
            self.render()

    def html(self, final=False):
        """Собирает HTML панели прогресса."""
        f = self.fraction
        if final and f is None:
            fill = 'width:0'
        elif f is None:
            fill = 'width:24%;animation:bybit-pulse 1.8s ease-in-out infinite alternate'
        else:
            fill = f'width:{100*f:.2f}%'
        accent = phase_color(self.task or self.heading)
        values = self.values or [('—', '—')] * len(self.horizons)
        cards = []
        for h, (value, trades) in zip(self.horizons, values):
            color = '#94c8ab' if value.startswith('+') else '#d8a2a3' if value.startswith(('-', '−')) else '#afb9c4'
            cards.append(f'<div class="bybit-metric"><span>{escape(str(h))} мин</span>'
                         f'<strong style="color:{color}">{escape(value)}</strong>'
                         f'<small>Сделок {escape(trades)}</small></div>')
        history = ''
        if final and self.comparisons:
            headings = ''.join(f'<th scope="col">{escape(str(h))} мин</th>' for h in self.horizons)
            rows = ''.join(f'<tr><th scope="row">{escape(label)}</th>' +
                           ''.join(f'<td>{escape(v)}</td>' for v in vals) + '</tr>'
                           for label, vals in self.comparisons.items())
            history = ('<details><summary>Сравнить результаты по горизонтам</summary>'
                       '<div class="bybit-scroll"><table><thead><tr><th scope="col">Выборка / модель</th>'
                       f'{headings}</tr></thead><tbody>{rows}</tbody></table></div></details>')
        progress_value = f' aria-valuenow="{100*f:.0f}"' if f is not None else ''
        elapsed = duration(monotonic() - self.start)
        return ('''<style>
                .bybit-panel{color-scheme:dark;box-sizing:border-box;max-width:880px;
                  background:#15181d;color:#d3d9e1;border:1px solid #2b333d;padding:16px 18px;
                  font:14px/1.45 system-ui,sans-serif}
                .bybit-panel .bybit-mono,.bybit-panel strong,.bybit-panel td{
                  font-family:"Cascadia Mono",Consolas,monospace;font-variant-numeric:tabular-nums}
                .bybit-panel header{color:#8e9cae;letter-spacing:.03em}
                .bybit-panel .bybit-stage{margin-top:6px;color:#e3e7ed;font-size:16px;font-weight:650}
                .bybit-panel .bybit-task{display:flex;justify-content:space-between;gap:12px;min-height:1.45em;
                  color:#aab5c2;overflow-wrap:anywhere}
                .bybit-panel .bybit-track{height:5px;background:#242a33;overflow:hidden;margin:6px 0 14px}
                .bybit-panel .bybit-fill{height:100%}
                .bybit-panel .bybit-values{display:grid;grid-template-columns:repeat(auto-fit,minmax(88px,1fr));
                  border-top:1px solid #2b333d;border-bottom:1px solid #2b333d;margin:6px 0 10px}
                .bybit-panel .bybit-metric{padding:9px 10px;display:grid;min-width:0}
                .bybit-panel .bybit-metric strong{font-size:1.14em;overflow-wrap:anywhere}
                .bybit-panel small{color:#aab5c2}
                .bybit-panel .bybit-path{display:block;margin-top:8px;overflow-wrap:anywhere}
                .bybit-panel details{margin-top:8px}
                .bybit-panel summary{cursor:pointer;color:#a6bad2}
                .bybit-panel .bybit-scroll{overflow:auto;max-height:22rem}
                .bybit-panel table{display:table;width:100%;margin:6px 0 0;background:#171c22;color:inherit}
                .bybit-panel tr{background:#171c22;color:inherit}
                .bybit-panel tr:nth-child(even){background:#1d232b}
                .bybit-panel th,.bybit-panel td{padding:4px 7px;text-align:right;white-space:nowrap}
                .bybit-panel th:first-child{text-align:left}
                @keyframes bybit-pulse{from{transform:translateX(0)}to{transform:translateX(315%)}}
                @media(prefers-reduced-motion:reduce){.bybit-panel .bybit-fill{animation:none!important}}
                </style><section class="bybit-panel" aria-label="Результаты исследования Bybit">
                <header class="bybit-mono">=== Bybit · V2 ===</header>'''
                f'<div class="bybit-stage">{escape(self.heading)}</div>'
                f'<div class="bybit-task"><span>{escape(self.task)}</span><time class="bybit-mono">{elapsed}</time></div>'
                f'<div class="bybit-track" role="progressbar" aria-label="Ход этапа"{progress_value}>'
                f'<div class="bybit-fill" style="background:{accent};{fill}"></div></div>'
                f'<div>{escape(self.caption)} · net на сделку</div>'
                f'<div class="bybit-values">{"".join(cards)}</div>'
                f'<small>{escape(self.control)}</small>{history}'
                f'<small class="bybit-path">{escape(self.location)}</small></section>')

    def render(self, final=False):
        """Формирует представление результатов."""
        self.updated = monotonic()
        if self.kernel:
            from IPython.display import HTML, display
            view = HTML(self.html(final))
            if self.handle is None:
                self.handle = display(view, display_id=True)
            else:
                self.handle.update(view)
        elif self.tty or final:
            width = max(1, shutil.get_terminal_size().columns - 1)
            values = self.values or [('—', '—')] * len(self.horizons)
            f = self.fraction
            if f is None:
                offset = int((monotonic() - self.start) * 2) % 16
                bar = '·' * offset + '━━' + '·' * (16 - offset)
            else:
                n = round(18 * f)
                bar = '━' * n + '·' * (18 - n)
            lines = [f'=== {self.heading} ===', f'{bar}  {self.task} · {duration(monotonic()-self.start)}',
                     self.caption + ' · net на сделку']
            lines += [f'{h:>4} мин   {v:>9}    сделок {n}' for h, (v, n) in zip(self.horizons, values)]
            lines.append(self.control)
            if self.location:
                lines.append(self.location)
            if self.tty:
                # Перерисовываем те же строки и обрезаем их по ширине терминала.
                if self.lines:
                    sys.stdout.write(f'\r\033[{self.lines-1}A')
                view = ['\033[2K' + line[:width] for line in lines]
                color = phase_color(self.task or self.heading)
                rgb = ';'.join(str(int(color[i:i+2], 16)) for i in (1, 3, 5))
                view[1] = f'\033[38;2;{rgb}m' + view[1] + '\033[0m'
                sys.stdout.write('\n'.join(view) + ('\n' if final else ''))
                sys.stdout.flush()
                self.lines = len(lines)
            else:
                print('\n'.join(lines))


@contextmanager
def live(horizons, location=''):
    """Управляет жизненным циклом панели обучения."""
    global _active
    previous = _active
    panel = Dashboard(horizons, location)
    _active = panel
    if panel.tty and sys.platform == 'win32':
        import colorama
        colorama.just_fix_windows_console()
    try:
        yield panel
    finally:
        _active = previous
        if sys.exc_info()[0] is None and panel.fraction is None:
            panel.fraction = 1.
        panel.render(final=True)


def note(message):
    """Показывает сообщение без нарушения строки прогресса."""
    if _active is None:
        print(message, flush=True)
    else:
        _active.progress(str(message).strip(), None, force=True)


def progress(items, desc, unit=''):
    """Обновляет индикатор выполнения этапа."""
    if _active is None:
        return text_bar(items, desc=desc, unit=unit, disable=not sys.stderr.isatty(),
                        leave=False, colour=phase_color(desc))
    return PanelProgress(_active, items, desc, unit)


class PanelProgress:
    """Связывает перебор элементов с панелью прогресса."""
    def __init__(self, panel, items, label, unit):
        """Задаёт параметры и начальное состояние."""
        self.panel, self.items, self.label, self.unit = panel, items, label, unit
        self.detail = ''

    def set_postfix_str(self, text):
        """Задаёт подпись текущего элемента."""
        self.detail = text

    def __iter__(self):
        """Перебирает элементы и обновляет прогресс."""
        total = len(self.items)
        for i, item in enumerate(self.items):
            if i == 0 or monotonic() - self.panel.updated >= .45:
                self.panel.progress(f'{self.label} · {i}/{total} {self.unit} {self.detail}',
                                    i / total, force=True)
            yield item
        self.panel.progress(f'{self.label} · {total}/{total} {self.unit}', 1., force=True)


@contextmanager
def waiting(label, interval=1.5):
    """Показывает время ожидания длительной операции."""
    panel = _active
    if panel is None:
        yield
        return
    panel.progress(label, None, force=True)
    stop = Event()
    def tick():
        """Периодически обновляет время ожидания."""
        while not stop.wait(interval):
            panel.progress(label, None)
    # Ноутбук анимирует полосу в браузере без фоновых сообщений IOPub.
    worker = Thread(target=tick, daemon=True) if panel.tty else None
    if worker:
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker:
            worker.join()


def table(headers, rows):
    """Формирует таблицу Markdown."""
    grid = [list(map(str, row)) for row in [headers, *rows]]
    widths = [max(map(len, col)) for col in zip(*grid)]
    lines = ['| ' + ' | '.join(cell.ljust(w) for cell, w in zip(row, widths)) + ' |'
             for row in grid]
    lines.insert(1, '| ' + ' | '.join('-' * max(w, 3) for w in widths) + ' |')
    return '\n'.join(lines)


def show(markdown):
    """Выводит разметку в консоль или ноутбук."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if getattr(shell, 'kernel', None) is not None:
            from IPython.display import Markdown, display
            display(Markdown(markdown))
            return
    except ImportError:
        pass
    print(markdown, flush=True)


class RunReport:
    """Ведёт текстовый отчёт одного запуска."""
    def __init__(self, directory):
        """Задаёт параметры и начальное состояние."""
        self.path = directory / 'report.md'
        self.start = monotonic()

    def write(self, content):
        """Дописывает раздел отчёта."""
        with self.path.open('a', encoding='utf8') as stream:
            stream.write(content + '\n\n')
        if _active is None:
            show(content)

    def status(self, message):
        """Обновляет сообщение о текущем этапе."""
        stamp = datetime.now().strftime('%H:%M:%S')
        if _active:
            _active.status(message)
        line = f'{stamp} · +{duration(monotonic() - self.start)} · {message}'
        self.write(line)
        if _active and not (_active.tty or _active.kernel):
            print(line, flush=True)
