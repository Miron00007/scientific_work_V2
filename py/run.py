"""Команды проекта для экспериментов, проверок и тестов."""
import argparse
from pathlib import Path
import runpy
import sys


COMMANDS = {
    'studio': ('studio', 'Модели, обучение и торговля на локальной истории'),
    'export': ('checks.paired', 'Таблица выбранных серий на стандартных условиях (CSV)'),
    'study': ('study.benchmark', 'Сравнить архитектуры и собрать интерактивный отчёт'),
    'research': ('experiments.research', 'Сборка датасета и исторический подбор'),
    'payoff-study': ('experiments.payoff_study', 'Проверка прогноза чистой выплаты на 120 мин'),
    'payoff-check': ('checks.payoff_checks', 'Сверка событий, сделок и дневного результата эксперимента'),
    'compare': ('experiments.compare', 'Сравнение сохранённых исследований без обучения'),
    'prospective': ('prospective.cli', 'Регистрация, сбор и отчёт будущей проверки'),
    'prospective-coverage': ('checks.coverage', 'Сроки и запас покрытия будущей проверки'),
    'test-calendar': ('experiments.protocol', 'Календарь использованных периодов'),
    'check-inputs': ('checks.check_inputs', 'Сверка HDF5 с минутными TXT'),
    'test': ('unittest', 'Автоматические тесты Python'),
}


def main(argv=None):
    """Запускает команду с аргументами терминала."""
    help_text = '\n'.join(f'  {name:<16} {description}' for name, (_, description) in COMMANDS.items())
    parser = argparse.ArgumentParser(
        description='Запуск Python-команд торгового проекта.',
        epilog=help_text, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=COMMANDS, metavar='команда')
    parser.add_argument('args', nargs=argparse.REMAINDER, metavar='аргументы')
    options = parser.parse_args(argv)
    module, _ = COMMANDS[options.command]
    args = options.args
    if options.command == 'test':
        tests = Path(__file__).resolve().with_name('tests')
        args = ['discover', '-s', str(tests), *args]
    original = sys.argv
    try:
        sys.argv = [module, *args]
        runpy.run_module(module, run_name='__main__', alter_sys=True)
    finally:
        sys.argv = original


if __name__ == '__main__':
    main()
