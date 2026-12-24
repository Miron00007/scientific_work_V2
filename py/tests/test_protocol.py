from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from experiments.protocol import Calendar, UsedWindow, WindowUsed, overlaps


class TestCalendar(unittest.TestCase):
    """Календарь использованных данных."""
    def test_same_dates_new_snapshot(self):
        """Смена снимка не освобождает даты."""
        with TemporaryDirectory() as directory:
            calendar = Calendar(Path(directory) / 'calendar.sqlite')
            calendar.observe([UsedWindow(10, 20, 'historical_test', 'archive/report.json',
                                         {'dataset_id': 'old'})])
            with self.assertRaisesRegex(WindowUsed, 'archive/report.json'):
                calendar.reserve(10, 20, 'new/run', {'dataset_id': 'new'})
            self.assertEqual(len(calendar.records()), 1)

    def test_partial_overlap_and_adjacent_windows(self):
        """Частичное пересечение и соседние окна."""
        self.assertTrue(overlaps(1, 11, [(10, 20)]))
        self.assertTrue(overlaps(19, 21, [(10, 20)]))
        self.assertFalse(overlaps(1, 10, [(10, 20)]))
        self.assertFalse(overlaps(20, 30, [(10, 20)]))

    def test_retry_uses_the_same_run_and_fingerprint(self):
        """Повтор с тем же идентификатором."""
        with TemporaryDirectory() as directory:
            calendar = Calendar(Path(directory) / 'calendar.sqlite')
            calendar.reserve(10, 20, 'runs/a', {'sha': 'abc'})
            calendar.reserve(10, 20, 'runs/a', {'sha': 'abc'})
            with self.assertRaises(WindowUsed):
                calendar.reserve(10, 20, 'runs/a', {'sha': 'def'})
            with self.assertRaises(WindowUsed):
                calendar.reserve(10, 20, 'runs/b', {'sha': 'abc'})
            calendar.complete('runs/a')
            self.assertEqual(calendar.records()[0]['state'], 'complete')

    def test_diagnostic_can_reuse_a_historical_period(self):
        """Повторный просмотр для диагностики."""
        with TemporaryDirectory() as directory:
            calendar = Calendar(Path(directory) / 'calendar.sqlite')
            calendar.observe([UsedWindow(10, 20, 'historical_test', 'archive/report.json', {})])
            calendar.reserve(18, 30, 'runs/diagnostic', {}, diagnostic=True)
            with self.assertRaises(WindowUsed):
                calendar.reserve(25, 30, 'runs/clean', {})
            calendar.reserve(30, 40, 'runs/adjacent', {})

    def test_concurrent_claims_cannot_reuse_one_window(self):
        """Конфликт параллельных резервов."""
        with TemporaryDirectory() as directory:
            calendar = Calendar(Path(directory) / 'calendar.sqlite')
            ready = Barrier(2)

            def claim(name):
                """Пробует зарезервировать окно."""
                ready.wait()
                try:
                    calendar.reserve(10, 20, name, {})
                except WindowUsed:
                    return False
                return True

            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(sorted(pool.map(claim, ['runs/1', 'runs/2'])), [False, True])

    def test_confirmation_does_not_start_training_on_used_dates(self):
        """Отказ до начала обучения на использованных датах."""
        import workflow as project
        from experiments import protocol

        with TemporaryDirectory() as directory:
            calendar = Calendar(Path(directory) / 'calendar.sqlite')
            calendar.observe([UsedWindow(10, 20, 'historical_test', 'archive/report.json', {})])
            row = dict(fold=4, va_beg=5, te_beg=10, te_end=20)
            candidate = dict(evaluation_inputs={'dataset_id': 'new'}, fold=4,
                             diagnostic=False, report_id='e' * 64)
            with patch.object(project, 'require_dataset', return_value=Path('fixture.h5')), \
                    patch.object(project, 'evaluation_inputs', return_value=candidate['evaluation_inputs']), \
                    patch.object(project.ds, 'load_splits', return_value=[row]), \
                    patch.object(protocol, 'project_calendar', return_value=calendar), \
                    patch.object(project, 'run_experiment') as experiment:
                root = Path(directory) / 'runs'
                with self.assertRaisesRegex(WindowUsed, 'archive/report.json'):
                    project.main(confirmation=candidate, output_root=root)
                experiment.assert_not_called()
                self.assertFalse(root.exists())
