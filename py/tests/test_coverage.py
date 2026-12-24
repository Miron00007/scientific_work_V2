from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from checks.coverage import coverage_budget, journal_status


class CoverageTest(unittest.TestCase):
    """Полнота наблюдений."""
    def test_coverage_budget(self):
        """Бюджет пропусков."""
        before = coverage_budget(104976, 1049, 0, .99)
        after = coverage_budget(104976, 1050, 0, .99)
        self.assertEqual(before['remaining_allowance'], 0)
        self.assertTrue(before['possible'])
        self.assertFalse(after['possible'])
        self.assertLess(after['max_coverage'], .99)

    def test_live_slot_and_future_slots_are_separate_from_expired_errors(self):
        """Будущие слоты отделены от пропущенных."""
        with TemporaryDirectory() as folder:
            run = Path(folder)
            manifest = dict(begin=0, last_signal=900000,
                            rules=dict(step=300000, deadline=90000, min_coverage=.75))
            content = json.dumps(manifest).encode()
            (run / 'manifest.json').write_bytes(content)
            path = run / 'signals.sqlite'
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE protocol (id TEXT PRIMARY KEY)')
                db.execute('INSERT INTO protocol VALUES (?)', (sha256(content).hexdigest(),))
                db.execute('CREATE TABLE batches (close INTEGER PRIMARY KEY, payload TEXT)')
                db.executemany('INSERT INTO batches VALUES (?, ?)', [
                    (0, json.dumps(dict(close=0, ready=90000, errors={}))),
                    (300000, json.dumps(dict(close=300000, ready=310000, errors={'BTC': 'timeout'}))),
                    (600000, json.dumps(dict(close=600000, ready=621000, errors={}))),
                ])
            before = path.read_bytes()
            status = journal_status(run, 640000, lambda: dict(expected=4, observed=3, valid=2, errors=1))
            self.assertEqual((status['due'], status['future'], status['open']), (2, 1, 1))
            self.assertEqual(status['missed_due'], 1)
            self.assertEqual(status['valid_due'], 1)
            self.assertEqual(status['last_valid_ms'], 600000)
            self.assertEqual(status['errors_by_source'], {'BTC': 1})
            self.assertTrue(status['possible'])
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, 'статус'):
                journal_status(run, 640000, lambda: dict(expected=4, observed=3, valid=1, errors=2))

    def test_deadline_is_inclusive(self):
        """Предельный срок включён."""
        with TemporaryDirectory() as folder:
            run = Path(folder)
            content = b'{"begin":0,"last_signal":300000,"rules":{"step":300000,"deadline":90000,"min_coverage":1.0}}'
            (run / 'manifest.json').write_bytes(content)
            with closing(sqlite3.connect(run / 'signals.sqlite')) as db, db:
                db.execute('CREATE TABLE protocol (id TEXT PRIMARY KEY)')
                db.execute('INSERT INTO protocol VALUES (?)', (sha256(content).hexdigest(),))
                db.execute('CREATE TABLE batches (close INTEGER PRIMARY KEY, payload TEXT)')
            empty = lambda: dict(expected=2, observed=0, valid=0, errors=0)
            self.assertTrue(journal_status(run, 90000, empty)['possible'])
            self.assertFalse(journal_status(run, 90001, empty)['possible'])
