import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import run
from prospective import archive


class LayoutTest(unittest.TestCase):
    """Команды и структура исходников."""
    def test_runner_forwards_options_to_the_task(self):
        """Передача аргументов задачи."""
        argv = sys.argv

        def task(module, **options):
            """Проверяет вызов модуля."""
            self.assertEqual(module, 'experiments.research')
            self.assertEqual(sys.argv[1:], ['--help'])
            self.assertEqual(options, {'run_name': '__main__', 'alter_sys': True})

        with patch.object(run.runpy, 'run_module', side_effect=task) as dispatched:
            run.main(['research', '--help'])
        dispatched.assert_called_once()
        self.assertIs(sys.argv, argv)

    def test_archived_launcher_supports_both_source_layouts(self):
        """Совместимость форматов архивного запуска."""
        content = b'# archived entry point\n'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for entry, command in (('prospective.py', ['prospective.py']),
                                   ('prospective/cli.py', ['-m', 'prospective.cli'])):
                with self.subTest(entry=entry):
                    source = root / 'source.zip'
                    with ZipFile(source, 'w') as bundle:
                        bundle.writestr(f'py/{entry}', content)
                    spec = dict(code={entry: sha256(content).hexdigest()},
                                source_archive=sha256(source.read_bytes()).hexdigest())

                    def launch(argv, *, cwd, env):
                        """Подменяет запуск архива."""
                        self.assertEqual(argv, [sys.executable, *command, 'status', '--run', str(root)])
                        self.assertEqual((cwd / entry).read_bytes(), content)
                        self.assertEqual(env['TRADING_V2_ROOT'], str(archive.ROOT))
                        return SimpleNamespace(returncode=0)

                    with patch.object(archive.subprocess, 'run', side_effect=launch) as child:
                        self.assertEqual(archive.run_archived(root, spec, 'status'), 0)
                    child.assert_called_once()
                    with patch.object(archive.subprocess, 'run') as child:
                        spec['code'][entry] = 'invalid'
                        with self.assertRaisesRegex(ValueError, 'Хеш архивного исходника'):
                            archive.run_archived(root, spec, 'status')
                    child.assert_not_called()


if __name__ == '__main__':
    unittest.main()
