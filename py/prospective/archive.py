"""Запускает зарегистрированный протокол из пакета исходников, сохранённого при регистрации."""
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from paths import ROOT


def run_archived(run, spec, action):
    """Проверяет хеши и запускает зафиксированную версию протокола."""
    source = run / 'source.zip'
    if sha256(source.read_bytes()).hexdigest() != spec['source_archive']:
        raise ValueError('Хеш архива исходников расходится с манифестом.')
    names = spec['code']
    if 'prospective/cli.py' in names:
        command = ['-m', 'prospective.cli']
    elif 'prospective.py' in names:
        command = ['prospective.py']
    else:
        raise ValueError('В архиве отсутствует команда запуска проспективного теста.')

    with TemporaryDirectory(prefix='bybit-source-') as folder:
        python_root = Path(folder) / 'py'
        try:
            with ZipFile(source) as bundle:
                entries = bundle.namelist()
                if len(entries) != len(names) or set(entries) != {f'py/{name}' for name in names}:
                    raise ValueError('Список файлов архива расходится с манифестом.')
                for name, digest in names.items():
                    path = PurePosixPath(name)
                    if (path.as_posix() != name or path.suffix != '.py'
                            or any(not re.fullmatch(r'[A-Za-z0-9_]+', part)
                                   for part in (*path.parts[:-1], path.stem))):
                        raise ValueError('Неожиданный путь к исходнику в архиве.')
                    content = bundle.read(f'py/{name}')
                    if sha256(content).hexdigest() != digest:
                        raise ValueError(f'Хеш архивного исходника изменился · {name}')
                    target = python_root.joinpath(*path.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
        except BadZipFile as err:
            raise ValueError('Архив исходников повреждён.') from err
        environment = dict(os.environ, TRADING_V2_ROOT=str(ROOT))
        return subprocess.run([sys.executable, *command, action, '--run', str(run.resolve())],
                              cwd=python_root, env=environment).returncode
