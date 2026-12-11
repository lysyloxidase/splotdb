"""Shared local file operations for research tools; no model dependencies."""

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def readonly_connection(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as connection:
        connection.execute('PRAGMA query_only = ON')
        yield connection


def sqlite_snapshot(source, target):
    """Copy a consistent SQLite snapshot, including WAL; refuse existing targets."""
    target = Path(target)
    with readonly_connection(source) as src:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also rejects aliases/hardlinks of the source.
        with target.open('xb'):
            pass
        try:
            with closing(sqlite3.connect(target)) as dst:
                src.backup(dst)
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def atomic_write_jsonl(path, rows, *, overwrite=True):
    """Publish complete JSONL only after serialization and fsync succeed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # Atomic publication without replacing a concurrently created file.
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
