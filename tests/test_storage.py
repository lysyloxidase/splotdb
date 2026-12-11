import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from splotdb.storage import atomic_write_jsonl, readonly_connection, sqlite_snapshot


class StorageTests(unittest.TestCase):
    def test_failed_serialization_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'records.jsonl'
            path.write_bytes(b'original\n')
            with self.assertRaises(ValueError):
                atomic_write_jsonl(path, [{'ok': True}, {'bad': float('nan')}])
            self.assertEqual(path.read_bytes(), b'original\n')
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_exclusive_publication_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'records.jsonl'
            atomic_write_jsonl(path, [{'value': 'first'}], overwrite=False)
            with self.assertRaises(FileExistsError):
                atomic_write_jsonl(path, [{'value': 'second'}], overwrite=False)
            self.assertEqual(json.loads(path.read_text()), {'value': 'first'})
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_snapshot_includes_uncheckpointed_wal_and_never_replaces_source(self):
        with tempfile.TemporaryDirectory() as td:
            source, target = Path(td)/'source?#.db', Path(td)/'copy.db'
            connection = sqlite3.connect(source)
            try:
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('PRAGMA wal_autocheckpoint=0')
                connection.execute('CREATE TABLE data (value TEXT)')
                connection.execute("INSERT INTO data VALUES ('in WAL')")
                connection.commit()
                before = source.read_bytes()
                sqlite_snapshot(source, target)
                with readonly_connection(target) as copy:
                    self.assertEqual(copy.execute('SELECT value FROM data').fetchone()[0], 'in WAL')
                    with self.assertRaises(sqlite3.OperationalError):
                        copy.execute("DELETE FROM data")
                self.assertEqual(source.read_bytes(), before)
                for existing in (source, target):
                    with self.assertRaises(FileExistsError):
                        sqlite_snapshot(source, existing)
            finally:
                connection.close()

    def test_missing_source_does_not_create_database(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                sqlite_snapshot(Path(td)/'missing.db', Path(td)/'copy.db')
            self.assertEqual(list(Path(td).iterdir()), [])
