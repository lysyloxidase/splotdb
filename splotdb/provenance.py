"""Record environment and input identities without importing ML libraries."""

from importlib import metadata
import platform
import sqlite3

from .storage import file_sha256


def experiment_manifest(inputs, *, settings=None, models=None):
    versions = {}
    for package in ('splotdb-local', 'numpy', 'torch', 'transformers',
                    'sentence-transformers', 'chromadb', 'qdrant-client'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'sqlite': sqlite3.sqlite_version, 'packages': versions,
        'inputs_sha256': {str(path): file_sha256(path) for path in inputs},
        'settings': settings or {}, 'models': models or {},
    }
