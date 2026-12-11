#!/usr/bin/env python3
"""Run all offline regression suites from any working directory."""

from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main():
    suite = unittest.TestSuite()
    for folder in (PROJECT / 'tests', PROJECT / 'splotdb_blind_evidence_audit_v02' / 'tests'):
        suite.addTests(unittest.TestLoader().discover(str(folder)))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
