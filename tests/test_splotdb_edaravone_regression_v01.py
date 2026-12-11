import sys, tempfile, json, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_edaravone_regression_v01 as e

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.p=Path(self.d.name)/'papers.jsonl'
        self.p.write_text(json.dumps({'pmid':'1','title':'x','abstract':'RESULTS: p=.05'})+'\n')
    def tearDown(self):self.d.cleanup()
    def test_offline_missing(self):
        s=e.audit(self.p,Path(self.d.name)/'o');self.assertEqual(s['status_counts'],{'MISSING_IN_CORPUS':3})
        with self.assertRaises(FileExistsError):e.audit(self.p,Path(self.d.name)/'o')
    def test_live_failure_recorded(self):
        with patch.object(e,'query_local',side_effect=e.URLError('refused')):s=e.audit(self.p,Path(self.d.name)/'o',True)
        self.assertEqual(s['live_check_status'],'FAILED')
if __name__=='__main__':unittest.main()
