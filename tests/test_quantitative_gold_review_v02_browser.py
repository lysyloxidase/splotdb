import json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks'))
import summarize_quantitative_gold_review_v02 as s

CHROME=next((p for p in ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',shutil.which('google-chrome'),shutil.which('chromium')] if p and Path(p).exists()),None)
NODE=shutil.which('node')
HTML=ROOT/'tools/quantitative_gold_review_v02.html'; PACKET=ROOT/'data/quantitative_gold_review_v02.jsonl'

@unittest.skipUnless(CHROME and NODE and HTML.is_file() and PACKET.is_file(),'Chrome, node or the built v0.2 packet not available')
class BrowserTests(unittest.TestCase):
    def test_review_page_end_to_end(self):
        major=int(subprocess.run([NODE,'--version'],capture_output=True,text=True).stdout.strip().lstrip('v').split('.')[0])
        flags=['--experimental-websocket'] if major<22 else []
        d=tempfile.mkdtemp();self.addCleanup(shutil.rmtree,d,True)
        if True:
            out=subprocess.run([NODE,*flags,str(ROOT/'tests/js/gold_review_v02_e2e.mjs'),CHROME,str(HTML),d,'9341'],capture_output=True,text=True,timeout=120)
            line=[x for x in out.stdout.splitlines() if x.startswith('{')]
            self.assertTrue(line,out.stdout+out.stderr);r=json.loads(line[-1])
            for key in ('toolHiddenAfterNav','noStatsConfirmed','recallSecondLocked','duplicateRefused','earlyCompleteRefused','retracted','firstCompleted','secondUnlocked','skipped',
                        'reopenDeclined','sameVerdictNoop','precisionCompleted','badImportRefused','textUnchanged','keyboardMark','readOnly','readOnlyNoWrite'):
                self.assertTrue(r[key],key)
            # 'Łó' is deliberate non-ASCII test data (set by the e2e driver): the export filename must keep Unicode letters.
            self.assertEqual(r['errs'],[]);self.assertIn('Łó',r['filename'])
            report,joined,_=s.summarize(PACKET,[Path(d)/'export.csv'])
            rec=report['reviewers']['Łó']['recall']
            self.assertEqual(rec['papers_analysed'],1);self.assertEqual(len(rec['papers_skipped']),1)
            self.assertEqual(sum(1 for j in joined if j['retracted']),1)
            self.assertEqual(report['reviewers']['Łó']['calibration_completed'],0)
            self.assertIsNotNone(rec['by_group']['COUNT']['correct']['not_estimable'])
            pre=report['reviewers']['Łó']['precision']
            self.assertEqual(sum(v['judged'] for v in pre.values() if v['mode']=='SRS')+sum(v['judged'] for v in pre.values() if v['mode']=='CENSUS')>=r['precisionTargets'],True)
if __name__=='__main__':unittest.main()
