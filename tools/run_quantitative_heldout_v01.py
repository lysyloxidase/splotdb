#!/usr/bin/env python3
"""Offline held-out evaluation chain for Quantitative Evidence v0.3 (no network).

1. Verify the held-out snapshot (manifest hashes, development-corpus hash, PMID disjointness).
2. Refuse unless the extractor code is the frozen v0.3 development build.
3. Run the extractor on the held-out papers.
4. Build an out-of-sample gold-review packet (in_sample = NONE).
5. Label-free diagnostics: share of statistical cues the rules rejected (dev vs held-out), and per-paper mention
   rates directly standardised to the development composition. Neither is a precision/recall estimate; only the
   manual gold review measures overfitting.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import build_quantitative_gold_review_v02 as builder
import splotdb_quantitative_evidence_v03 as extractor

VERSION='v0.1'
GROUP={**builder.GROUP}
CUE_GROUP={'P_VALUE':'P_VALUE','INTERVAL':'INTERVAL','EFFECT_ESTIMATE':'EFFECT','ASSOCIATION_ESTIMATE':'ASSOCIATION'}
# Rejections that mean "a statistical cue was present but no rule accepted it" (not identifier/year/overlap bookkeeping).
CUE_REASONS=('UNPARSED_','THRESHOLD_COMPARISON','P_EXPONENT_SUPERSCRIPT_LOST','NO_ADJACENT_INTERVAL_SE_OR_P','PARENTHESISED_VALUE_WITHOUT_UNIT',
             'CI_LABEL_NOT_ESTIMATE','RATIO_WITH_UNIT_OR_NONPOSITIVE','P_COLON_WITHOUT_VALUE_WORD','P_OUT_OF_RANGE','ASSOCIATION_OUT_OF_RANGE')

def sha(b):return hashlib.sha256(b).hexdigest()
def jsonl(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]

def wilson(k,n,z=1.96):
    if not n:return None
    p=k/n;d=1+z*z/n;c=p+z*z/(2*n);h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [round((c-h)/d,4),round((c+h)/d,4)]

def verify_snapshot(heldout_dir,dev_path,expected_dev_sha):
    m=json.loads((heldout_dir/'manifest.json').read_text(encoding='utf-8'))
    papers=heldout_dir/'papers.jsonl'
    if sha(papers.read_bytes())!=m['papers_sha256']:raise ValueError('Held-out papers.jsonl does not match its manifest')
    if (heldout_dir/'pool.jsonl').exists() and sha((heldout_dir/'pool.jsonl').read_bytes())!=m.get('pool_sha256'):raise ValueError('pool.jsonl does not match its manifest')
    dev_sha=sha(Path(dev_path).read_bytes())
    if not (dev_sha==m['development_corpus_sha256']==expected_dev_sha):raise ValueError('Held-out set was not drawn against the frozen development corpus')
    dev={str(r['pmid']) for r in jsonl(dev_path)};held={str(r['pmid']) for r in jsonl(papers)}
    if dev&held:raise ValueError(f'{len(dev&held)} held-out PMIDs are in the development corpus')
    return m

def verify_extractor():
    tools=Path(extractor.__file__).resolve().parent
    actual={'sha256':sha(Path(extractor.__file__).read_bytes()),'dependencies':{d:sha((tools/d).read_bytes()) for d in builder.FROZEN_EXTRACTOR['dependencies']}}
    if actual!=builder.FROZEN_EXTRACTOR:raise ValueError('Extractor code differs from the frozen v0.3 development build; refusing a held-out run')
    return actual

def paper_cells(papers,queries):
    """Composition cell per paper: query index x year band x structured abstract."""
    qi={q:i for i,q in enumerate(queries)}
    def cell(p):
        y=p.get('publication_year');band='unknown' if not y else '<2019' if y<2019 else '>=2019'
        structured=any((s.get('label') or '').strip() for s in p.get('abstract_sections') or [])
        return f"q{qi.get(p.get('search_query'),'?')}|{band}|{'structured' if structured else 'unstructured'}"
    return {str(p['pmid']):cell(p) for p in papers}

def diagnostics(name,papers,mentions,rejected,cells):
    acc=Counter();rej=Counter();per=defaultdict(Counter)
    for r in mentions:
        g=GROUP[r['kind']];acc[g]+=1;per[r['pmid']][g]+=1
    for r in rejected:
        g=CUE_GROUP.get(r['kind_candidate'],GROUP.get(r['kind_candidate']))
        if g and r['reject_reason'].startswith(CUE_REASONS):rej[g]+=1
    cue={g:{'accepted':acc[g],'rejected_cues':rej[g],'rejected_share':round(rej[g]/(acc[g]+rej[g]),4) if acc[g]+rej[g] else None,
            'wilson95_naive':wilson(rej[g],acc[g]+rej[g])} for g in builder.GROUP.values() if g!='COUNT'}
    by_cell=defaultdict(lambda:{'papers':0,**{g:0 for g in set(GROUP.values())}})
    for p in papers:
        c=by_cell[cells[str(p['pmid'])]];c['papers']+=1
        for g,n in per[str(p['pmid'])].items():c[g]+=n
    return {'corpus':name,'papers':len(papers),'cue_rejection':cue,'cells':dict(by_cell)}

def standardised(dev_cells,held_cells):
    """Held-out per-paper rates re-weighted to the development cell mix (cells absent from held-out are reported)."""
    total=sum(c['papers'] for c in dev_cells.values());out={};missing=[k for k in dev_cells if k not in held_cells or not held_cells[k]['papers']]
    for g in sorted(set(GROUP.values())):
        dev_rate=sum(c[g] for c in dev_cells.values())/total
        covered=[k for k in dev_cells if k not in missing]; w=sum(dev_cells[k]['papers'] for k in covered)
        held=sum(dev_cells[k]['papers']/w*held_cells[k][g]/held_cells[k]['papers'] for k in covered) if w else None
        dev_cov=sum(dev_cells[k][g] for k in covered)/w if w else None
        out[g]={'dev_per_paper':round(dev_rate,3),'dev_per_paper_covered_cells':None if dev_cov is None else round(dev_cov,3),
                'heldout_per_paper_standardised':None if held is None else round(held,3)}
    return {'rates':out,'dev_cells_missing_in_heldout':missing,'dev_papers_in_missing_cells':sum(dev_cells[k]['papers'] for k in missing)}

def run(heldout_dir,dev_path,dev_run,out_dir,packet,html,expected_dev_sha=builder.DEV_CORPUS_SHA256,quotas=None,created_utc=None):
    for p in (out_dir,packet,html):
        if Path(p).exists():raise FileExistsError(p)
    manifest=verify_snapshot(heldout_dir,dev_path,expected_dev_sha)
    frozen=verify_extractor()
    papers_path=heldout_dir/'papers.jsonl';ext_dir=out_dir/'extraction'
    summary=extractor.audit(papers_path,ext_dir,created_utc=created_utc)
    info=builder.build(papers_path,ext_dir/'numeric_mentions.jsonl',ext_dir/'summary.json',packet,html,allow_shortfall=True,**(quotas or {}))
    dev_papers=jsonl(dev_path);held_papers=jsonl(papers_path);queries=list(dict.fromkeys(p['search_query'] for p in dev_papers))
    dev_cells=paper_cells(dev_papers,queries);held_cells=paper_cells(held_papers,queries)
    dev_d=diagnostics('development',dev_papers,jsonl(Path(dev_run)/'numeric_mentions.jsonl'),jsonl(Path(dev_run)/'rejected_candidates.jsonl'),dev_cells)
    held_m=jsonl(ext_dir/'numeric_mentions.jsonl');held_r=jsonl(ext_dir/'rejected_candidates.jsonl')
    held_d=diagnostics('heldout',held_papers,held_m,held_r,held_cells)
    clean={str(p['pmid']) for p in held_papers if not p.get('heldout',{}).get('leakage_flags')}
    held_clean=diagnostics('heldout_without_leakage_flags',[p for p in held_papers if str(p['pmid']) in clean],
                           [r for r in held_m if r['pmid'] in clean],[r for r in held_r if r['pmid'] in clean],held_cells)
    report={'version':VERSION,'runner_sha256':sha(Path(__file__).read_bytes()),'created_utc':created_utc or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'heldout_manifest':{k:manifest[k] for k in ('retrieved_at_utc','papers','papers_sha256','development_corpus_sha256','estimand','leakage_flagged_papers')},
            'extractor':frozen,'extraction_summary_sha256':sha((ext_dir/'summary.json').read_bytes()),'mentions_by_kind':summary['mentions_by_kind'],
            'packet':info,
            'diagnostics':{'cue_rejection':{'development':dev_d['cue_rejection'],'heldout':held_d['cue_rejection'],'heldout_without_leakage_flags':held_clean['cue_rejection']},
                           'composition':{'development':dev_d['cells'],'heldout':held_d['cells']},
                           'standardised_mention_rates':standardised(dev_d['cells'],held_d['cells'])},
            'interpretation':['cue_rejection: a clearly higher rejected_share on held-out than on development suggests rules fitted to development wording; it is a screening signal, not precision or recall.',
                              'standardised_mention_rates describe composition-adjusted extraction volume, not correctness; a lower rate can mean fewer statistics or lower recall.',
                              'Only the manual gold review of the held-out packet measures precision and recall out of sample.']}
    (out_dir/'heldout_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--heldout-dir',type=Path,default=Path('data/pubmed_heldout_v01'))
    p.add_argument('--dev-corpus',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--dev-run',type=Path,default=Path('runs/pubmed_quantitative_tool_v03'))
    p.add_argument('--output',type=Path,default=Path('runs/pubmed_heldout_eval_v01'))
    p.add_argument('--packet',type=Path,default=Path('data/quantitative_gold_review_v02_heldout.jsonl'))
    p.add_argument('--html',type=Path,default=Path('tools/quantitative_gold_review_v02_heldout.html'))
    a=p.parse_args(argv)
    r=run(a.heldout_dir,a.dev_corpus,a.dev_run,a.output,a.packet,a.html)
    print(json.dumps({'packet':r['packet'],'cue_rejection':r['diagnostics']['cue_rejection'],'standardised':r['diagnostics']['standardised_mention_rates']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
