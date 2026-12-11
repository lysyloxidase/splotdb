#!/usr/bin/env python3
"""Build the v0.2 gold-review packet for Quantitative Evidence v0.3: calibration, weighted recall sample, precision census/sample."""
from __future__ import annotations
import argparse, hashlib, html as htmllib, json, os, re, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections, infer_design

VERSION='v0.2'
TOOLS=Path(__file__).resolve().parent
TEMPLATE=TOOLS/'quantitative_gold_review_v02.template.html'
PLACEHOLDER='__PACKET_JSON__'; CODEBOOK_PLACEHOLDER='__CODEBOOK_HTML__'
CODEBOOK=TOOLS/'quantitative_gold_codebook_v02.md'
SEED='splotdb-quant-gold-v02'
# The corpus the v0.3 rules were developed on. In-sample status is decided by PMID overlap with it, not by file hash.
DEV_CORPUS_SHA256='75e6eb35e061d379dcf180073604a3155654d3fe87df77d7b063b578bde39496'
DEV_CORPUS=TOOLS.parent/'data'/'pubmed_pilot'/'papers.jsonl'
# Frozen extractor: the code and dependencies of the development run (runs/pubmed_quantitative_tool_v03).
FROZEN_EXTRACTOR={'sha256':'460b4aca0b6631a6ccd7fd3db3f0789f124a9119cb4e0ce4b72891707c4fe5f8',
                  'dependencies':{'splotdb_clinical_evidence_v01.py':'8ffdb82e2a358c7eaf1726b7bcdc98abadb1c676feb7d164c67f2f5c0e978d08',
                                  'splotdb_clinical_evidence_v02.py':'9982a9406847f06ee6206bb8ea1cb02a30398977d1e31554cfb238f07d85a0f3'}}
CLINICAL={'RANDOMIZED_CONTROLLED_TRIAL','CLINICAL_TRIAL','OBSERVATIONAL_STUDY','POST_HOC_OR_SECONDARY_ANALYSIS'}
RARE_KINDS={'EFFECT_ESTIMATE','ASSOCIATION_ESTIMATE','CONFIDENCE_INTERVAL','CREDIBLE_INTERVAL'}
GROUP={'P_VALUE':'P_VALUE','CONFIDENCE_INTERVAL':'INTERVAL','CREDIBLE_INTERVAL':'INTERVAL','EFFECT_ESTIMATE':'EFFECT',
       'ASSOCIATION_ESTIMATE':'ASSOCIATION','SAMPLE_SIZE_MENTION':'COUNT','ANIMAL_COUNT':'COUNT','NON_PARTICIPANT_COUNT':'COUNT'}
# Recall strata: design x "extractor found a rare kind". Oversampling flagged papers is unbiased once HT weights N_h/n_h are applied.
# Quotas balance HT weights (N_h/n_h ~ 7-22): high-weight strata with 3-4 papers dominated the variance in simulation.
RECALL_QUOTAS={'FLAGGED':5,'CLINICAL_UNFLAGGED':6,'UNKNOWN_UNFLAGGED':5,'OTHER_UNFLAGGED':6}
CALIBRATION_PAPERS=2
SRS_QUOTAS={'P_VALUE':40,'COUNT':40}  # mention-level simple random samples; rare kinds are judged as a census

def sha(b):return hashlib.sha256(b).hexdigest()
def rank(key):return sha(f'{SEED}:{key}'.encode())
def canonical(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def recall_stratum(design,rows):
    if any(r['kind'] in RARE_KINDS for r in rows):return 'FLAGGED'
    return 'CLINICAL_UNFLAGGED' if design in CLINICAL else 'UNKNOWN_UNFLAGGED' if design=='UNKNOWN' else 'OTHER_UNFLAGGED'

def interleave(recall,quotas):
    """Systematic stratified order: the j-th paper of stratum h sits at (j+0.5)/n_h, so every prefix of k papers
    holds about k*n_h/n of each stratum (all strata by k=4, two each by k=8 with the default quotas)."""
    pos=[];seen=Counter()
    for name,pmid in recall:
        n_h=sum(1 for s,_ in recall if s==name);pos.append(((seen[name]+0.5)/n_h,rank('order:'+pmid),name,pmid));seen[name]+=1
    return [(name,pmid) for _,_,name,pmid in sorted(pos)]

def design_packet(papers,mentions,recall_quotas=RECALL_QUOTAS,calibration=CALIBRATION_PAPERS,srs_quotas=SRS_QUOTAS):
    """Pure sampling step (no I/O): returns items and the design description."""
    info={str(p['pmid']):(p,infer_design(p)['design']) for p in papers}
    strata=defaultdict(list)
    for pmid,(p,design) in info.items():strata[recall_stratum(design,mentions[pmid])].append(pmid)
    recall=[]
    for name,quota in recall_quotas.items():
        for pmid in sorted(strata[name],key=rank)[:quota]:recall.append((name,pmid))
    taken={pmid for _,pmid in recall}
    # Calibration: clinical papers with p-values but no rare kinds, outside the recall sample; practice only.
    calib=[pmid for pmid in sorted(strata['CLINICAL_UNFLAGGED'],key=lambda x:rank('calibration:'+x))
           if pmid not in taken and any(r['kind']=='P_VALUE' for r in mentions[pmid])][:calibration]
    excluded=taken|set(calib)
    rest=[r for pmid in sorted(info) if pmid not in excluded for r in mentions[pmid]]
    targets=defaultdict(list); precision_design={}
    rare=[r for r in rest if r['kind'] in RARE_KINDS]
    for g in ('EFFECT','ASSOCIATION','INTERVAL'):
        pool=[r for r in rare if GROUP[r['kind']]==g]
        precision_design[g]={'mode':'CENSUS','N_outside_recall':len(pool),'n':len(pool)}
        for r in pool:targets[r['pmid']].append(r['mention_id'])
    for g,quota in srs_quotas.items():
        pool=sorted((r for r in rest if GROUP[r['kind']]==g),key=lambda r:rank('mention:'+r['mention_id']))
        # A pool no larger than the quota is judged completely: label it a census so recall-paper verdicts count too.
        precision_design[g]={'mode':'SRS' if len(pool)>quota else 'CENSUS','N_outside_recall':len(pool),'n':min(quota,len(pool))}
        for r in pool[:quota]:targets[r['pmid']].append(r['mention_id'])
    def item(task,pmid,stratum=None,target_ids=None):
        p,design=info[pmid]; rows=mentions[pmid]
        parts=[(label or 'UNSTRUCTURED',text) for label,text in sections(p)]
        for r in rows:
            text=parts[r['section_index']][1]
            if text[r['start_in_normalized_section']:r['end_in_normalized_section']]!=r['raw'] or sha(text.encode())!=r['section_sha256']:
                raise ValueError('Mention does not match source: '+r['mention_id'])
        shown=[r for r in rows if target_ids is None or r['mention_id'] in target_ids]
        return {'task':task,'pmid':pmid,'title':p.get('title') or '','stratum':stratum,'design_v02':design,
                'sections':[{'index':i,'label':label,'text':text,'sha256':sha(text.encode())} for i,(label,text) in enumerate(parts)],
                'extractions':[{k:r[k] for k in ('mention_id','kind','section_index','start_in_normalized_section','end_in_normalized_section','raw','parsed','count_role_hint','flags','notes')} for r in shown]}
    shortfalls=[f'{name}: N={len(strata[name])} < quota {q}' for name,q in recall_quotas.items() if len(strata[name])<q]
    if len(calib)<calibration:shortfalls.append(f'calibration: {len(calib)} eligible < {calibration}')
    items=[item('CALIBRATION',pmid) for pmid in calib]
    items+=[item('RECALL',pmid,name) for name,pmid in interleave(recall,recall_quotas)]
    items+=[item('PRECISION',pmid,None,set(ids)) for pmid,ids in sorted(targets.items(),key=lambda x:rank('precision:'+x[0]))]
    for k,it in enumerate(items):it['order']=k
    recall_strata={name:{'N':len(strata[name]),'n':sum(1 for s,_ in recall if s==name)} for name in recall_quotas}
    return items,{'recall_strata':recall_strata,'precision_design':precision_design,'calibration_pmids':calib,'shortfalls':shortfalls}

def codebook_html(md):
    """Minimal Markdown (### headings, - bullets, **bold**, `code`) so the page and README share one codebook source."""
    def inline(t):
        t=htmllib.escape(t)
        return re.sub(r'`([^`]+)`',r'<code>\1</code>',re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',t))
    out=[];open_list=False
    for line in md.splitlines():
        if line.startswith('- '):
            if not open_list:out.append('<ul>');open_list=True
            out.append('<li>'+inline(line[2:])+'</li>');continue
        if open_list:out.append('</ul>');open_list=False
        if line.startswith('### '):out.append('<h4>'+inline(line[4:])+'</h4>')
        elif line.strip():out.append('<p>'+inline(line)+'</p>')
    if open_list:out.append('</ul>')
    return '\n'.join(out)

def write_atomic(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(text)
    return tmp

def dev_overlap(pmids):
    """FULL / PARTIAL / NONE overlap with the development corpus PMIDs (verified against its frozen hash)."""
    raw=DEV_CORPUS.read_bytes()
    if sha(raw)!=DEV_CORPUS_SHA256:raise ValueError('Development corpus file differs from the frozen hash; cannot decide in-sample status')
    dev={str(json.loads(x)['pmid']) for x in raw.decode('utf-8').splitlines() if x.strip()};n=len(pmids&dev)
    return ('FULL' if n==len(pmids) else 'PARTIAL' if n else 'NONE'),n

def check_extractor(summary):
    tool=summary['tool']
    if tool['sha256']!=FROZEN_EXTRACTOR['sha256'] or tool.get('dependencies')!=FROZEN_EXTRACTOR['dependencies']:
        raise ValueError('Mentions were produced by a different extractor build than the frozen v0.3 development run')

def build(papers_path,mentions_path,summary_path,output,html_output,exclude_pmids=frozenset(),allow_other_extractor=False,**quotas):
    for path in (output,html_output):
        if path.exists():raise FileExistsError(path)
    template=TEMPLATE.read_text(encoding='utf-8'); codebook=CODEBOOK.read_text(encoding='utf-8')
    if template.count(PLACEHOLDER)!=1 or template.count(CODEBOOK_PLACEHOLDER)!=1:raise ValueError('Template must contain each placeholder exactly once')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('version')!='v0.3':raise ValueError('Expected Quantitative Evidence v0.3 summary')
    source=sha(papers_path.read_bytes())
    if source!=summary['source_sha256']:raise ValueError('Corpus hash differs from extraction run')
    mentions_sha=sha(mentions_path.read_bytes())
    if mentions_sha!=summary['outputs']['numeric_mentions.jsonl']['sha256']:raise ValueError('Mentions hash differs from summary')
    mentions=defaultdict(list)
    for line in mentions_path.read_text(encoding='utf-8').splitlines():
        r=json.loads(line);mentions[r['pmid']].append(r)
    if not allow_other_extractor:check_extractor(summary)
    papers=[p for p in read_papers(papers_path) if str(p['pmid']) not in exclude_pmids]
    in_sample,overlap=dev_overlap({str(p['pmid']) for p in papers})
    if in_sample=='PARTIAL':raise ValueError(f'{overlap} papers overlap the development corpus; exclude them (--exclude-pmids-from) or use the full development corpus')
    allow_shortfall=quotas.pop('allow_shortfall',False)
    items,design=design_packet(papers,mentions,**quotas)
    if design['shortfalls'] and not allow_shortfall:raise ValueError('Sample design cannot be met: '+'; '.join(design['shortfalls']))
    if not any(it['task']=='RECALL' for it in items):raise ValueError('No recall papers')
    header={'record':'PACKET','version':VERSION,'seed':SEED,'source_sha256':source,'dev_corpus_sha256':DEV_CORPUS_SHA256,
            'in_sample':in_sample,'dev_overlap_pmids':overlap,'excluded_pmids':sorted(exclude_pmids),'mentions_sha256':mentions_sha,
            'builder_sha256':sha(Path(__file__).read_bytes()),'template_sha256':sha(template.encode()),
            'extractor':{'version':summary['version'],'sha256':summary['tool']['sha256']},'codebook_sha256':sha(codebook.encode()),**design}
    header['packet_sha256']=sha(canonical({'header':header,'items':items}).encode())
    jsonl=canonical(header)+'\n'+''.join(canonical({'record':'ITEM','packet_sha256':header['packet_sha256'],**it})+'\n' for it in items)
    html=template.replace(CODEBOOK_PLACEHOLDER,codebook_html(codebook)).replace(PLACEHOLDER,json.dumps({'header':header,'items':items},ensure_ascii=False).replace('</','<\\/').replace('<!--','<\\!--'))
    temps=[]
    try:
        temps=[write_atomic(output,jsonl)];temps.append(write_atomic(html_output,html))
        os.replace(temps[0],output);os.replace(temps[1],html_output)
    finally:
        for t in temps:
            if os.path.exists(t):os.remove(t)
    count=lambda task:sum(it['task']==task for it in items)
    return {'packet_sha256':header['packet_sha256'],'in_sample':header['in_sample'],'calibration':count('CALIBRATION'),'recall_papers':count('RECALL'),
            'precision_papers':count('PRECISION'),'precision_targets':sum(len(it['extractions']) for it in items if it['task']=='PRECISION'),
            'recall_extractions':sum(len(it['extractions']) for it in items if it['task']=='RECALL'),
            'recall_strata':design['recall_strata'],'precision_design':design['precision_design'],'packet':str(output),'html':str(html_output)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--mentions',type=Path,default=Path('runs/pubmed_quantitative_tool_v03/numeric_mentions.jsonl'))
    p.add_argument('--summary',type=Path,default=Path('runs/pubmed_quantitative_tool_v03/summary.json'))
    p.add_argument('--output',type=Path,default=Path('data/quantitative_gold_review_v02.jsonl'))
    p.add_argument('--html',type=Path,default=Path('tools/quantitative_gold_review_v02.html'))
    p.add_argument('--exclude-pmids-from',type=Path,help='file with one PMID per line to leave out (e.g. papers already reviewed)')
    p.add_argument('--allow-shortfall',action='store_true',help='build even if a stratum or calibration quota cannot be met (recorded in the header)')
    a=p.parse_args()
    exclude=frozenset(x.strip() for x in a.exclude_pmids_from.read_text().split() if x.strip()) if a.exclude_pmids_from else frozenset()
    print(json.dumps(build(a.papers,a.mentions,a.summary,a.output,a.html,exclude,allow_shortfall=a.allow_shortfall),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
