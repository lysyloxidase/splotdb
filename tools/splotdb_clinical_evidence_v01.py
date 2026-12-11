#!/usr/bin/env python3
"""Conservative, provenance-aware publication-type descriptors for SplotDB PubMed.

Not a quality-of-evidence score or clinical efficacy validator. Offline, stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PAPERS = Path('data/pubmed_pilot/papers.jsonl')
DEFAULT_OUTPUT = Path('runs/pubmed_clinical_audit_v01')


def _has(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, re.I))


def _types(meta: dict) -> tuple[str, ...]:
    value = meta.get('publication_types') or []
    if not isinstance(value, list):
        return ()
    return tuple(str(v).strip().lower() for v in value if v)


def study_design(meta: dict) -> dict:
    """Classify *document type*, not the study's reliability or its result.

    PubMed publication type is strongest evidence. Any fallback is labelled heuristic.
    """
    title = str(meta.get('title') or '')
    abstract = str(meta.get('abstract') or '')
    pts = _types(meta)
    pt = ' | '.join(pts)

    # Flags must survive type assignment, e.g. published retraction of review.
    retraction_flag = bool(meta.get('retraction_flag')) or 'retracted publication' in pt or 'retraction of publication' in pt
    if retraction_flag:
        return {'design': 'RETRACTION_OR_WITHDRAWAL', 'basis': 'PUBMED_METADATA',
                'retraction_flag': True, 'primary_study': False}

    typed = [
        ('SYSTEMATIC_REVIEW_OR_META_ANALYSIS', r'\bmeta-analysis\b|\bsystematic review\b'),
        ('RANDOMIZED_CONTROLLED_TRIAL', r'\brandomized controlled trial\b|\bcontrolled clinical trial\b'),
        ('CLINICAL_TRIAL', r'\bclinical trial\b'),
        ('REVIEW', r'\breview\b'),
        ('CASE_REPORT', r'\bcase reports?\b'),
        ('OBSERVATIONAL_STUDY', r'\bobservational study\b|\bcohort studies\b|\bcase-control studies\b'),
    ]
    for label, pattern in typed:
        if _has(pt, pattern):
            return {'design': label, 'basis': 'PUBMED_METADATA', 'retraction_flag': False,
                    'primary_study': label not in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS')}

    # PubMed's generic "Journal Article" is not proof of a primary study.
    all_text = f'{title}. {abstract}'
    indicators = [
        ('SYSTEMATIC_REVIEW_OR_META_ANALYSIS', r'\bsystematic review\b|\bmeta.analysis\b'),
        ('REVIEW', r'\bthis review\b|\bin this review\b|\bwe review\b|\breview (?:article|the literature|the evidence)\b|\bherein is reviewed\b|\bthis article reviews\b|\bhere we (?:summari[sz]e|review)\b|\ba review\s*:|^review\s*:'),
        ('RANDOMIZED_CONTROLLED_TRIAL', r'\brandomi[sz]ed controlled trial\b'),
        ('CLINICAL_TRIAL', r'\bphase (?:i|ii|iii|iv|1|2|3|4) clinical trial\b'),
        ('OBSERVATIONAL_STUDY', r'\bprospective cohort\b|\bretrospective cohort\b|\bcase.control study\b|\bwe (?:enrolled|recruited) \d+ (?:patients|participants)\b'),
        ('PRECLINICAL_ANIMAL', r'\b(?:mice|mouse models?|murine|rats?|rodent models?)\b'),
        ('PRECLINICAL_CELLULAR', r'\b(?:in vitro|cell cultures?|cell lines?|iPSC-derived|induced pluripotent stem cells)\b'),
    ]
    for label, pattern in indicators:
        if _has(all_text, pattern):
            return {'design': label, 'basis': 'TITLE_ABSTRACT_HEURISTIC', 'retraction_flag': False,
                    'primary_study': label not in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS')}

    return {'design': 'UNKNOWN', 'basis': 'INSUFFICIENT_METADATA', 'retraction_flag': False,
            'primary_study': None}


def claim_scope(claim: str) -> str:
    claim = ' '.join(str(claim).lower().split())
    if _has(claim, r'\b(?:cures?|cured|curing|curative|complete remission)\b') and _has(claim, r'\b(?:human|humans|patients?|people|clinical(?:ly)?)\b|\bproven\b'):
        return 'CLAIM_OF_CLINICAL_CURE'
    if _has(claim, r'\b(?:treat(?:s|ment|ed|ing)?|prevent(?:s|ion|ed)?|reduces? (?:the )?(?:risk|mortality)|improves? survival|benefits? patients?)\b') and _has(claim, r'\b(?:human|humans|patients?|people|clinical(?:ly)?)\b'):
        return 'CLAIM_OF_CLINICAL_BENEFIT'
    return 'OTHER_OR_UNDETERMINED_CLAIM'


def annotate_result(claim: str, record: dict, metadata: dict | None = None) -> dict:
    """Keep model output intact and add transparent caveats; NEVER infer gold labels."""
    meta = dict(metadata or {})
    for k in ('title', 'abstract', 'publication_types', 'retraction_flag'):
        if k not in meta and k in record:
            meta[k] = record[k]
    desc = study_design(meta)
    scope = claim_scope(claim)
    flags = []
    design = desc['design']
    if desc['basis'] != 'PUBMED_METADATA':
        flags.append('DESIGN_NOT_CONFIRMED_BY_PUBMED_TYPE')
    if design in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS'):
        flags.append('SECONDARY_SOURCE_NOT_INDEPENDENT_PRIMARY_STUDY')
    if design.startswith('PRECLINICAL'):
        flags.append('PRECLINICAL_NOT_HUMAN_EFFICACY')
    if desc['retraction_flag']:
        flags.append('RETRACTION_WARNING_CHECK_PUBMED')
    if scope in ('CLAIM_OF_CLINICAL_CURE', 'CLAIM_OF_CLINICAL_BENEFIT'):
        flags.append('CLINICAL_BENEFIT_NOT_VALIDATED_BY_THIS_MODULE')
        if design in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS', 'PRECLINICAL_ANIMAL', 'PRECLINICAL_CELLULAR', 'UNKNOWN'):
            flags.append('DO_NOT_TREAT_AS_DIRECT_HUMAN_CLINICAL_PROOF')
        if scope == 'CLAIM_OF_CLINICAL_CURE':
            flags.append('CURE_ENDPOINT_REQUIRES_DIRECT_HUMAN_OUTCOME_EVIDENCE')
    out = dict(record)
    out['clinical_evidence'] = {
        'design': design, 'design_basis': desc['basis'],
        'publication_types_source': list(_types(meta)),
        'primary_study': desc['primary_study'],
        'claim_scope': scope, 'flags': flags,
        'clinical_effect_status': 'NOT_ASSESSED',
        'reference_label': 'NOT_ANNOTATED',
        'explanation': 'Typ publikacji opisuje źródło, nie potwierdza prawdziwości tezy ani skuteczności leczenia.',
    }
    return out


def read_papers(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    result = []
    ids = set()
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        paper = json.loads(line)
        if not isinstance(paper, dict):
            raise ValueError(f'Invalid record at line {n}')
        pmid = str(paper.get('pmid') or '')
        if not pmid.isdigit() or pmid in ids:
            raise ValueError(f'Invalid/duplicate PMID at line {n}')
        ids.add(pmid)
        result.append(paper)
    return result


def audit_papers(path: Path, output: Path) -> dict:
    papers = read_papers(path)
    if not papers:
        raise ValueError('No papers to audit')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}. Specify another --output.')
    import csv
    output.mkdir(parents=True)
    counts = collections.Counter()
    basis = collections.Counter()
    items=[]
    for p in papers:
        d = study_design(p)
        counts[d['design']] += 1
        basis[d['basis']] += 1
        items.append({'pmid':p['pmid'],'title':p.get('title',''), 'design':d['design'],
                      'basis':d['basis'],'pubmed_types':' | '.join(_types(p)),
                      'retraction_flag':d['retraction_flag'],
                      'source_url':p.get('source_url','')})
    with (output / 'publication_designs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    report = {'generated_at_utc':datetime.now(timezone.utc).isoformat(),
              'source_file':str(path), 'papers':len(papers),
              'designs':dict(counts), 'classification_basis':dict(basis),
              'notes':[
                  'Publication types describe design, not evidence strength or trial validity.',
                  'Text-derived categories are unverified heuristics.',
                  'Reviews can cite overlapping primary studies; multiple reviews are not independent confirmations.',
                  'No article is labelled as demonstrating a clinical cure.',
                  'Only local PubMed records were inspected; publication/retraction status can change.',
              ]}
    (output / 'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=DEFAULT_PAPERS)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    a=p.parse_args(argv)
    report=audit_papers(a.papers,a.output)
    print('PubMed papers:',report['papers'])
    print('Design:',json.dumps(report['designs'],ensure_ascii=False))
    print('Basis:',json.dumps(report['classification_basis'],ensure_ascii=False))
    print('Saved:',a.output)

if __name__ == '__main__':
    main()
