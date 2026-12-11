#!/usr/bin/env python3
"""Clinical Evidence v0.2: conservative ABSTRACT-ONLY audit for local PubMed records.

Preserves model stance; never creates gold labels or clinical truth verdicts.
No model downloads, database writes, external requests, or statistical inference.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from splotdb_clinical_evidence_v01 import (annotate_result as annotate_v01,
                                          read_papers, study_design as design_v01)

DEFAULT_PAPERS = Path('data/pubmed_pilot/papers.jsonl')
DEFAULT_OUTPUT = Path('runs/pubmed_clinical_audit_v03')


def match(pattern: str, text: str) -> bool:
    return re.search(pattern, str(text), flags=re.I) is not None


def flatten(text) -> str:
    return ' '.join(str(text or '').split())


SECTION = re.compile(r'\b(BACKGROUND|IMPORTANCE|OBJECTIVE|AIM|PURPOSE|METHODS|METHOD|DESIGN|'
                     r'PATIENTS AND METHODS|FINDINGS|RESULTS|INTERPRETATION|CONCLUSIONS AND RELEVANCE|'
                     r'CONCLUSIONS|CONCLUSION|DISCUSSION)\s*:', flags=re.I)


def sections(meta: dict) -> list[tuple[str, str]]:
    """Prefer native NCBI AbstractText sections, fallback to section headings."""
    items = meta.get('abstract_sections')
    if isinstance(items, list) and items:
        output = [(flatten(item.get('label')).upper() or 'UNSTRUCTURED', flatten(item.get('text')))
                  for item in items if isinstance(item, dict) and flatten(item.get('text'))]
        if output:
            return output
    abstract = flatten(meta.get('abstract'))
    headings = list(SECTION.finditer(abstract))
    if not headings:
        return [('UNSTRUCTURED', abstract)] if abstract else []
    result = []
    if abstract[:headings[0].start()].strip():
        result.append(('UNSTRUCTURED', abstract[:headings[0].start()].strip()))
    for idx, hit in enumerate(headings):
        end = headings[idx + 1].start() if idx + 1 < len(headings) else len(abstract)
        result.append((hit.group(1).upper(), abstract[hit.end():end].strip()))
    return [(k, v) for k, v in result if v]


def infer_design(meta: dict) -> dict:
    """Use explicit current-study methods/title to resolve conflicting PubMed types.

    This does not assert that a research design is of high methodological quality.
    """
    base = design_v01(meta)
    title = flatten(meta.get('title'))
    parts = sections(meta)
    all_text = flatten(meta.get('abstract'))
    method_text = ' '.join(t for name, t in parts
                           if name in ('METHODS', 'METHOD', 'PATIENTS AND METHODS', 'DESIGN', 'OBJECTIVE'))
    conclusions = ' '.join(t for name, t in parts if name.startswith(('CONCLUSION', 'INTERPRETATION')))
    leading = ' '.join([title, method_text, conclusions])
    all_current = ' '.join([leading, all_text])

    # Explicit document identity wins over original RCT being *mentioned* in the abstract.
    if base['retraction_flag']:
        design, basis = base['design'], base['basis']
    elif match(r'\bpost[ -]?hoc\b|\bsecondary analys(?:is|es)\b', title):
        design, basis = 'POST_HOC_OR_SECONDARY_ANALYSIS', 'TITLE_EXPLICIT_DESIGN'
    elif match(r'\b(?:this (?:was|is|work is) (?:a |an )?|we (?:performed|conducted) (?:a |an )?)post[ -]?hoc analys',
               method_text):
        design, basis = 'POST_HOC_OR_SECONDARY_ANALYSIS', 'METHODS_EXPLICIT_DESIGN'
    elif match(r'\b(?:several|subsequent|multiple) post[ -]?hoc analyses\b|'
               r'\b(?:post[ -]?hoc analyses|retrospective analyses) (?:of|were performed|assessed)\b',
               all_current) and not match(r'\b(?:in this phase 3|in the present randomized|'
                                      r'we randomly assigned|were randomly assigned)\b', method_text):
        design, basis = 'POST_HOC_OR_SECONDARY_ANALYSIS', 'ABSTRACT_EXPLICIT_DESIGN'
    elif match(r'\bthis (?:retrospective |prospective )?cohort study\b|'
               r'\b(?:propensity[ -]score[ -]matched|propensity score matching)\b', leading) and \
         match(r'\b(?:cohort|matched|observational|standard therapy)\b', all_text):
        design, basis = 'OBSERVATIONAL_STUDY', 'ABSTRACT_EXPLICIT_DESIGN'
    elif match(r'\b(?:in this phase [1234ivx]+,? randomi[sz]ed|'
               r'we randomly assigned|were randomly assigned|'
               r'this (?:randomi[sz]ed|double.blind) (?:controlled )?trial)\b', method_text):
        design, basis = 'RANDOMIZED_CONTROLLED_TRIAL', 'METHODS_EXPLICIT_DESIGN'
    else:
        design, basis = base['design'], base['basis']

    pts = ' '.join(str(x).lower() for x in (meta.get('publication_types') or []))
    conflicts = []
    if match(r'\brandomized controlled trial\b|\bcontrolled clinical trial\b', pts) and design in (
        'POST_HOC_OR_SECONDARY_ANALYSIS', 'OBSERVATIONAL_STUDY'):
        conflicts.append('PUBMED_RCT_TAG_DESCRIBES_UNDERLYING_TRIAL_OR_CONFLICTS_WITH_ABSTRACT')

    if design == 'POST_HOC_OR_SECONDARY_ANALYSIS':
        primary = False
    elif design in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS'):
        primary = False
    elif design in ('UNKNOWN', 'RETRACTION_OR_WITHDRAWAL'):
        primary = None if design == 'UNKNOWN' else False
    else:
        primary = base['primary_study'] if design == base['design'] else True
    return {'design': design, 'design_basis': basis,
            'pubmed_design': base['design'], 'pubmed_design_basis': base['basis'],
            'primary_study': primary, 'design_flags': conflicts,
            'design_evidence': 'Title / abstract only; requires full-method verification'}


def parent_study(meta: dict) -> dict:
    """Link *mentions* of documented trials; cannot prove participant overlap by itself."""
    text = f"{flatten(meta.get('title'))} {flatten(meta.get('abstract'))}"
    found = []
    for num in (16, 19):
        expression = rf'\b(?:Study\s*{num}|MCI[ -]?186[ -]?(?:ALS[ -]?)?{num})\b'
        if match(expression, text):
            found.append(f'MCI186-{num}')
    # Registered trial NCT01492686 is Study 19 / MCI186-19 (known link).
    if match(r'\bNCT01492686\b', text) and 'MCI186-19' not in found:
        found.append('MCI186-19')
    return {'study_groups_mentioned': found,
            'linkage_basis': 'EXPLICIT_STUDY_IDENTIFIER_IN_TITLE_OR_ABSTRACT' if found else 'NOT_IDENTIFIED',
            'independence_verified': False}


BENEFIT_PATTERNS = [
    r'\bshowed (?:significant )?efficacy\b',
    r'\b(?:significantly |statistically )?(?:smaller|slower|less|reduced) (?:functional )?(?:decline|deterioration|progression)\b',
    r'\b(?:significantly )?(?:improved|improvement in) (?:functional|clinical|survival|alsfrs)\b',
    r'\b(?:reinforce|support|demonstrat\w*|showed) (?:the )?(?:long.term )?clinical benefit\b',
    r'\b(?:was|were) associated with (?:slower|reduced|improved) (?:decline|progression|survival|function)\b',
    r'\breduced (?:ALS )?functional rating scale[ -]?revised decline\b',
    r'\bbenefit (?:of|from) edaravone\b',
    r'\bprogression in King.s stage was lower\b',
]
NO_DEMONSTRATED_PATTERNS = [
    r'\bno (?:clinical |functional )?benefit(?: of edaravone)?\b',
    r'\b(?:not associated with|did not (?:show|demonstrate)) (?:an? )?(?:improved|improvement in) (?:functional|clinical|survival|alsfrs)\b',
    r'\bnot associated with any (?:disease.modifying |functional |clinical )?benefit\b',
    r'\b(?:no|did not (?:show|find|demonstrate)) (?:statistically )?significant (?:difference|benefit|effect)\b',
    r'\bdid not differ\b',
    r'\bno difference between (?:treatment )?(?:arms|groups)\b',
    r'\b(?:failed|failure) to (?:demonstrate|show) (?:a )?(?:benefit|difference|efficacy)\b',
]


def _split_sentences(text: str) -> list[str]:
    # Conservative: retain full sentence/paragraph evidence; no token offsets promised.
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', flatten(text)) if s.strip()]


def _evidence_hits(text: str) -> list[dict]:
    hits = []
    for sentence in _split_sentences(text):
        negative = any(match(p, sentence) for p in NO_DEMONSTRATED_PATTERNS)
        # Remove explicit negative spans before matching positive phrases inside
        # them. Keep separate positive endpoints in the same sentence visible.
        remaining = sentence
        for pattern in NO_DEMONSTRATED_PATTERNS:
            remaining = re.sub(pattern, ' ', remaining, flags=re.I)
        positive = any(match(p, remaining) for p in BENEFIT_PATTERNS)
        if positive or negative:
            hits.append({'direction': 'BOTH' if positive and negative else
                          'BENEFIT_REPORTED' if positive else 'NO_DEMONSTRATED_BENEFIT',
                         'sentence': sentence[:1000]})
    return hits


def extract_outcome(meta: dict) -> dict:
    """Extract explicit verbal results, NOT a calibrated treatment-effect estimate.

    Hierarchy: conclusions / interpretation -> results -> unstructured.
    Deliberately exclude background and review introductions: they refer to other work.
    """
    items = sections(meta)
    outcome_labels = ('CONCLUSIONS', 'CONCLUSION', 'CONCLUSIONS AND RELEVANCE', 'INTERPRETATION')
    conclusion = ' '.join(t for name, t in items if name in outcome_labels)
    results = ' '.join(t for name, t in items if name in ('RESULTS', 'FINDINGS'))
    unstructured = ' '.join(t for name, t in items if name == 'UNSTRUCTURED')
    found = []
    for part, content in [('CONCLUSION', conclusion), ('RESULTS', results), ('UNSTRUCTURED', unstructured)]:
        rows = _evidence_hits(content)
        if rows:
            found = [{**row, 'section': part} for row in rows]
            break
    directions = {row['direction'] for row in found}
    if 'BOTH' in directions or len(directions) > 1:
        status = 'MIXED_OR_ENDPOINT_DEPENDENT'
    elif 'NO_DEMONSTRATED_BENEFIT' in directions:
        status = 'NO_DEMONSTRATED_BENEFIT'
    elif 'BENEFIT_REPORTED' in directions:
        status = 'BENEFIT_REPORTED'
    else:
        status = 'NOT_EXTRACTED'
    if status == 'BENEFIT_REPORTED' and found and all(
            match(r'\b(?:potential benefit|may offer benefit|may offer benefits|might offer benefits|could benefit|hypothetical benefit)\b', item['sentence'])
            and not match(r'\b(?:reinforce|demonstrate[sd]?|showed efficacy|significantly)\b', item['sentence'])
            for item in found):
        status = 'POTENTIAL_BENEFIT_ONLY'
    return {'abstract_outcome_status': status, 'outcome_basis': 'RULE_BASED_ABSTRACT_TEXT',
            'evidence_sentences': found[:3], 'statistical_significance_verified': False,
            'causal_effect_established': False}


def claim_endpoint(claim: str) -> str:
    text = flatten(claim)
    if match(r'\bcure\b|\bcures\b|\bcured\b|\bcurative\b', text):return 'CURE'
    if match(r'\bsurvival\b|\bmortality\b|\blifespan\b', text):return 'SURVIVAL'
    if match(r'\bALSFRS[ -]?R\b|\bfunctional decline\b|\bfunction\b', text):return 'FUNCTIONAL_DECLINE'
    return 'UNSPECIFIED'


def reported_endpoints(meta: dict) -> list[str]:
    text = flatten(meta.get('abstract'))
    found = []
    for name, pattern in [
        ('ALSFRS_R', r'\bALSFRS[ -]?R\b|\bALS functional rating scale\b'),
        ('KINGS_STAGING', r'\bKing.s stage\b'),
        ('MITOS_STAGING', r'\bMiToS (?:stage|staging)\b'),
        ('SURVIVAL', r'\b(?:overall survival|median survival|survival benefit|survival outcome|time to death)\b'),
    ]:
        if match(pattern, text):found.append(name)
    return found


def annotate_result(claim: str, record: dict, metadata: dict | None = None) -> dict:
    """Preserve raw model and v0.1 fields; v0.2 audit adds no ground truth."""
    meta = dict(metadata or {})
    for key in ('title', 'abstract', 'publication_types', 'abstract_sections', 'retraction_flag'):
        if key not in meta and key in record:meta[key] = record[key]
    out = annotate_v01(claim, record, meta)
    design = infer_design(meta)
    parent = parent_study(meta)
    effect = extract_outcome(meta)
    original = str(record.get('prediction') or '')
    status = effect['abstract_outcome_status']
    audit_flags = list(design['design_flags'])
    if design['design'] == 'POST_HOC_OR_SECONDARY_ANALYSIS':
        audit_flags.append('SECONDARY_ANALYSIS_NOT_NEW_INDEPENDENT_RANDOMIZATION')
    if design['design'] in ('REVIEW', 'SYSTEMATIC_REVIEW_OR_META_ANALYSIS'):
        audit_flags.append('REVIEW_NOT_INDEPENDENT_PRIMARY_STUDY')
    if status == 'NO_DEMONSTRATED_BENEFIT':
        audit_flags.append('NO_DEMONSTRATED_EFFECT_IS_NOT_PROOF_OF_NO_EFFECT')
        if original == 'SUPPORT':audit_flags.append('POSSIBLE_MODEL_SUPPORT_OUTCOME_MISMATCH')
    if status == 'BENEFIT_REPORTED' and original == 'REFUTE':
        audit_flags.append('POSSIBLE_MODEL_REFUTE_OUTCOME_MISMATCH')
    if status == 'MIXED_OR_ENDPOINT_DEPENDENT':
        audit_flags.append('MIXED_ENDPOINT_RESULTS_REQUIRE_MANUAL_REVIEW')
    if status == 'POTENTIAL_BENEFIT_ONLY':
        audit_flags.append('POTENTIAL_BENEFIT_NOT_DEMONSTRATED_CLINICAL_EFFECT')
    if design['design'] == 'RANDOMIZED_CONTROLLED_TRIAL' and parent['study_groups_mentioned']:
        # A trial ID is not evidence that this paper is necessarily the primary publication.
        audit_flags.append('VERIFY_PRIMARY_REPORT_VERSUS_REANALYSIS')
    endpoint = claim_endpoint(claim)
    reported = reported_endpoints(meta)
    if endpoint == 'FUNCTIONAL_DECLINE' and reported and 'ALSFRS_R' not in reported:
        audit_flags.append('CLAIM_ENDPOINT_NOT_FOUND_IN_ABSTRACT')
    out['clinical_evidence_v02'] = {
        **design, **parent, **effect,
        'claim_endpoint': endpoint, 'reported_endpoints': reported,
        'flags': list(dict.fromkeys(audit_flags)),
        'independent_primary_confirmation': 'NOT_DETERMINED',
        'truth_label': 'NOT_ANNOTATED',
        'model_prediction_unchanged': original,
        'interpretation': 'Abstrakt i metadane: heurystyki wymagające weryfikacji w pełnym tekście.',
    }
    return out


def audit_papers(path: Path, output: Path) -> dict:
    papers = read_papers(path)
    if not papers:raise ValueError('No PubMed abstracts to audit')
    if output.exists():raise FileExistsError(f'Output already exists: {output}')
    counts=collections.Counter();basis=collections.Counter();outcomes=collections.Counter();rows=[]
    for paper in papers:
        design = infer_design(paper)
        effect = extract_outcome(paper)
        groups = parent_study(paper)
        counts[design['design']] += 1;basis[design['design_basis']] += 1
        outcomes[effect['abstract_outcome_status']] += 1
        rows.append({'pmid':paper['pmid'], 'title':paper.get('title',''),
                     'pubmed_design':design['pubmed_design'], 'design_v02':design['design'],
                     'design_basis':design['design_basis'],
                     'source_design_conflict':bool(design['design_flags']),
                     'study_groups_mentioned':' | '.join(groups['study_groups_mentioned']),
                     'abstract_outcome_status':effect['abstract_outcome_status'],
                     'outcome_sentence':effect['evidence_sentences'][0]['sentence'] if effect['evidence_sentences'] else '',
                     'source_url':paper.get('source_url','')})
    output.mkdir(parents=True,exist_ok=False)
    with (output/'design_outcome_audit.csv').open('w',newline='',encoding='utf-8') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source_file':str(path),
            'papers':len(papers),'designs':dict(counts),'design_basis':dict(basis),
            'abstract_outcome_status':dict(outcomes),
            'pubmed_rct_tag_conflicts':sum(row['source_design_conflict'] for row in rows),
            'papers_mentioning_study19':sum('MCI186-19' in row['study_groups_mentioned'] for row in rows),
            'limitations':[
                'No external verification of study quality or numerical effect statistics.',
                'Not all trial mentions imply participant overlap; parent study IDs are candidate links.',
                'Outcome extraction is qualitative and rule-based; cannot adjudicate evidence.',
                'PubMed publication type and full study design may disagree.',
                'NOT_EXTRACTED is not proof of no evidence or no effect.',
                'No gold labels added and no source database changes.',
            ]}
    (output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--papers',type=Path,default=DEFAULT_PAPERS)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args(argv)
    result=audit_papers(args.papers,args.output)
    print(f"PubMed papers: {result['papers']}")
    print('Design v0.2:',json.dumps(result['designs'],ensure_ascii=False))
    print('Outcome status:',json.dumps(result['abstract_outcome_status'],ensure_ascii=False))
    print('RCT tag conflicts:',result['pubmed_rct_tag_conflicts'])
    print('Mentions of Study 19:',result['papers_mentioning_study19'])
    print('Saved:',args.output)


if __name__=='__main__':main()
