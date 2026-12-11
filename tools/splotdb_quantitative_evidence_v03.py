#!/usr/bin/env python3
"""Extract explicit numeric mentions with rejected-candidate accounting; not linked effects or clinical verdicts."""
from __future__ import annotations
import argparse, bisect, csv, hashlib, json, math, platform, re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from splotdb_clinical_evidence_v01 import read_papers
from splotdb_clinical_evidence_v02 import sections, infer_design

VERSION='v0.3'; SCHEMA='quantitative_mentions/3'
TOOLS=Path(__file__).resolve().parent
START='start_in_normalized_section'; END='end_in_normalized_section'
# Source text is never rewritten (offsets must stay exact); every dash/minus variant is accepted and translated in numeric().
DASHES='−–‐‑‒﹣－'
SIGN=r'[+\-'+DASHES+r']'
# ASCII semantics for \d, \w and case folding: identical results on every Python Unicode database ('ſix' is not 'six').
FLAGS=re.I|re.A
UNUM=r'(?:\d+(?:[.·]\d+)?|[.·]\d+)(?:[eE][+\-]?\d+)?'
NUM=SIGN+'?'+UNUM
# Thousands groups only as complete groups, so '1,234' is never read as '1' and '234'.
TNUM=SIGN+r'?(?:\d{1,3}(?:,\d{3})+(?:[.·]\d+)?|'+UNUM+')'
# A trailing decimal comma/point blocks the match instead of truncating ('p=0,05' is not p=0).
END_NUM=r'(?![\w·]|[.,]\d)'
UNIT=r'(?:%|percentage points?|points?(?:\s+per\s+(?:month|week|year))?|per\s+(?:month|week|year)|kg|mL|cm\s?H2O|pg/mL|ng/mL|months?|weeks?|days?)'
UNIT_END=r'(?![\w/])'
P_OPS={'＜':'<','＞':'>','⩽':'≤','≦':'≤','⩾':'≥','≧':'≥'}

P_RE=re.compile(r'(?<![\w\-'+DASHES+r'.])p(?P<word>\s*[- ]?values?)?(?P<trend>\s*[-(]?\s*(?:for\s+)?(?:trend|interaction)\)?)?\s*'
                r'(?P<op><\s*or\s*=|>\s*or\s*=|<=|>=|[≤≥=<>:＜＞⩽⩾≦≧])\s*(?P<value>'+UNUM+r')(?:\s*[×x]\s*10\s*(?:\^\s*)?(?P<exp>'+SIGN+r'?\d{1,4}))?'
                +END_NUM+r'(?![-'+DASHES+r']\d)(?!\s*[×x]\s*10)(?!\s+10\s*[-^('+DASHES+r']?\s*\d)(?!\s*%)',FLAGS)
INTERVAL_RE=re.compile(r'(?<![\d.·])(?P<level>\d{2}(?:[.·]\d+)?)\s*%\s*(?P<type>CI|CrI|confidence interval|credible interval)(?:\s*[\[(](?:CI|CrI)[\])])?'
                       r'(?:\s+(?:of|for)\s+(?P<of>[A-Za-z][A-Za-z\- ]{0,24}?))?\s*[:=,]?\s*[\[(]?\s*(?P<lower>'+TNUM+r')(?P<lu>\s*'+UNIT+UNIT_END+r')?'
                       r'\s*(?:to|[-—'+DASHES+r']|,(?=\s))\s*(?P<upper>'+TNUM+r')(?P<uu>\s*'+UNIT+UNIT_END+r')?'+END_NUM,FLAGS)
ABBR=r'(?-i:aHR|AHR|HR|OR|RR|IRR|SMD|LSMD|MD|DRR)'
FULL=(r"hazard ratio|odds ratio|risk ratio|relative risk|incidence rate ratio|rate ratio|win ratio|mean ratio|risk difference|"
      r"difference in proportions|(?:least[- ]squares?|LS)(?:\s*\[LS\])?\s+means?\s+difference|standardi[sz]ed mean difference|"
      r"mean difference|Cliff['’]s delta|Cohen['’]s d")
VALUE=r'(?P<value>'+TNUM+r')(?!\s\d{3}\b)(?P<unit>\s*'+UNIT+UNIT_END+r')?'+END_NUM
EFFECT_RE=re.compile(r'(?<![\w-])(?P<measure>(?P<adj>(?:adjusted|unadjusted)\s+)?(?:'+FULL+r'|(?P<bare>difference)|(?P<abbr>'+ABBR+r')))'
                     r'(?:\s*[\[(]'+ABBR+r'[\])])?(?:\s+between groups)?(?P<conn>\s*[:=]\s*|\s*,\s*|\s+(?:was|of|is)\s+|\s*\(\s*|\s+)'+VALUE,FLAGS)
# Measure and value separated by a short wordy qualifier ("Cliff's delta comparing the two groups was 0.039"); always needs a companion statistic.
EFFECT_GAP_RE=re.compile(r'(?<![\w-])(?P<measure>(?P<adj>(?:adjusted|unadjusted)\s+)?(?:'+FULL+r'|(?P<abbr>'+ABBR+r')))'
                         r"(?P<gap>(?:\s+[A-Za-z][\w'’/-]*){1,10}?)\s+(?:was|of)\s+"+VALUE,FLAGS)
ASSOC_RE=re.compile(r'(?<![\w-])(?P<measure>(?-i:ROC-AUC|AUROC|AUC|rho|ρ|rs|r)|area under the (?:ROC |receiver operating characteristic )?curve)'
                    r'(?P<conn>\s*[:=]\s*|\s+(?:was|of)\s+|\s*[∼~≈]\s*)(?P<value>'+NUM+r')'+END_NUM,FLAGS)
WORDS={w:i for i,w in enumerate('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),1)}
TENS={w:10*i for i,w in enumerate('twenty thirty forty fifty sixty seventy eighty ninety'.split(),2)}
WORDNUM=r'(?:(?:'+'|'.join(TENS)+r')(?:[- '+DASHES+r'](?:'+'|'.join(list(WORDS)[:9])+r'))?|'+'|'.join(sorted(WORDS,key=len,reverse=True))+')'
PERSON_UNITS=r'patients|participants|subjects|individuals|persons|people|volunteers|controls|cases|carriers|donors|families|outpatients|inpatients|probands|children|adults|men|women'
ANIMAL_UNITS={'mice','rats','animals'}
# Up to four modifier words between number and unit ('424 unrelated Chinese sporadic ALS subjects'); stop words keep time, dose, multipliers and 'X of Y' out.
MODS=(r"(?:(?!(?:of|and|or|with|in|per|from|to|than|the|a|an|were|was|are|is|had|have|years?|months?|weeks?|days?|hours?|mg|times|more|less|other|each|all|"
      r"these|those|who|which|that|at|on|for|by|hundred|thousand|million|billion|dozens?)\b)[A-Za-z][\w'’-]*\s+){0,4}?")
UNITS=r'(?:'+PERSON_UNITS+'|'+'|'.join(sorted(ANIMAL_UNITS))+r')\b'
# Bounded digit runs: no int() on absurd tokens (Python >= 3.11 limits str->int conversion).
COUNT_INT=r'\d{1,3}(?:,\d{3}){1,3}|\d{1,7}'
PCT=r'(?:\s*[(\[]\s*\d+(?:[.·]\d+)?\s*%\s*[)\]])?'
COUNT_RE=re.compile(r'(?<![\w.,·/])(?:'
                    r'(?P<num>'+COUNT_INT+'|'+WORDNUM+r')'+PCT+r'\s*(?:(?:out\s+)?of\s+(?:the\s+|all\s+|these\s+)?|/\s*)(?P<den>'+COUNT_INT+r')(?![.,·]?\d)\s+(?P<pmods>'+MODS+r')(?P<punit>'+UNITS+r')'
                    r'|n\s*=\s*(?P<n>'+COUNT_INT+r')(?![.,·]?\d)'
                    r'|(?P<count>'+COUNT_INT+'|'+WORDNUM+r')(?![.,·]?\d)'+PCT+r'\s+(?P<mods>'+MODS+r')(?P<unit>'+UNITS+r')'
                    r'|(?P<vcount>'+COUNT_INT+'|'+WORDNUM+r')(?![.,·]?\d)\s+(?P<verb>(?:of whom\s+)?(?:were|was)\s+(?:randomi[sz]ed|randomly (?:assigned|allocated)|enrolled|included|screened|analy[sz]ed))\b)',FLAGS)
LOOSE={'P_VALUE':re.compile(r'(?<![\w.])p(?:\s*[- ]?values?)?\s*[<>=≤≥＜＞⩽⩾≦≧]',FLAGS),
       'INTERVAL':re.compile(r'(?<![\d.])\d{2}(?:[.·]\d+)?\s*%\s*(?:CI|CrI|confidence interval|credible interval)\b',FLAGS),
       'EFFECT_ESTIMATE':re.compile(r'(?<![\w-])(?:'+ABBR+r'(?![-'+DASHES+r'])|'+FULL+r')\b(?=[^.;]{0,25}\d)',FLAGS),
       'ASSOCIATION_ESTIMATE':re.compile(r'(?<![\w-])(?-i:AUC|ROC-AUC)\b(?=[^.;]{0,25}\d)',FLAGS)}
LOST_EXPONENT=re.compile(r'\s*10\s*['+DASHES+r'\-]\s*(\d{1,3})\b',re.A)
THRESHOLD=re.compile(r'[^.;\d]{0,15}?(?:[<>≤≥]|less than|greater than|more than)\s*1\b',FLAGS)
COMPANION=re.compile(r'(?:[^.]|\.\d){0,60}?(?:(?<![\d.])\d{2}(?:[.·]\d+)?\s*%\s*(?:CI|CrI|confidence|credible)|\bSE\b|standard error|(?<![\w.])p\s*[<>=≤≥＜＞⩽⩾≦≧])',FLAGS)
RESULTS_LABELS={'RESULTS','FINDINGS','KEY RESULTS','MAIN RESULTS'}
MIXED_RESULTS_LABELS={'RESULTS AND CONCLUSIONS','METHODS AND FINDINGS'}  # 'RECENT FINDINGS' is review text, deliberately excluded.
INLINE_HEADING=re.compile(r'\b(Results?|Findings|Methods?|Background|Conclusions?|Interpretation|Discussion|Objectives?|Aims?|Introduction)\s*:',re.A)
PRIORITY={'P_VALUE':0,'CONFIDENCE_INTERVAL':1,'CREDIBLE_INTERVAL':1,'EFFECT_ESTIMATE':2,'ASSOCIATION_ESTIMATE':3,
          'SAMPLE_SIZE_MENTION':4,'ANIMAL_COUNT':4,'NON_PARTICIPANT_COUNT':4}
RATIO_WORDS=('ratio','hr','ahr','or','rr','irr','drr')
INTERVAL_KINDS=('CONFIDENCE_INTERVAL','CREDIBLE_INTERVAL')

def numeric(s):
    s=s.replace('·','.').replace(',','')
    for d in DASHES:s=s.replace(d,'-')
    return float(s)

def word_count(s):
    s=s.lower()
    for d in DASHES+' ':s=s.replace(d,'-')
    head,_,tail=s.partition('-')
    return TENS[head]+(WORDS[tail] if tail else 0) if head in TENS else WORDS[head]

def scope(section,heads,a):
    if section in RESULTS_LABELS:return 'RESULTS_SECTION',[]
    if section in MIXED_RESULTS_LABELS:return 'MIXED_RESULTS_SECTION',[]
    if section=='UNSTRUCTURED':
        k=bisect.bisect_right([end for end,_ in heads],a)
        if k and heads[k-1][1].startswith(('Result','Finding')):return 'RESULTS_SECTION',['INLINE_RESULTS_HEADING']
        return 'UNSTRUCTURED_ABSTRACT',[]
    return 'OTHER_OR_UNKNOWN_SECTION',[]

def sentence(content,a,b):
    left=content[max(0,a-160):a]; right=content[b:b+160]
    cuts=[m.end() for m in re.finditer(r'(?<!\d)\.\s|;\s',left)]
    if cuts:left=left[cuts[-1]:]
    m=re.search(r'(?<!\d)\.(?:\s|$)|;\s',right)
    return left,(right[:m.start()] if m else right)

ROLE_RULES=[  # (hint, window, pattern); first match wins. Heuristic cue words only, never a verified role.
    ('OTHER_STUDY_OR_BACKGROUND','sent',r'\b(?:previous(?:ly)?|prior|other)\s+(?:stud|trial)|\btrials of\b|\bhave (?:now )?been\b|\bdatabase\b|\bmeta-analys|\bliterature\b'),
    ('PLANNED','sent',r'\bwill be\b|\bplanned\b|\bto (?:enrol|recruit)|\btarget(?:ed)? enrol'),
    ('ENROLLED_OR_TOTAL','left',r'\b(?:a )?total(?: of)?\s*$|\boverall,?\s*$'),
    ('ENROLLED_OR_TOTAL','left',r'\b(?:trial|study|cohort|sample|population|series)\s+(?:of|in|with|including|comprising|involving)\s*$|\b(?:included|including|comprising|comprised|enrolled|recruited|involving|consisted of)\s*$'),
    ('ENROLLED_OR_TOTAL','right',r'^[^.;]{0,25}?\b(?:were|was)\s+(?:randomi[sz]ed|randomly (?:assigned|allocated)|enrolled|recruited|included)\b(?!\s+to\b)'),
    ('ENROLLED_OR_TOTAL','right',r'^[^.;]{0,40}?\b(?:randomi[sz]ed|randomly assigned|assigned)\s+(?:in a [\d:]+ ratio\s+)?to\s+(?:two|three|four|\w+ (?:or|and|vs\.?|versus) \w+)'),
    ('SCREENED','near',r'\bscreen'),
    ('EXCLUDED_OR_WITHDRAWN','near',r'\bexclud|\bwithdr|\bdiscontinu|\blost to follow|\bnot dosed'),
    ('EVENT_OR_OUTCOME','near',r'\badverse|\bdied\b|\bdeaths?\b|\bserious\b|\bexperienc|\breported\b|\balive\b|\bsurviv|\bevents?\b|\bresponders?\b|\bdeveloped\b'),
    ('COMPLETED_OR_ANALYZED','near',r'\bcomplet|\banaly[sz]|\banalysis set|\bintention-to-treat|\bevaluable|\bfinished'),
    ('ARM_OR_CONTROL_GROUP','near',r'\bcontrols?\b|\bplacebo\b(?!-controlled)|\bsham\b(?!-controlled)|\bgroups?\b|\barms?\b|\bcohort \d|\bassigned to\b|\brandomi[sz]ed to\b|\breceiv|\bmg\b|\bdose'),
    ('DEMOGRAPHIC_SUBSET','near',r'\bmales?\b|\bfemales?\b'),
    ('SUBGROUP','near',r'\bsubgroup|\bsubset|\bamong\b|\bwith baseline\b|\bcarriers?\b'),
    # After specific cues: sentence-initial counts and 'a <study/trial> ... in/with N' describe the whole sample; 'randomized to A or B' splits a total.
    ('ENROLLED_OR_TOTAL','left',r'^\s*(?:in total,?|in|the|about|overall,?|among (?:all )?the|of the|we (?:studied|describe|investigated|tested [\w\s-]{0,30}?with))?\s*$'),
    ('ENROLLED_OR_TOTAL','left',r'\b(?:study|trial|cohort)\b[^.;()]{0,60}?\b(?:in|with|of)\s*(?:\(\s*)?$|\b(?:study|trial)\b[^.;]{0,80}\(\s*$'),
    ('ENROLLED_OR_TOTAL','near',r'\brandomi[sz]|\benrol|\brecruit|\bincluded\b|\bcomprised\b|\bstudied\b|\bcohort\b|\bconsisted\b|\bunderwent\b|\bparticipated\b'),
]
ANIMAL_CONTEXT=r'\bmice\b|\bmouse\b|\brats?\b|\bmurine\b|\btransgenic\b|\banimals?\b|\bzebrafish\b|\bdrosophila\b|G93A\b|\bnon-transgenic\b'

def count_role(content,a,b,parsed):
    left,right=sentence(content,a,b); sent=left+' '+right
    near=left[-60:]+' '+right[:70]
    # Only 'X of Y' with an explicit numerator: 'a trial of 80 participants' is not a proportion.
    if parsed.get('numerator') is not None or re.search(r'(?:\b\d+|\b'+WORDNUM+r')\s*(?:\([^)]*\)\s*)?(?:out\s+)?(?:of|/)\s*(?:the\s+)?$',left,FLAGS):return 'PROPORTION_DENOMINATOR','of'
    verb=re.search(r'\b(screened|analy[sz]ed|randomi[sz]ed|randomly (?:assigned|allocated)|enrolled|included)$',content[a:b],re.I)
    if verb:  # elided noun ('69 were randomized'): the verb itself is the cue
        v=verb.group(1).lower()
        if v=='screened':return 'SCREENED',v
        if v.startswith('analy'):return 'COMPLETED_OR_ANALYZED',v
        # 'N were randomized to A (n1) or B (n2)' is a total; 'N were assigned to receive A, and ...' is one arm.
        if re.match(r'\s+to\b',right) and not re.search(r'[(\[]\s*\d',right) and not re.match(r'[^,;(]*\b(?:or|and|versus|vs)\b',right,re.I):return 'ARM_OR_CONTROL_GROUP',v
        return 'ENROLLED_OR_TOTAL',v
    if parsed['unit'].lower() in ANIMAL_UNITS:return 'ANIMAL',parsed['unit']
    m=re.search(ANIMAL_CONTEXT,sent,re.I)
    if m:return 'POSSIBLE_ANIMAL',m.group()
    if parsed['unit'].lower() in ('controls','men','women'):
        return ('ARM_OR_CONTROL_GROUP' if parsed['unit'].lower()=='controls' else 'DEMOGRAPHIC_SUBSET'),parsed['unit']
    for hint,where,pattern in ROLE_RULES:
        m=re.search(pattern,{'sent':sent,'left':left,'right':right,'near':near}[where],re.I)
        if m:return hint,m.group().strip()
    return 'UNRESOLVED',None

def p_notes(content,a,g,value):
    notes=[]; before=content[max(0,a-40):a]
    if re.search(r'\b(?:FDR|false discovery|q[- ]?values?|Bonferroni|adjusted|corrected|Holm)\b[^.;]*$',before,re.I):notes.append('P_ADJUSTED_OR_MULTIPLICITY_CONTEXT')
    if re.search(r'\b(?:all|each|both)\s*\(?\s*$',before,re.I):notes.append('P_COLLECTIVE_OVER_TESTS')
    if re.search(r'\b(?:minimal|minimum|smallest|lowest|nominal)\s*$',before,re.I):notes.append('P_SUMMARY_OR_NOMINAL')
    if g['trend']:notes.append('P_TREND_OR_INTERACTION')
    if g['exp']:notes.append('SCIENTIFIC_NOTATION_PARSED')
    if value==0:notes.append('P_ZERO_AS_WRITTEN_OR_UNDERFLOW')
    if g['op'] in P_OPS:notes.append('NON_ASCII_OPERATOR_INTERPRETED')
    return notes

def effect(m,content,gap=False):
    g=m.groupdict(); measure=g['measure']; unit=(g['unit'] or '').strip() or None; conn=g.get('conn') or ''
    ratio=g['abbr'] is not None and g['abbr'].lower() in RATIO_WORDS or 'ratio' in measure.lower()
    if re.search(r'[<>≤≥=]\s*$',content[max(0,m.start()-20):m.start()]):return 'MEASURE_AFTER_COMPARISON_OPERATOR'
    if re.search(r'%\s*(?:CI|CrI|confidence interval|credible interval)\b[^;)]{0,30}$',content[max(0,m.start()-40):m.start()],re.I):return 'CI_LABEL_NOT_ESTIMATE'
    if unit=='%' and re.match(r'\s*(?:CI|CrI|confidence|credible)',content[m.end():],re.I):return 'CI_LEVEL_NOT_ESTIMATE'
    if '(' in conn and not unit:return 'PARENTHESISED_VALUE_WITHOUT_UNIT'
    weak=gap or g.get('bare') is not None or '(' in conn or (g['abbr'] is not None and conn.strip() not in (':','='))
    if weak and not COMPANION.match(content,m.end()):return 'NO_ADJACENT_INTERVAL_SE_OR_P'
    value=numeric(g['value'])
    if not math.isfinite(value):return 'NONFINITE_VALUE'
    if ratio and (unit or value<=0):return 'RATIO_WITH_UNIT_OR_NONPOSITIVE'
    adjusted=bool(g['adj'] and g['adj'].lower().startswith('adj')) or measure.startswith(('aHR','AHR'))
    notes=(['ABBREVIATION_ACCEPTED_WITH_ADJACENT_STATISTIC'] if weak and g['abbr'] else [])+(['MEASURE_VALUE_GAP'] if gap else [])
    return {'measure_as_written':measure,'value':value,'unit':unit,'adjusted_as_written':adjusted,'ratio_measure':ratio},notes

def candidates(content):
    """Yield (kind, match, parsed, flags, notes) or (None, match, reason, kind_candidate, extra) for rejections."""
    for m in P_RE.finditer(content):
        g=m.groupdict()
        if g['op']==':' and not g['word']:yield None,m,'P_COLON_WITHOUT_VALUE_WORD','P_VALUE',{};continue
        try:value=numeric(g['value'])*(10.0**numeric(g['exp']) if g['exp'] else 1)
        except OverflowError:value=math.inf
        if not (math.isfinite(value) and 0<=value<=1):yield None,m,'P_OUT_OF_RANGE','P_VALUE',{};continue
        op=re.sub(r'\s+','',P_OPS.get(g['op'],g['op']).lower()).replace('<or=','<=').replace('>or=','>=')
        yield 'P_VALUE',m,{'value':value,'operator':op},[],p_notes(content,m.start(),g,value)
    for m in INTERVAL_RE.finditer(content):
        g=m.groupdict(); level,lo,hi=map(numeric,(g['level'],g['lower'],g['upper']))
        if not 0<level<100 or not all(map(math.isfinite,(lo,hi))):yield None,m,'INTERVAL_OUT_OF_RANGE','CONFIDENCE_INTERVAL',{};continue
        lu=(g['lu'] or '').strip() or None; uu=(g['uu'] or '').strip() or None
        kind='CREDIBLE_INTERVAL' if g['type'].lower() in ('cri','credible interval') else 'CONFIDENCE_INTERVAL'
        parsed={'level_percent':level,'first_bound':lo,'second_bound':hi,'lower':min(lo,hi),'upper':max(lo,hi),
                'bound_unit':uu or lu,'interval_of':g['of']}
        flags=['BOUNDS_REVERSED_IN_SOURCE_OR_PARSE_REVIEW'] if lo>hi else []
        notes=['BOUND_UNITS_DIFFER'] if lu and uu and lu!=uu else []
        yield kind,m,parsed,flags,notes
    starts=set()
    for pattern,gap in ((EFFECT_RE,False),(EFFECT_GAP_RE,True)):
        for m in pattern.finditer(content):
            if gap and m.start() in starts:continue
            starts.add(m.start()); result=effect(m,content,gap)
            if isinstance(result,str):yield None,m,result,'EFFECT_ESTIMATE',{}
            else:yield 'EFFECT_ESTIMATE',m,result[0],[],result[1]
    for m in ASSOC_RE.finditer(content):
        g=m.groupdict(); value=numeric(g['value']); auc='AUC' in g['measure'].upper() or 'curve' in g['measure'].lower()
        if not (math.isfinite(value) and (0<=value<=1 if auc else -1<=value<=1)):yield None,m,'ASSOCIATION_OUT_OF_RANGE','ASSOCIATION_ESTIMATE',{};continue
        yield 'ASSOCIATION_ESTIMATE',m,{'measure_as_written':g['measure'],'value':value},[],(['APPROXIMATE_VALUE'] if re.search('[∼~≈]',g['conn']) else [])
    for m in COUNT_RE.finditer(content):
        g=m.groupdict(); prefix=content[max(0,m.start()-80):m.start()]; flags=[]; notes=[]; kind='SAMPLE_SIZE_MENTION'
        as_int=lambda t:word_count(t) if not t[0].isdigit() else int(t.replace(',',''))
        # Gene/protein identifiers ('TDP-43 mice'), study identifiers ('Study 16 participants') and split numbers are not counts.
        if re.search(r'[A-Za-z0-9][-—'+DASHES+r']$',prefix):yield None,m,'COUNT_IDENTIFIER_PREFIX','SAMPLE_SIZE_MENTION',{};continue
        if re.search(r'\d\s$',prefix):yield None,m,'COUNT_POSSIBLE_SPACE_THOUSANDS','SAMPLE_SIZE_MENTION',{};continue
        if re.search(r'\b(?:hundred|thousand|million|billion)\s+(?:and\s+)?$',prefix,re.I):yield None,m,'COUNT_MULTIPLIER_UNPARSED','SAMPLE_SIZE_MENTION',{};continue
        if g['den']:
            parsed={'count':as_int(g['den']),'unit':g['punit'],'numerator':as_int(g['num']),'unit_modifiers':g['pmods'].strip() or None}
        elif g['n'] or g['vcount']:
            parsed={'count':as_int(g['n'] or g['vcount']),'unit':'UNSPECIFIED','numerator':None,'unit_modifiers':None}
            flags.append('COUNT_ENTITY_UNVERIFIED')
            if g['vcount']:notes.append('COUNT_NOUN_ELIDED')
            if re.search(r'\b(?:compound|chemical|drug|molecule|variant)\s+librar(?:y|ies)\s*\(\s*$',prefix,re.I):
                kind='NON_PARTICIPANT_COUNT'; flags.append('NON_PARTICIPANT_ENTITY_CONTEXT')
        else:
            token=g['count']
            if re.search(r'(?-i:\b(?:Study|Trial|Phase))\s+(?:No\.?\s*)?$',prefix):yield None,m,'COUNT_STUDY_IDENTIFIER_PREFIX','SAMPLE_SIZE_MENTION',{};continue
            value=as_int(token)
            if token[0].isdigit() and 1900<=value<=2100 and re.search(r'\b(?:in|since|during|from|by|until|before|after)\s*$',prefix,re.I):
                yield None,m,'COUNT_POSSIBLE_YEAR','SAMPLE_SIZE_MENTION',{};continue
            parsed={'count':value,'unit':g['unit'],'numerator':None,'unit_modifiers':g['mods'].strip() or None}
            if g['unit'].lower() in ANIMAL_UNITS:kind='ANIMAL_COUNT'
        if not (g['num'] or g['n'] or g['count'] or g['vcount'])[0].isdigit():notes.append('SPELLED_OUT_NUMBER')
        if re.search(r'(?:[<>≤≥~∼]|\b(?:more|fewer|less) than|\bover|\bapproximately|\babout|\bnearly|\bup to|\bat least)\s*$',prefix,re.I):notes.append('COUNT_QUALIFIED')
        yield kind,m,parsed,flags,notes

def consistency(rows):
    """Check estimates against the interval that directly follows them; flags are review signals, never corrections."""
    rows=sorted(rows,key=lambda r:r[START]); starts=[r[START] for r in rows]
    near=lambda a,b:rows[bisect.bisect_left(starts,a):bisect.bisect_right(starts,b)]
    for r in rows:
        if r['kind']!='EFFECT_ESTIMATE':continue
        ci=next((x for x in near(r[END],r[END]+60) if x['kind'] in INTERVAL_KINDS),None)
        if ci is None:continue
        lo,hi,v=ci['parsed']['lower'],ci['parsed']['upper'],r['parsed']['value']
        if r['parsed']['ratio_measure'] and lo<=0:r['flags'].append('RATIO_INTERVAL_INCONSISTENT')
        elif not lo<=v<=hi:r['flags'].append('ESTIMATE_OUTSIDE_INTERVAL')
    for r in rows:
        if r['kind'] in INTERVAL_KINDS and not any(x['kind'] in ('EFFECT_ESTIMATE','ASSOCIATION_ESTIMATE') and 0<=r[START]-x[END]<=80 for x in near(r[START]-400,r[START])):
            r['notes'].append('NO_LABELLED_ESTIMATE_BEFORE')

def extract_with_rejections(paper):
    rows=[]; rejected=[]; pmid=str(paper['pmid']); design=infer_design(paper)['design']
    for i,(section,content) in enumerate(sections(paper)):
        section=section or 'UNSTRUCTURED'; sha=hashlib.sha256(content.encode()).hexdigest()
        heads=[(h.end(),h.group(1)) for h in INLINE_HEADING.finditer(content)]
        def base(a,b):
            return {'pmid':pmid,'section':section,'section_index':i,START:a,END:b,'raw':content[a:b],
                    'context':content[max(0,a-220):min(len(content),b+220)],'section_sha256':sha}
        found=[]; dropped=[]
        for kind,m,x,y,z in candidates(content):
            if kind is None:dropped.append({**base(m.start(),m.end()),'kind_candidate':y,'reject_reason':x})
            else:found.append((kind,m,x,y,z))
        kept=[]; owner=[None]*(len(content)+1)  # per-character owner: overlap tests stay linear in section length
        for kind,m,parsed,flags,notes in sorted(found,key=lambda f:(PRIORITY[f[0]],f[1].start())):
            hit=next((o for o in owner[m.start():m.end()] if o),None)
            if hit:dropped.append({**base(m.start(),m.end()),'kind_candidate':kind,'reject_reason':'OVERLAPS_'+hit});continue
            kept.append((kind,m,parsed,flags,notes)); owner[m.start():m.end()]=[kind]*(m.end()-m.start())
        section_rows=[]
        for kind,m,parsed,flags,notes in kept:
            a,b=m.span(); sc,extra=scope(section,heads,a)
            notes=list(notes)+extra+(['NON_ASCII_DASH_INTERPRETED'] if any(d in m.group() for d in DASHES) else [])
            role,cue=count_role(content,a,b,parsed) if 'count' in parsed else (None,None)
            section_rows.append({**base(a,b),'mention_id':f'{pmid}:{i}:{a}:{b}:{kind}','kind':kind,'parsed':parsed,'scope':sc,
                                 'paper_design':design,'count_role_hint':role,'count_role_cue':cue,'endpoint_link':'NOT_VERIFIED',
                                 'flags':list(flags),'notes':notes})
        consistency(section_rows)
        # Statistical cue words that no rule accepted are kept for review instead of vanishing.
        taken=bytearray(len(content)+1)
        for d in dropped:taken[d[START]:d[END]]=b'\x01'*(d[END]-d[START])
        for a,b in ((r[START],r[END]) for r in section_rows):taken[a:b]=b'\x01'*(b-a)
        for kind,pattern in LOOSE.items():
            for m in pattern.finditer(content):
                if any(taken[m.start():m.end()]):continue
                tail=LOST_EXPONENT.match(content,m.end()) if kind=='P_VALUE' else None
                b=tail.end() if tail else m.end()
                reason='P_EXPONENT_SUPERSCRIPT_LOST' if tail else 'THRESHOLD_COMPARISON' if THRESHOLD.match(content,m.end()) else 'UNPARSED_'+kind+'_CUE'
                item={**base(m.start(),b),'kind_candidate':kind,'reject_reason':reason}
                if tail:item['possible_value']=10.0**-int(tail.group(1))
                dropped.append(item); taken[m.start():b]=b'\x01'*(b-m.start())
        rows+=section_rows; rejected+=dropped
    order=lambda r:(r['section_index'],r[START],r.get('kind') or r['kind_candidate'])
    return sorted(rows,key=order),sorted(rejected,key=order)

def extract(paper):
    return extract_with_rejections(paper)[0]

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_jsonl(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in rows:
            # Neutralize spreadsheet formulas, preserve exact text in JSONL.
            clean={k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()}
            w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for k,v in clean.items()})

def audit(papers_path,output,created_utc=None):
    if output.exists():raise FileExistsError(output)
    papers=read_papers(papers_path)
    if not papers:raise ValueError('No papers')
    rows=[];rejected=[]
    for paper in papers:
        r,d=extract_with_rejections(paper);rows+=r;rejected+=d
    by_kind=Counter(r['kind'] for r in rows)
    nested=lambda pairs:{k:dict(v) for k,v in sorted(pairs.items())}
    scope_kind=defaultdict(Counter);flags=defaultdict(Counter);notes=defaultdict(Counter)
    for r in rows:
        scope_kind[r['scope']][r['kind']]+=1
        for x in r['flags']:flags[r['kind']][x]+=1
        for x in r['notes']:notes[r['kind']][x]+=1
    output.mkdir(parents=True,exist_ok=False)
    write_jsonl(output/'numeric_mentions.jsonl',rows);write_jsonl(output/'rejected_candidates.jsonl',rejected)
    write_csv(output/'numeric_mentions.csv',rows,['mention_id','pmid','section','section_index',START,END,'kind','raw','parsed','scope','paper_design',
                                                   'count_role_hint','count_role_cue','endpoint_link','flags','notes','context'])
    write_csv(output/'rejected_candidates.csv',rejected,['pmid','section','section_index',START,END,'kind_candidate','reject_reason','raw','possible_value','context'])
    deps=['splotdb_clinical_evidence_v01.py','splotdb_clinical_evidence_v02.py']
    summary={'version':VERSION,'schema_version':SCHEMA,
             'tool':{'name':Path(__file__).name,'sha256':sha256(__file__),'dependencies':{d:sha256(TOOLS/d) for d in deps}},
             'run':{'papers_path':str(papers_path),'output':str(output),'created_utc':created_utc or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'python':platform.python_version()},
             'papers':len(papers),'papers_with_numeric_mentions':len({r['pmid'] for r in rows}),
             'mentions_by_kind':dict(by_kind),'results_section_mentions':sum(r['scope']=='RESULTS_SECTION' for r in rows),
             'source_sha256':sha256(papers_path),
             'mentions_by_scope_and_kind':nested(scope_kind),'flags_by_kind':nested(flags),'notes_by_kind':nested(notes),
             'count_role_hints':dict(Counter(r['count_role_hint'] for r in rows if r['count_role_hint'])),
             'rejected_by_reason':dict(Counter(r['reject_reason'] for r in rejected)),
             'outputs':{p.name:{'sha256':sha256(p),'rows':len(rejected if p.stem=='rejected_candidates' else rows)} for p in sorted(output.iterdir())},
             'limitations':['Regex-based extraction of numeric mentions only; no verified PICO or effect linking.',
                            'count_role_hint is a cue-word heuristic, not a verified role; SAMPLE_SIZE_MENTION is not a study total.',
                            'Background and review mentions are not independent trial outcomes; paper_design is the v0.2 heuristic.',
                            'Rejected candidates are a review queue, not a complete list of missed numbers; unmatched numbers do not establish absence of data.',
                            'Bare bracketed estimates without a measure label, implied (unlabelled) intervals and per-arm counts written as "35 in the X group" are not extracted.',
                            'ASSOCIATION_ESTIMATE includes AUC of prediction models; adjusted_as_written is true only when the text says adjusted.',
                            'No claim truth, significance or clinical inference. The design/outcome regression moved to splotdb_edaravone_regression_v01.py.']}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--papers',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); print(json.dumps(audit(a.papers,a.output),ensure_ascii=False,indent=2));print('Saved:',a.output)
if __name__=='__main__':main()
