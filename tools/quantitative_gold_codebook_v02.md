### What to mark in phase A (blind)
- Mark every explicit statistic written in the abstract, even if it refers to another study. Context (e.g. background, another study) is captured by the role, not by the decision whether to mark.
- **p-value**: `p = 0.002`, `P < .001`, `p values <10-7`.
- **Interval**: CI or CrI with both bounds: `95% CI 0.12-0.63`, `95% credible interval, 0.77-1.24`. Do not mark an interval without a CI label (e.g. `0·32 [0·14-0·73]`) as an interval.
- **Effect**: a comparison estimator with a value: HR, OR, RR, IRR, DRR, mean ratio, mean difference (including LS), difference in proportions, Cliff's delta, Cohen's d, **win ratio, win odds, net benefit**. Also OR/HR from observational and genetic studies.
- **Effect** also covers a relative difference versus control expressed in %: in `slower declines in ALSFRS-R score by 36% … compared with placebo` mark `declines in ALSFRS-R score by 36%`, i.e. from the outcome noun to the % value, without adjectives (`slower`) and without `compared with placebo`.
- **Association**: correlation coefficients (r, rs, ρ) and AUC/ROC-AUC, including AUC of prediction models.
- **Count**: a number of people or animals: the whole study, arms, screening, excluded, completed, events (`58 (84%) patients` with AE), `n = 24`, `45 of 78 patients`, numbers written as words (`Seventy subjects`).

### What not to mark
- Ages, doses, durations, dates, concentrations and laboratory values.
- Means and percentages within a single group (e.g. `-6.98 with tofersen`, `42.0%`), unless they are part of an interval. This also applies to `win probability was 0.44 … and 0.49` reported separately for each arm.
- SE and SD (e.g. `(0.53;` after an effect, `[10.9]` after an age) and percentages next to counts (`(84%)`).
- Thresholds and definitions (`DRR <1`, `OR >1`), numbers of variants, genes, centres and studies.

### Mark boundaries
- The shortest span with the label and the number: `HR 0.28`, `hazard ratio, 0.48`, `p = 0.002`, `43 patients`.
- Include the unit if it directly follows the value: `difference, 1.2 points`, `95% CI, 0.15-4.76 kg`.
- Mark the estimator, the interval and the p-value **separately**, even when they share one bracket.
- Mark `45 of 78 patients` and `95/108 participants` as a single count.
- Mark a count without a noun together with its verb: `69 were randomized`, `207 were screen failures`.
- Always mark the numbers of women and men (role DEMOGRAPHIC_SUBSET), also inside a bracket with age: `309 male`.
- When the label is separated from the value by a description of the outcome, mark from the estimator noun to the value, without `mean`, `group` and `(SE)`. Example: from `The mean (SE) group difference in the ALSFRS-R score from baseline to week 24 was -1.1` mark `difference in the ALSFRS-R score from baseline to week 24 was -1.1`. The 80-character rule does not apply here.
- Qualifiers are not part of the mark: from `minimal p value=0.087` mark `p value=0.087` as a p-value.
- A mark longer than about 80 characters usually covers several statistics, so split it.

### Tool kinds and codebook kinds
- For each extraction the page shows the codebook group and, in a smaller font, the tool's kind name: `P_VALUE` → p; `CONFIDENCE_INTERVAL`, `CREDIBLE_INTERVAL` → Interval; `EFFECT_ESTIMATE` → Effect; `ASSOCIATION_ESTIMATE` → Association; `SAMPLE_SIZE_MENTION`, `ANIMAL_COUNT`, `NON_PARTICIPANT_COUNT` → Count.
- Judge Wrong kind at the group level. A CI described as a CrI (or the reverse) goes in the notes, but it is not Wrong kind.

### Judging extractions (phase B and the precision task)
- **Correct**: the tool pointed to the right span, the numbers read (`value`, `lower`, `upper`, `count`, operator, unit) match the text, and the kind matches this codebook.
- **Wrong value/span**: the span is truncated or too wide, or the numbers were read incorrectly.
- **Wrong kind**: e.g. AUC as an effect, or a count as a p-value.
- **Not a statistic**: under the rules above this is not marked.
- **Unsure**: use sparingly and describe the case in the notes.
- The verdict does not depend on the role hint or on the tool's flags and notes. You enter the role separately.
- `unit=UNSPECIFIED` is correct when the text has no noun (`n= 12`).
- If the abstract contains no statistics at all, confirm this when revealing. The confirmation goes into the export.

### Count role
- **ENROLLED_OR_TOTAL**: the whole sample of this study (enrolled, randomized, the whole cohort of cases and controls).
- **ARM_OR_CONTROL_GROUP**: a single arm, dose, placebo or control group.
- **SCREENED**, **EXCLUDED_OR_WITHDRAWN**, **COMPLETED_OR_ANALYZED** (completed, analysis population, rollover to OLE).
- **EVENT_OR_OUTCOME**: people with an event (AE, death, response). **SUBGROUP**: a subset defined by a characteristic. **DEMOGRAPHIC_SUBSET**: women and men.
- **PLANNED**: a protocol or target number. **OTHER_STUDY_OR_BACKGROUND**: a number from another study or database. It takes precedence: the arms of a cited study are OTHER_STUDY_OR_BACKGROUND, regardless of publication type.
- `207 were screen failures` is EXCLUDED_OR_WITHDRAWN. SCREENED applies only to the number screened (`696 participants screened`). An interim or partial analysis population (`interim analysis … included 256 participants`) is COMPLETED_OR_ANALYZED.
- **PROPORTION_DENOMINATOR**: Y in `X of Y`. **ANIMAL**, **NOT_A_COUNT**, **UNCLEAR**.

### Marking with the keyboard or by touch
- Keyboard: Tab into the section text, place the caret with the arrow keys, select with Shift+arrows, then press "Mark selected text". The text cannot be changed.
- Touch: press and hold, drag the selection handles, then use the same button.
