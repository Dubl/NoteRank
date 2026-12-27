# Evidence and limitations

## Selection and prior attempts

The original contour method used a manually selected right-hand exercise, R 0028, after its strong baseline result became known. It ranked second under the original settings. Varying image size and ink threshold moved it from first to 72nd. Resizing in a different implementation changed 290 of 729 sensitivity ranks. Small differences in grayscale values could alter which strokes touched.

Background cleanup helped some distorted inputs but moved the same historical sample down to 22nd under one height-normalized setting. Forcing stroke width as well as height cost 15 correct identifications on the 151-writer subset. Selective corrections improved some simulations without improving clean identification over cleanup alone. These tests motivated keeping both a reduced original view and a cleaned view. They also show why a historical rank alone is a poor model selection criterion.

Of 657 IAM writers, 301 contributed at least two forms. Development used 150 repeat writers and 356 additional reference writers. Across five folds the vocabulary and reference means were shared. The method selection rule kept candidates within two full-form hits of the best and compared combined full and two-line counts. Three options tied with 282 of 300. Mean reciprocal rank selected the equal-weight combination. The remaining 151 writers were excluded from fitting, but had appeared in previous research. Treat these as internal tests.

## Full results include failures

| Query condition | Original correct out of 151 | Primary correct out of 151 |
|---|---:|---:|
| Full form | 131 | 143 |
| First two lines | 104 | 134 |
| Simulated ruling and noise | 20 | 139 |
| Half-size, blur and JPEG | 0 | 33 |
| Severe simulated copying | 0 | 3 |

The primary method corrected 15 full-form errors and introduced three. The earlier 87.7% baseline used all 301 repeat writers. The primary 94.7% result used 151, with the true writer represented in every gallery. Neither figure validates a phone photograph or a search for an unknown author.

An augmented model developed after observing degradation errors reached 118 and 82 on the last two conditions. This is exploratory. It needs new, independently collected inputs for a fair test. See [the training code](primary/engine/robust.py).

## Historical comparisons

The full note was pooled across three pages. Each attributed specimen entered a separate trial against the same 657 IAM references. Five of nine specimens ranked first in their respective trials. The printed portion of the letter is an additional crop check of an existing document. Samples can share handwriting habits, paper, content and reproduction artifacts. These are correlated results. Shared wording in R 0028, manual cropping, historical blocks versus IAM line images, and differences in demographic and writing conditions limit interpretation. The historical attributions and chain of custody have not been independently verified.

## Thresholds

The development-selected primary cosine lead rule accepted 128 correct and two incorrect winners and withheld 21 results. With the writer absent, eight of 151 searches cleared that rule. The augmented model had different results. The later retrospective distance-gap analysis uses a separate threshold. The order of candidates can remain identical while numerical gaps change under a nonlinear transformation.

A useful further test would freeze preprocessing and the decision rule, blind the scorer to identities, use new writers and genuine scans, match reproduction processes, and include both same and different wording. Include trials where the true writer is absent and allow abstention. Report extraction failures, false positives and denominators as well as successes.

## Distance gaps and false acceptances

For cosine similarity `s`, use distance `sqrt(1 − s)`. Subtract the winner's distance from the runner-up's before rounding. For primary R 0028 the two distances were 0.6787168043687709 and 0.7946246871425032. In each of 151 IAM queries we kept a winner if its gap reached the historical gap, even if the winner was wrong. Then we removed the genuine reference and ranked the 656 remaining candidates again. Every acceptance in that second search is a false acceptance.

| Model and source of cutoff | Minimum gap | Correct / accepted with writer present | Withheld | Accepted with writer absent |
|---|---:|---:|---:|---:|
| Primary R 0028 | 0.11590788277373232 | 93/93 | 58 | 1/151 |
| Primary London | 0.023661458306491134 | 138/142 | 9 | 40/151 |
| Augmented R 0028 | 0.08353981786910325 | 107/108 | 43 | 1/151 |

London placed fifth under the augmented model and supplied no winning gap. In the primary R 0028 test, 50 of the 58 withheld winners were correct and eight were wrong. In the single false acceptance, removing the true writer in second place widened the lead of the incorrect winner. The observed false acceptance rate of 0.66% has a descriptive exact 95% binomial interval of 0.017% to 3.63%, assuming independent queries and a fixed threshold. This interval cannot account for shared references, prior experiments or selection of the cutoff after seeing the case.

The 93/93 measures accuracy among the 93 qualifying searches with the true writer available. The separate 99.2% result (128/129) used the augmented model's development-calibrated cosine rule. Neither result gives the probability of authorship. Pooling the present and absent trials would impose an artificial prevalence. A single pair scoring close and a winner beating hundreds of alternatives by a large margin are different events.

## What did not generalize

- [Normalization](supplement/archive/NoteRank-Normalization) reduced clean hits from 131 to 116 when both height and width were standardized. [Selective correction](supplement/archive/NoteRank-Selective-Correction) scored 66 versus 68 for cleanup on 151 previously unseen mixtures.
- The [density sweep](supplement/density_reconstruction.py) reconstructs a lost scratch experiment informed by desired case ranks. At 0.25 it affected zero of 958 IAM forms yet moved R 0028 from 22nd to second. IAM performance could not test that adjustment. Both models omit it.
- The [interpolation experiments](supplement/archive/Interpolation) include a proposed resampler outside the frozen pipeline. [Distortion tests](supplement/archive/NoteRank-Distortion-Study) and [cleanup trials](supplement/archive/NoteRank-Cleanup) document processing effects. The augmented model scored 143, 134, 142, 118 and 82 in the five conditions in table order above.
- The archive preserves surviving scripts and records. Some temporary features, exploratory commands and manual choices were lost. Historical documents attributed to a single writer cannot provide nine independent confirmations.
