# Validation and limitations

NoteRank ranked the correct writer first in **143 of 151 full-form searches (94.7%)**. Each search included a reference from the correct writer among 657 candidates. The test measured how often a known writer came first. It cannot tell us whether two arbitrary pages have the same author.

## Evaluation design

Of 657 IAM writers, 301 contributed multiple forms. We used 150 of those writers for development and 151 for evaluation. Development also used the 356 single-form references. For each repeat writer, the lexically first form served as reference and the last as query.

The [selection procedure](supplement/study/choose.py) used five development folds with shared vocabulary and reference means. It considered settings within two full-form hits of the best, then maximized the combined full-form and two-line hits, breaking ties by mean reciprocal rank. It selected equal weights for contours and patches.

The 151 evaluation writers were excluded from fitting. The research team knew this dataset and had seen evaluation results during the project. Treat this as an internal benchmark. Independent blinded validation with new writers remains outstanding.

## Sensitivity to image quality

| Query condition | Correct first choices out of 151 |
|---|---:|
| Full form | 143 |
| First two lines | 134 |
| Simulated ruling and noise | 139 |
| Half-size image with blur and JPEG compression | 33 |
| Severe simulated copying | 3 |

The same method can perform very differently on a degraded reproduction. These tests do not establish accuracy on phone photographs or historical scans.

## How often did a writer win by 17 points?

The exercise attributed to Patsy Ramsey (R 0028) scored 53.93% similarity to the pooled three-page note. The closest of 657 IAM references scored 36.86%. We used the [unrounded difference](../ALGORITHM.md#5-from-a-score-to-a-rank) of 0.17077189288376476 as the minimum lead. **We chose this cutoff after seeing the case result.**

For each query, subtract the runner-up's similarity from the winner's. Include every result at or above the cutoff, even when the winner is wrong. Remove the correct writer's reference and recompute both leading scores among the remaining 656 writers.

| Search | Searches meeting cutoff | Correct winners among those searches | Below cutoff |
|---|---:|---:|---:|
| Correct writer present | 88 of 151 | 88 of 88 | 63 |
| Correct writer removed | 1 of 151 | 0 of 1 | 150 |

The 88/88 describes only searches with a large lead and a correct reference available. The 1/151 measures how often an unrelated writer won by that much after removal. The two tests reuse queries and references. Neither fraction estimates the probability of authorship. A single false acceptance also leaves substantial uncertainty about its frequency.

[Reproduce the similarity counts](REPRODUCE.md#check-the-similarity-lead) using the authorized score matrix. The calculation here subtracts similarities directly. A nonlinear transformation can preserve the order of the candidates while changing the size of their gaps.

## Historical comparisons

Each attributed specimen entered a separate comparison against the same 657 IAM references. Five of nine specimens placed first. They share writing habits and may share content and reproduction artifacts, so the results are correlated. The printed portion of the sample letter is an additional crop of an existing document.

R 0028 was selected retrospectively for its strong result and contains wording from the note. Other limitations include manual cropping, the comparison of historical blocks with IAM line images, and differences in demographics and recording conditions. The historical attributions and chain of custody have not been independently verified.

A stronger test would fix the model, cutoff and sample-selection policy in advance, blind the evaluators, use matched capture conditions and new writers, and include searches with the writer absent. Report errors, extraction failures and abstentions.
