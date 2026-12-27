# NoteRank

NoteRank compares scanned handwriting using ink contours and local grayscale shapes. This repository contains research code behind [CompareHandwriting.com](https://comparehandwriting.com/). A similarity rank describes a comparison within one reference group. It cannot identify the author of an unknown document.

## Run a check without research data

Use Python 3.12 on Linux. These commands generate artificial strokes, fit a small temporary vocabulary and metric, and verify that the two ways of computing similarity agree.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r primary/engine/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python synthetic_check.py
```

The generated lines test execution. No accuracy claim follows from the synthetic check.

## Follow the research

- [December supplement and false acceptance tests](EXPERIMENTS.md#distance-gaps-and-false-acceptances) · [Audit and refit instructions](REPRODUCE.md#december-27-supplement)

- [Experiment history, unsuccessful approaches and limitations](EXPERIMENTS.md)
- [Reproduction and artifact access](REPRODUCE.md)
- [Release boundaries](RIGHTS.md)
- [Model selection](primary/engine/choose.py), [patch extraction](primary/engine/patches.py), [contours](primary/engine/contours.py), [vocabulary](primary/engine/local.py), [stress tests](primary/engine/distort.py) and [scoring](primary/engine/compare.py)
- [Previous contour experiments](legacy/study/original), [validation](legacy/validation) and [threshold experiments](legacy/thresholds)

The primary implementation pools changes of direction along ink contours, using the original and cleaned views. A separate branch pools residuals of upright RootSIFT patches around 96 learned centers. Each branch contributes half of the combined cosine similarity. Percentages displayed as similarity are scores multiplied by 100. They are not probabilities. For a fixed gallery, rank is one plus the number of strictly higher unrounded scores.

Original code is available under the [MIT License](LICENSE). See the release boundaries before contributing data. Please report methods and aggregate findings without uploading handwriting, credentials, or participant records.
