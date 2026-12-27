# Reproduce the research

For a quick two-page comparison, see the [main README](../README.md). The following instructions use Python 3.12 on Linux. Keep private material outside the repository.

## Build the two scoring files

The [bundled parameters](../noterank/model) are ready for comparison. Follow this section only to reproduce training or check a separate fit.

From the **repository root**, activate the environment from the [setup instructions](../README.md#compare-two-samples-locally). Obtain authorized copies of `forms.txt` and the two Parquet shards listed in [the input manifest](supplement/study/hashes.txt). Check the [source locations](supplement/study/sources.txt) and [usage terms](../RIGHTS.md). Use a new output directory outside the checkout with space for feature caches.

```sh
python -m pip install -r research/supplement/metadata/replay-pins.txt
python research/refit.py /path/to/iam /path/to/new-model --primary-only
python -m noterank first.png second.jpg --model /path/to/new-model
```

The refit checks the input hashes, extracts contours and patches, learns a vocabulary and fits the metric. It stops if model selection changes. Compare the reported hashes for `vocab.npz` and `metric.npz` to [the frozen hashes](supplement/study/frozen.sha256) before claiming exact reproduction. Small numerical differences can arise across systems. Only those two files are needed for pair scoring. If you have the authorized supplement, its `study/` folder contains both.

## Check the implementation without research data

From the repository root, with the packages above installed, run the following. The synthetic check fits a temporary model on artificial strokes and compares the new package to the original implementation. This checks execution and numerical agreement. It measures no writer-identification accuracy.

```sh
python -m unittest discover -s tests
python research/synthetic_check.py
python research/audit.py --sources-only
sha256sum -c SHA256SUMS
```

Start the primary replay and December supplement commands in `research/`. The IAM recomputation section uses the private copy created by the primary replay.

## Primary replay

With authorized access to the complete research tree and its pinned SHA-256 manifest, supply its root directory and a new external destination. The staging script verifies every input and builds a working copy. The scripts below run inside that private copy. Keep the virtual environment active.

```sh
python stage_replay.py /path/to/original-tree /path/to/new-private-replay
cd /path/to/new-private-replay
sha256sum -c SHA256SUMS
python primary_audit.py
python primary/selftest.py
python replay.py
python margins.py
```

The staged copy uses the checksum-pinned audit supplied with the private tree. To run the repository’s [primary audit](primary_audit.py) separately, copy it alongside the staged `primary/` directory as `current_check.py` and run `python current_check.py`. The standard-library audit checks 36 metric sets from 5,994 rows and the gallery ranks. The image replay scores all ten historical comparisons and 63 page-level checks. On our Linux environment all ranks matched and score differences were below 0.000001. Two of 7,168 note coordinates exceeded the 0.000001 component limit. The maximum absolute difference was approximately 0.00000287. Run `python replay.py --strict` to fail on that discrepancy and `python primary_trace.py` after the audit for intermediate checksums.

Use `python primary/primary.py primary/tests/lines` for the archived synthetic scoring fixture, or `python compare.py FOLDER_A FOLDER_B` to compare trusted local grayscale line images, sorted by filename.

## IAM recomputation

Obtain authorized copies matching [input hashes](primary/engine/hashes.txt). The [source manifest](primary/engine/sources.txt) describes the particular forms metadata and Parquet layout used. Check the [terms](../RIGHTS.md) first. Do not assume an arbitrary packaging of IAM lines has the same contents or order.

Run from the staged private replay directory on Linux. Allow ample disk and memory for patch caches. Each run expects a new output directory.

```sh
python iam_replay.py /path/to/authorized-inputs
python margins.py --matrix work/iam/scores.npz
python iam_replay.py /path/to/authorized-inputs --refit
```

The first command runs patches, contours, vectors, test and verify_iam with frozen weights. It creates a 151 × 657 score matrix and a zero-based true-column array for the margin analysis. The refit path also runs local.py and choose.py on a separate copy. Compare choice.json, development.csv and results.csv to the originals. Numerical environments can affect a refit. No fresh raw IAM run was performed when preparing this source release.

## December 27 supplement

From the research directory, run `python audit.py --sources-only` to verify the [supplement source manifest](manifests/supplement.sha256). The pinned ZIP supplies the full manifest for private replay.

With separately authorized access to the original supplement ZIP, run the following from the same directory. The first command needs only the standard library. The last also rebuilds both matrices from pooled descriptors. The wrapper checks the ZIP digest, restores the exact directory layout with public code in a temporary private copy, then runs the recorded margin, study and historical rank checks.

```sh
archive=/absolute/path/to/NoteRank-Research-Supplement.zip
python audit.py --zip "$archive"
python -m pip install -r supplement/metadata/replay-pins.txt
python audit.py --zip "$archive" --checkpoint
```

Expected ZIP SHA-256 is `1817fc393a008b9885bafcc697bc5fd9ddd6dc2cfae9bccc8365c33c57dc4387`. Add `--stage /new/private/directory` to retain the reconstructed tree outside Git. Read its RIGHTS.md before using data. In that directory, `python audit.py` runs the archived matrix audit and `python audit.py --rows-only` checks the saved score triples alone. Run `bash reproduce.sh /absolute/path/to/inputs frozen` or use `refit` in place of `frozen` for the full archived sequence. Both modes of that historical script expect private model files. Historical image replay additionally requires authorized NR-Parity images.

### Independent inputs without the supplement ZIP

With the pinned packages above and [three authorized matching inputs](supplement/study/hashes.txt), run `python refit.py /path/to/inputs /new/private/output` on Linux. This runs feature extraction, development selection, both fits, stress and removal tests, calibration, direct checks and matrix export. It stops if selection changes and reports any frozen-file discrepancies. Review those before using results. The script requires disk space for caches and creates symlinks to inputs. Historical comparisons require separate evidence.

For each writer, take the lexically first form as reference and last as query if available. Order repeat writers by SHA-256 of the UTF-8 string `NR-normalize-1/` followed by writer ID. The first 150 develop the method and the final 151 evaluate it. Development folds use index modulo five. Patch sampling uses seed 8664, clustering 712, bootstrap 126 and reference permutation 271828. See the [selection code](supplement/study/choose.py).

## Check the similarity lead

Run from the repository root with the authorized research supplement. The replay checks the archive digest before extracting files to a new private folder. The lead calculation reads the full-precision historical scores, reference assignments and primary similarity matrix from that folder.

```sh
python research/audit.py --zip /path/to/NoteRank-Research-Supplement.zip --stage /new/private/run
python research/similarity_lead.py /new/private/run
```

Expect 143 correct winners overall, 88 correct winners in the 88 qualifying searches, and one qualifying search with the correct writer absent. See [validation](EXPERIMENTS.md) for interpretation.

## What was reproduced

The supplying team reconstructed matrices after original caches were lost. Each genuine score and the best two other scores matched archived records exactly. Other cells have no retained original for comparison. The team reported reproducing both fits and 12 benchmark CSVs byte for byte on their machine.

In this repository's Linux replay (Python 3.12.3 versus the recorded 3.12.16), the supplied matrices matched all archived triples exactly. Recomputing from the checkpoint changed some low bits, with maximum absolute errors under 1.79 × 10⁻⁷ across 99,207 cells per model. Both passed the 10⁻⁶ tolerance. Truth mapping, leaders, trials, summaries, intervals, gap sweep and distance checks matched byte for byte. We did not repeat the pixel-level IAM refit or perform external blinded validation.
