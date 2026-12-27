# Primary scoring model

The default scorer uses the two files in this directory for every local comparison. They come from the original NoteRank `two_view_50` study.

| File | What it holds |
|---|---|
| [vocab.npz](vocab.npz) | Mean patch descriptor, projection from 128 to 64 dimensions and 96 cluster centers |
| [metric.npz](metric.npz) | Learned centering vectors and contour transformations. The primary scorer uses `muB`, `B` and `muL`. |

These files contain numerical parameters. They include no scans, writer identifiers, individual reference vectors or case documents. The reference gallery used for ranks is separate from pair scoring.

To verify the files from the repository root, run the following in a Linux shell.

```sh
(cd noterank/model && grep -E '  (vocab|metric)\.npz$' ../../research/supplement/study/frozen.sha256 | sha256sum -c -)
```

We provide these parameters for noncommercial research. The MIT license applies to original code only. See [rights and IAM citation](../../RIGHTS.md), [training instructions](../../research/REPRODUCE.md#build-the-two-scoring-files) and [evaluation limits](../../research/EXPERIMENTS.md).
