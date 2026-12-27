# NoteRank

**Compare two handwriting samples.** NoteRank looks at how ink outlines bend and how small stroke details repeat across a page. It gives each of those two comparisons equal weight. A higher score means the samples look more alike. It cannot establish who wrote them.

## Try the full algorithm

Open [Compare Handwriting](https://comparehandwriting.com/score.html), choose **Two pages of my own**, and select two images. Check the grayscale previews and approve sending them to the scoring server. For an entirely local comparison, use the commands below.

## Run it on your computer

From the repository root with Python 3.12, install the three scoring dependencies. Then replace `first.png` and `second.jpg` with your files. The examples use a Linux shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Full NoteRank score.** Point `--model` at a folder containing `vocab.npz` and `metric.npz`. These learned files are [held for licensing review](RIGHTS.md). You can [build them from authorized IAM inputs](research/REPRODUCE.md#build-the-two-scoring-files). Comparing two samples requires no ransom note, reference gallery or database.

```sh
python -m noterank first.png second.jpg --model /path/to/model
```

**No model files yet?** You can run the cleaned contour comparison immediately.

```sh
python -m noterank first.png second.jpg --contours
```

This reports `contours-only`. It skips the trained correction and local stroke comparison. Unrelated pages can score very high on this simpler measure. Keep it separate from the full model's results and accuracy figures.

Both commands run offline. Use upright, closely cropped images with several lines of dark writing on light paper. Avoid printed headers, shadows and large borders. Start with comparably sized scans. Either argument can also be a folder of line images from one sample, read in filename order. The CLI reads the supplied resolution. The website reduces large photos to 1,200 pixels on the long side, so its results can differ.

## How the score works

1. **Trace the outlines.** Follow the boundaries of the ink. At each point, record the direction going in and coming out. Count how often each pair of directions occurs. Do this on a reduced copy and a cleaned copy with a consistent writing height. A learned transformation reduces the influence of differences often seen within one writer's samples.
2. **Compare local shapes.** Find small, distinctive patches of writing and describe their shapes while keeping the original slant. Group them around 96 learned examples. For each group, add up how its patches differ from their example.
3. **Compare the pages.** Each step produces a vector per page. Compute the cosine similarity for each pair of vectors, then average the two numbers.

For example, a contour score of 0.40 and a local score of 0.60 give **0.50 similarity**. The website displays that as 50%. Cosines can be negative. The percentage is a display convention, never a probability of common authorship. A rank requires additional samples and depends on which ones are included.

## Use it from Python

```python
from noterank import compare

pair = compare("first.png", "second.jpg", model="/path/to/model")
print(pair.contour, pair.local, pair.similarity)
```

For the simpler check, import `compare_contours` from `noterank` and call `compare_contours(first, second)`. To reuse the scorer in another project, copy [noterank/](noterank), [requirements.txt](requirements.txt) and the [MIT license](LICENSE). The package has no dependency on the research archive.

## Where to read next

- **Algorithm** · Start at [compare.py](noterank/compare.py), then follow [image preparation](noterank/images.py), [contours](noterank/contours.py) and [local patches](noterank/patches.py).
- **Evidence** · [What worked, what failed and how the 143/151 result was measured](research/EXPERIMENTS.md). That result came from searches with the true writer in the gallery. It does not measure the accuracy of deciding whether two arbitrary pages share a writer.
- **Research archive** · [Why the other files exist](research/README.md) and [how to reproduce the study](research/REPRODUCE.md).
- **Tests** · Run `python -m unittest discover -s tests` for local checks with generated examples.
