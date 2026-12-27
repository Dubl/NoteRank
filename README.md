# NoteRank

**Compare two handwriting samples.** NoteRank looks at how ink outlines bend and how small stroke details repeat across a page. It gives each of those two comparisons equal weight. A higher score means the samples look more alike. It cannot establish who wrote them.

[**Read the algorithm and the math**](ALGORITHM.md) · [Validation results](research/EXPERIMENTS.md)

## Compare two samples locally

The [trained model](noterank/model) comes with the repository. You need two images and Python 3.12. These Linux commands install the dependencies and run the full comparison. Replace the last two filenames with your own.

```sh
git clone https://github.com/Dubl/NoteRank.git
cd NoteRank
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m noterank first.png second.jpg
```

The command prints the combined similarity and the two component scores as JSON. No additional download, training, reference gallery or server is needed for scoring. See [model provenance and terms](RIGHTS.md) before reusing the trained files.

Use upright, closely cropped images with several lines of dark writing on light paper. Avoid printed headers, shadows and large borders. Start with comparably sized scans. Either argument can also be a folder of line images from one sample, read in filename order. The CLI reads the supplied resolution. The website reduces large photos to 1,200 pixels on the long side, so its results can differ.

Prefer a browser? Open [Compare Handwriting](https://comparehandwriting.com/score.html), choose **Two pages of my own**, and review the grayscale previews before approving the upload to the scoring server.

## How the score works

1. **Trace the outlines.** Follow the boundaries of the ink. At each point, record the direction going in and coming out. Count how often each pair of directions occurs. Do this on a reduced copy and a cleaned copy with a consistent writing height. A learned transformation reduces the influence of differences often seen within one writer's samples.
2. **Compare local shapes.** Find small, distinctive patches of writing and describe their shapes while keeping the original slant. Group them around 96 learned examples. For each group, add up how its patches differ from their example.
3. **Compare the pages.** Each step produces a vector per page. Compute the cosine similarity for each pair of vectors, then average the two numbers.

For example, a contour score of 0.40 and a local score of 0.60 give **0.50 similarity**. The website displays that as 50%. Cosines can be negative. The percentage is a display convention, never a probability of common authorship. A rank requires additional samples and depends on which ones are included.

## Use it from Python

```python
from noterank import compare

pair = compare("first.png", "second.jpg")
print(pair.contour, pair.local, pair.similarity)
```

To reuse the scorer, copy [noterank/](noterank) including its model directory, [requirements.txt](requirements.txt), [LICENSE](LICENSE) and [RIGHTS.md](RIGHTS.md). The package runs independently of the research archive.

### Optional comparisons

- Use `--model /path/to/model` or the Python keyword `model=...` to load another compatible pair of files. See [how to rebuild them](research/REPRODUCE.md#build-the-two-scoring-files).
- Use `--contours` or `noterank.compare_contours(first, second)` to inspect the cleaned outlines alone. This skips both the trained correction and the local shape score. Even unrelated pages can score very high on this simpler measure. Keep it separate from the full model's accuracy figures.

## Where to read next

- **Algorithm** · Start at [compare.py](noterank/compare.py), then follow [image preparation](noterank/images.py), [contours](noterank/contours.py) and [local patches](noterank/patches.py).
- **Evidence** · [How the 143/151 result was measured](research/EXPERIMENTS.md). That result came from searches with the true writer in the gallery. It does not measure the accuracy of deciding whether two arbitrary pages share a writer.
- **Research** · [Training and validation files](research/README.md) and [how to reproduce the study](research/REPRODUCE.md).
- **Tests** · Run `python -m unittest discover -s tests` for local checks with generated examples.
