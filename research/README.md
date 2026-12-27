# What the research archive is for

For a two-page score, start with the [standalone scorer](../README.md). Everything here supports training, checking the reported results or understanding the history of the project.

| Question | Start here |
|---|---|
| What evidence supports the method? | [Experiments and limitations](EXPERIMENTS.md) covers the IAM split, mistakes, stress tests and writer removal. |
| Can I build the model? | [Refit guide](REPRODUCE.md#build-the-two-scoring-files) and [refit.py](refit.py) build the two parameter files from authorized inputs. |
| Why these two features and equal weights? | The [selection plan](supplement/study/plan.md) and [selection code](primary/engine/choose.py) show the alternatives and development criteria. |
| Can I verify the published numbers? | [Reproduction guide](REPRODUCE.md), [audit.py](audit.py) and [the supplement](supplement) check saved scores, margins and historical rankings. |
| What happens when the true writer is missing? | [Margin analysis](margins.py) and [the archived gap audit](supplement/audit.py) repeat searches after removing the correct entry. |
| What went wrong in earlier versions? | [Legacy studies](legacy) and [experimental scripts](supplement/archive) preserve sensitivity, normalization, cleanup and distortion experiments. |
| How did the website apply the model? | [Browser code](browser) and [scoring worker](runtime) preserve the research implementation of browser and server scoring. |

## Why some files look alike

The [primary](primary) directory preserves the original study implementation. The [supplement](supplement) came from a later reconstruction with additional audits. Some experiments relied on exact filenames, neighboring scripts and working directories. [Manifests](manifests) record hashes and map identical source files so the replay tools can recreate those layouts outside the checkout.

The old [compare.py](compare.py), [replay.py](replay.py), [primary audit](primary_audit.py), [trace](primary_trace.py) and [IAM replay](iam_replay.py) belong to that archived layout. Run them in a private copy made by [stage_replay.py](stage_replay.py). The [current comparison entry point](../noterank/compare.py) loads only the parameters needed to score two samples.

The archived research includes negative results and follow-up experiments that used information from earlier runs. Keeping these records lets readers see how the method was selected. See [release boundaries](../RIGHTS.md) for the files that require separate access.
