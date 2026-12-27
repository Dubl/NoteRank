# NoteRank research

[Algorithm and equations](../ALGORITHM.md) · [Run a comparison](../README.md#compare-two-samples-locally)

| Question | Start here |
|---|---|
| How well did the model work? | [Validation and limitations](EXPERIMENTS.md) explains the IAM benchmark, image quality tests and writer removal. |
| How can I train the model? | [Refit instructions](REPRODUCE.md#build-the-two-scoring-files) and [refit.py](refit.py) build the scoring files from authorized inputs. |
| How were the features and weights chosen? | [Vocabulary training](supplement/study/local.py) and [model selection](supplement/study/choose.py) implement the learning procedure. |
| How can I verify the results? | [Reproduction guide](REPRODUCE.md) covers the [source checks](audit.py), [training implementation](primary/engine) and [historical ranks](supplement/historical/audit_ranks.py). |
| How does the website use the model? | [Browser code](browser/primary.js) and [server scoring](runtime/primary_worker.py) show how the website handles a comparison. |

The [standalone scorer](../noterank/compare.py) requires only the bundled parameters. To replay a research run with separate data files, follow the guide for that run. The [manifests](manifests) identify the source files used in those checks. See [release boundaries](../RIGHTS.md) for data access.
